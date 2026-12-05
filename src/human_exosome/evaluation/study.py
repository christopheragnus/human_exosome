"""Matched domain, group-selection, direct-inference and restraint experiments."""

import argparse
import json
from pathlib import Path
import shutil
import time
import tempfile

import numpy as np
from ..assembly.combfold import assemble, upstream
from ..assembly.interaction_graph import group_candidates
from ..assembly.restraints import load_links, write_assembly_links, assess_links
from ..config import Config
from ..domains.segmentation import segmented_schema
from ..msa import lock
from ..scheduler import Store, run_stage
from ..subunits import load_subunits
from .ablation import evaluate_arm
from .metrics import score_structure, canonical_coordinates
from .prediction import read_prediction


def reference_scores(config, units, results):
    ranked = []
    for path in sorted(results.glob("output_clustered_*.pdb")):
        metrics = score_structure(path, config.experiment.reference_pdb, units)
        metrics.pop("mapping", None)
        ranked.append(dict(file=path.name, **metrics))
    return ranked


def selected_pae(inputs, units, names):
    selected = {}
    for p in sorted(inputs.glob("*_unrelaxed_rank_*.pdb")):
        residues, _, scores = read_prediction(p)
        for c in dict.fromkeys(r[0] for r in residues):
            ids = [i for i, r in enumerate(residues) if r[0] == c]
            seq = "".join(residues[i][2] for i in ids)
            for name in names:
                if seq != units[name].sequence:
                    continue
                mean = scores["plddt"][ids].mean()
                if name not in selected or mean > selected[name][0]:
                    selected[name] = (mean, scores["pae"][np.ix_(ids, ids)], p.name)
    return selected


def domain(config, dest, method, names):
    units = load_subunits(config.experiment.subunits)
    inputs = config.output.directory / "assembly-inputs"
    selected = {} if method == "annotation" else selected_pae(inputs, units, names)
    schema = segmented_schema(
        units, names, method, {k: v[1] for k, v in selected.items()}
    )
    subunits = dest / "subunits.json"
    subunits.write_text(json.dumps(schema, indent=2))
    (dest / "pae_sources.json").write_text(
        json.dumps({k: v[2] for k, v in selected.items()}, indent=2)
    )
    if len(schema) == len(units):
        return dict(status="no qualifying boundary", split_count=0)
    linked = dest / "assembly-inputs"
    if not linked.exists():
        linked.symlink_to(inputs.resolve(), target_is_directory=True)
    assembly = dest / "assembly"
    if not assembly.exists():
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            staged = Path(tmp) / "assembly"
            upstream(config, "run_on_pdbs.py", subunits, linked, staged)
            if not list((staged / "assembled_results").glob("output_clustered_*.pdb")):
                raise RuntimeError("CombFold returned no domain assembly")
            staged.rename(assembly)
    metrics = reference_scores(config, units, dest / "assembly/assembled_results")
    if not metrics:
        raise ValueError("No domain assembly returned")
    return dict(split_count=len(schema) - len(units), ranked=metrics)


def graph(config, dest, library):
    base = Store(config)
    units = load_subunits(config.experiment.subunits)
    baseline = {p.stem: p for p in (base.root / "groups-fastas").glob("*.fasta")}
    selected = group_candidates(
        json.loads(library.read_text()),
        units,
        config.assembly.max_af_size,
        len(baseline),
    )
    cfg = config.model_copy(deep=True)
    cfg.output.directory = dest
    store = Store(cfg)
    folder = dest / "groups-fastas"
    folder.mkdir(exist_ok=True)
    jobs = []
    missing = []
    for item in selected:
        names = item["names"]
        job = "_".join(names)
        f = folder / (job + ".fasta")
        f.write_text(
            ">" + job + "\n" + ":".join(units[n].sequence for n in names) + "\n"
        )
        if job in baseline:
            jobs.append(base.root / "groups" / job)
        else:
            missing.append(f)
    selection_file = dest / "selected.json"
    selection = json.dumps(selected, indent=2)
    if selection_file.exists() and selection_file.read_text() != selection:
        raise ValueError("Graph group selection changed. Use a fresh study directory.")
    selection_file.write_text(selection)
    run_stage(cfg, store, missing, "groups")
    shutil.copyfile(base.root / "subunits.json", dest / "subunits.json")
    results = assemble(cfg, base.outputs("pairs") + jobs + store.outputs("groups"))
    return dict(
        selected=selected,
        shared_with_baseline=len(jobs),
        ranked=reference_scores(cfg, units, results),
    )


def direct(config, dest, seed):
    units = load_subunits(config.experiment.subunits)
    c = config.model_copy(deep=True)
    c.output.directory = dest
    c.prediction.num_models = 1
    c.prediction.seed = seed
    c.retries = 0
    store = Store(c)
    folder = dest / "direct-fastas"
    folder.mkdir(exist_ok=True)
    fasta = folder / "complex.fasta"
    names = [(u, chain) for u in units.values() for chain in u.chain_names]
    fasta.write_text(">complex\n" + ":".join(u.sequence for u, _ in names) + "\n")
    start = time.monotonic()
    try:
        run_stage(c, store, [fasta], "direct")
    except RuntimeError:
        with store.connect() as db:
            reason = db.execute(
                "SELECT category,error FROM jobs WHERE id='complex'"
            ).fetchone()
        if reason and reason[0] == "out_of_memory":
            attempts = sorted(
                (dest / "direct").glob(".complex-*/run.json"),
                key=lambda f: f.stat().st_mtime,
            )
            attempt = json.loads(attempts[-1].read_text()) if attempts else {}
            return dict(
                length=sum(len(u.sequence) for u, _ in names),
                seed=seed,
                gpu_seconds=attempt.get("seconds"),
                sampled_peak_vram_bytes=attempt.get("sampled_peak_vram_bytes"),
                status="out_of_memory",
                error=reason[1],
                wall_seconds=time.monotonic() - start,
            )
        raise
    path = store.outputs("direct")[0]
    pdb = next(path.glob("*rank_001*.pdb"))
    residues, _, _ = read_prediction(pdb, [u.sequence for u, _ in names])
    chains = dict(
        zip(
            dict.fromkeys(r[0] for r in residues),
            [chain for _, chain in names],
            strict=True,
        )
    )
    target = dest / "direct.pdb"
    target.write_text(
        "\n".join(
            line[:21] + chains[line[21]] + line[22:]
            for line in pdb.read_text().splitlines()
            if line.startswith("ATOM")
        )
        + "\nEND\n"
    )
    run = json.loads((path / "run.json").read_text())
    return dict(
        status="completed",
        length=sum(len(u.sequence) for u, _ in names),
        seed=seed,
        gpu_seconds=run["seconds"],
        wall_seconds=time.monotonic() - start,
        sampled_peak_vram_bytes=run.get("sampled_peak_vram_bytes"),
        metrics=score_structure(target, c.experiment.reference_pdb, units),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["domain", "graph", "direct", "restraints"])
    parser.add_argument("--config", default="configs/exo9.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--links", type=Path)
    parser.add_argument("--units", nargs="+", default=["RRP45"])
    parser.add_argument(
        "--method", choices=["annotation", "pae", "disorder"], default="pae"
    )
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()
    c = Config.load(a.config)
    dest = a.output.resolve()
    with lock(dest / ".study.lock"):
        report = dest / "result.json"
        if report.exists():
            raise ValueError(f"Study result exists: {report}")
        if a.mode == "domain":
            result = domain(c, dest, a.method, a.units)
        elif a.mode == "graph":
            result = graph(c, dest, a.library)
        elif a.mode == "direct":
            result = direct(c, dest, a.seed)
        else:
            units = load_subunits(c.experiment.subunits)
            links = load_links(a.links, units)
            training = dest / "restraints.txt"
            write_assembly_links(links, training)
            rows = json.loads(a.library.read_text())
            result = {}
            for arm, file in [("unconstrained", None), ("constrained", training)]:
                result[arm] = evaluate_arm(
                    c, rows, dest / arm, "plddt", "upstream", file
                )
                for m in result[arm]:
                    coords, *_ = canonical_coordinates(
                        dest / arm / "assembled_results" / m["file"],
                        units,
                        dest / "mapped.pdb",
                    )
                    m["restraints"] = assess_links(links, coords)
        report.write_text(json.dumps(result, indent=2, allow_nan=False))
        print(report)


if __name__ == "__main__":
    main()
