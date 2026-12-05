"""Reassemble fixed inputs using alternative confidence scores and rigid fits."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from Bio.PDB import PDBParser
from .metrics import score_structure
from .prediction import read_prediction
from ..assembly.alignment import fit, relative_transform
from ..assembly.scoring import confidence_scores
from ..assembly.combfold import REVISION
from ..config import Config
from ..msa import ROOT
from ..subunits import load_subunits


def unified_library(root):
    for folder in [
        root / "assembly",
        *sorted(root.glob("unranked-assembly-*"), reverse=True),
        root / "candidate-library",
    ]:
        unified = folder / "_unified_representation"
        if (unified / "assembly_output/chain.list").exists():
            return unified
    raise ValueError(f"No completed transformation library in {root}")


def extract_library(config):
    root = config.output.directory
    unified = unified_library(root)
    schema = json.loads((root / "subunits.json").read_text())
    by_alias = {
        f"{name}_{c}": row["sequence"]
        for name, row in schema.items()
        for c in row["chain_names"]
    }
    samples = defaultdict(list)
    reps = {}
    for file in sorted((unified / "transformations").glob("*_plus_*")):
        aliases = file.name.split("_plus_")
        for alias in aliases:
            if alias not in reps:
                rep = PDBParser(QUIET=True).get_structure(
                    alias, unified / "assembly_output" / (alias + ".pdb")
                )
                atoms = [r["CA"] for r in rep.get_residues()]
                reps[alias] = (
                    np.array([a.coord for a in atoms]),
                    np.array([a.bfactor for a in atoms]),
                )
        for line in filter(str.strip, file.read_text().splitlines()):
            rank, score, description, transform = line.split(" | ")
            _, _, c1, c2, name = description.split("_", 4)
            samples[name].append(
                (file.name, c1, c2, float(score), description, transform, int(rank))
            )
    rows = []
    for name, items in sorted(samples.items()):
        path = root / "assembly-inputs" / name
        residues, coords, raw = read_prediction(path)
        job = json.loads((path.resolve().parent / "run.json").read_text())
        chains = np.array([r[0] for r in residues])
        score_path = path.with_name(
            path.name.replace("_unrelaxed_rank_", "_scores_rank_")
        ).with_suffix(".json")
        source = dict(
            pdb_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            scores_sha256=hashlib.sha256(score_path.read_bytes()).hexdigest(),
            seed=job.get("seed"),
            msa_sha256=job.get("msa_sha256"),
        )
        for filename, c1, c2, original, description, transform, rank in items:
            aliases = filename.split("_plus_")
            selected = []
            for cid, alias in zip((c1, c2), aliases, strict=True):
                indices = np.flatnonzero(chains == cid)
                sequence = "".join(residues[i][2] for i in indices)
                segment = by_alias[alias]
                if sequence.count(segment) != 1:
                    raise ValueError(f"Ambiguous residue mapping {alias} in {name}")
                offset = sequence.index(segment)
                selected.append(indices[offset : offset + len(segment)])
            scores = confidence_scores(raw, coords, *selected, len(set(chains)))
            if c1 == c2:
                scores["iptm"] = None
            if abs(scores["plddt"] - original) > 0.01:
                raise ValueError(f"Interface mapping differs from upstream in {name}")
            transforms = {"upstream": transform}
            for method in ("all", "high", "weighted"):
                fits = [
                    fit(reps[a][0], coords[idx], reps[a][1], raw["plddt"][idx], method)
                    for a, idx in zip(aliases, selected, strict=True)
                ]
                transforms[method] = " ".join(
                    f"{v:.8g}" for v in relative_transform(*fits)
                )
            rows.append(
                dict(
                    pair=filename,
                    description=description,
                    rank=rank,
                    sample=name,
                    source=source,
                    chains=[c1, c2],
                    pae_ranges=[[int(idx[0]), int(idx[-1]) + 1] for idx in selected],
                    scores=scores,
                    transforms=transforms,
                )
            )
    return rows


def evaluate_arm(
    config, rows, output, score, alignment, restraints=None, pairs_only=False
):
    source = config.output.directory
    units = load_subunits(config.experiment.subunits)
    checkout = config.assembly.checkout
    if (
        subprocess.check_output(
            ["git", "-C", checkout, "rev-parse", "HEAD"], text=True
        ).strip()
        != REVISION
    ):
        raise ValueError("Unexpected CombFold revision")
    representatives = unified_library(source) / "assembly_output"
    digest = hashlib.sha256(
        json.dumps(
            [rows, score, alignment, pairs_only, REVISION], sort_keys=True
        ).encode()
    )
    files = [
        config.experiment.subunits,
        config.experiment.reference_pdb,
        source / "subunits.json",
        *sorted(representatives.glob("*.pdb")),
    ]
    if restraints is not None:
        files.append(restraints)
    for file in files:
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    signature = digest.hexdigest()
    if output.exists():
        if (output / "input.sha256").read_text().strip() != signature:
            raise ValueError(f"Inputs for {output} changed")
        return json.loads((output / "metrics.json").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "arm"
        reps = dest / "representatives"
        reps.mkdir(parents=True)
        for pdb in (unified_library(source) / "assembly_output").glob("*.pdb"):
            shutil.copy2(pdb, reps)
        transforms = dest / "transformations"
        transforms.mkdir()
        pair_rows = defaultdict(list)
        for row in rows:
            if pairs_only and row["scores"]["iptm"] is None:
                continue
            value = row["scores"][score]
            if value is None:
                raise ValueError("Global ipTM requires a pair-only comparison")
            pair_rows[row["pair"]].append((value, row))
        for pair, items in pair_rows.items():
            with (transforms / pair).open("w") as f:
                for rank, (value, row) in enumerate(
                    sorted(items, key=lambda item: (-item[0], item[1]["rank"])), 1
                ):
                    print(
                        f"{rank} | {value} | {row['description']} | {row['transforms'][alignment]}",
                        file=f,
                    )
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = (
            str(ROOT / ".tools/lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        )
        with (dest / "assembly.log").open("w") as log:
            completed = subprocess.run(
                [
                    sys.executable,
                    ROOT / "scripts/assemble_transforms.py",
                    checkout,
                    source / "subunits.json",
                    dest,
                    *([restraints] if restraints else []),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if completed.returncode not in (0, 3):
            raise RuntimeError((dest / "assembly.log").read_text()[-2000:])
        scores = []
        for pdb in sorted((dest / "assembled_results").glob("*.pdb")):
            entry = score_structure(pdb, config.experiment.reference_pdb, units)
            entry.pop("mapping")
            scores.append(dict(file=pdb.name, **entry))
        (dest / "metrics.json").write_text(
            json.dumps(scores, indent=2, allow_nan=False)
        )
        (dest / "input.sha256").write_text(signature + "\n")
        dest.rename(output)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/exo9.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--experiments",
        type=Path,
        default=ROOT / "configs/experiments/fixed-inputs.yaml",
    )
    args = parser.parse_args()
    c = Config.load(args.config)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = extract_library(c)
    (out / "library.json").write_text(json.dumps(rows, indent=2))
    import yaml

    design = yaml.safe_load(args.experiments.read_text())
    summary = {}
    for arm in design["arms"]:
        score, alignment, pairs = arm["score"], arm["alignment"], arm["pairs_only"]
        label = f"{score}-{alignment}" + ("-pairs" if pairs else "")
        print(label, flush=True)
        metrics = evaluate_arm(c, rows, out / label, score, alignment, pairs_only=pairs)
        summary[label] = [
            {
                k: m[k]
                for k in (
                    "file",
                    "tm_score_native",
                    "mean_dockq_observed",
                    "ca_rmsd_angstrom",
                    "ca_lddt",
                    "complete",
                )
            }
            for m in metrics
        ]
        (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
