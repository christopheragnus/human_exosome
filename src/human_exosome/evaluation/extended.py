"""Reconstruct EXO9, EXO10 and EXO11 from the same model-1 weights and seed."""

import argparse
import json
from pathlib import Path
import tempfile
from human_exosome.assembly.combfold import assemble, prepare
from human_exosome.config import Config
from human_exosome.evaluation.metrics import report
from human_exosome.msa import ROOT, lock
from human_exosome.scheduler import Store, run_stage, validate_output
from human_exosome.subunits import load_subunits


def import_model_one(parent, fasta, dest, config):
    record = json.loads((parent / "run.json").read_text())
    s = config.prediction
    expected = dict(
        sequence=fasta.read_text().splitlines()[1],
        seed=s.seed,
        recycles=s.num_recycles,
        max_seq=s.max_seq,
        max_extra_seq=s.max_extra_seq,
        model_type=s.model,
        backend=s.accelerator,
        precision="fp32",
        msa_mode=config.msa.mode,
        num_seeds=1,
    )
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Mismatched inputs or settings in {parent}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "selected"
        stage.mkdir()
        matches = list(parent.glob(f"*_unrelaxed_rank_*_model_1_seed_{s.seed:03d}.pdb"))
        if len(matches) != 1:
            raise ValueError(f"Expected one model 1 in {parent}")
        pdb = matches[0]
        scores = pdb.with_name(
            pdb.name.replace("_unrelaxed_rank_", "_scores_rank_")
        ).with_suffix(".json")
        for path in (pdb, scores):
            (stage / path.name).symlink_to(path.resolve())
        record.update(
            source_job=str(parent.resolve()),
            source_model_count=record["models"],
            selected_model=1,
            models=1,
        )
        (stage / "run.json").write_text(json.dumps(record, indent=2))
        validate_output(stage, fasta, s)
        stage.rename(dest)


def reconstruct(target, added_only=False):
    config = Config.load(ROOT / f"configs/{target}.yaml")
    config.prediction.num_models = 1
    config.output.directory = ROOT / "runs/phase3" / f"{target}-model1"
    root = config.output.directory
    units = load_subunits(config.experiment.subunits)
    search = [ROOT / "runs" / n for n in ("exo9", "exo10", "exo11")] + [
        root.parent / f"{n}-model1" for n in ("exo9", "exo10") if n != target
    ]
    with lock(root / ".orchestration.lock"):
        store = Store(config)
        fastas = prepare(config, units, "pairs")
        if added_only:
            added = {"exo10": "RRP44", "exo11": "RRP6"}[target]
            incremental = [f for f in fastas if added in f.stem.split("_")]
            run_stage(config, store, incremental, "pairs")
            return {"incremental_pairs": len(incremental)}
        # Reuse the Phase 2 groups unchanged throughout the extension series.
        core = Config.load(ROOT / "configs/exo9.yaml")
        groups = sorted((core.output.directory / "groups-fastas").glob("*.fasta"))
        gf = root / "groups-fastas"
        gf.mkdir(exist_ok=True)
        for f in groups:
            if not (gf / f.name).exists():
                (gf / f.name).symlink_to(f)
        for stage, files in [("pairs", fastas), ("groups", sorted(gf.glob("*.fasta")))]:
            (root / stage).mkdir(exist_ok=True)
            pending = []
            for f in files:
                store.add(f, stage, config.prediction)
                dest = root / stage / f.stem
                if not dest.is_dir():
                    parent = next(
                        (
                            previous / stage / f.stem
                            for previous in search
                            if (previous / stage / f.stem / "run.json").is_file()
                        ),
                        None,
                    )
                    if parent is not None:
                        import_model_one(parent, f, dest, config)
                if dest.exists():
                    rec = validate_output(dest, f, config.prediction)
                    with store.connect() as db:
                        state = db.execute(
                            "select status from jobs where id=?", (f.stem,)
                        ).fetchone()[0]
                    if state != "completed":
                        store.transition(
                            f.stem,
                            "completed",
                            device=int(rec["gpu"]),
                            msa=rec["msa"],
                            seconds=rec["seconds"],
                            peak_vram_bytes=rec.get("sampled_peak_vram_bytes"),
                        )
                else:
                    pending.append(f)
            # The exploratory workers may still be publishing two full-ensemble dimers.
            # Their results can be imported on the next invocation if interrupted.
            run_stage(config, store, pending, stage)
        jobs = store.outputs("pairs") + store.outputs("groups")
        return report(config, units, assemble(config, jobs), jobs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("targets", nargs="+", choices=["exo9", "exo10", "exo11"])
    p.add_argument(
        "--added-only",
        action="store_true",
        help="Precompute just the added catalytic subunit pairs",
    )
    a = p.parse_args()
    if a.added_only and "exo9" in a.targets:
        p.error("--added-only requires exo10 or exo11")
    for target in a.targets:
        print(reconstruct(target, a.added_only), flush=True)


if __name__ == "__main__":
    main()
