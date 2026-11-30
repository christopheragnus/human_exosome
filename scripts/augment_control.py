"""Predict upstream-selected trimers after calibrating the dimer-only symmetry control."""

import argparse
from human_exosome.config import Config
from human_exosome.assembly.combfold import assemble, collect, prepare
from human_exosome.evaluation.ablation import extract_library, evaluate_arm
from human_exosome.evaluation.metrics import report
from human_exosome.scheduler import Store, run_stage
from human_exosome.subunits import load_subunits
from human_exosome.msa import ROOT, lock


def augment(config, parent, root, arms):
    root = root.resolve()
    cfg = config.model_copy(deep=True)
    cfg.output.directory = root
    cfg.assembly.predict_groups = True
    units = load_subunits(cfg.experiment.subunits)
    with lock(root / ".orchestration.lock"):
        store = Store(cfg)
        fastas = prepare(cfg, units, "pairs")
        jobs = []
        folder = root / "pairs"
        folder.mkdir(exist_ok=True)
        for f in fastas:
            dest = folder / f.stem
            source = parent / "pairs" / f.stem
            if source.is_dir() and not dest.exists():
                dest.symlink_to(source.resolve(), target_is_directory=True)
        run_stage(cfg, store, fastas, "pairs")
        pairs = store.outputs("pairs")
        groups = prepare(cfg, units, "groups", collect(root, pairs, "pair-inputs"))
        run_stage(cfg, store, groups, "groups")
        jobs = pairs + store.outputs("groups")
        try:
            assembled = assemble(cfg, jobs)
        except RuntimeError as exc:
            if "no ranked assemblies" not in str(exc):
                raise
        else:
            report(cfg, units, assembled, jobs)
        rows = extract_library(cfg)
        for strategy, method in [
            ("plddt", "upstream"),
            ("authors_pae", "upstream"),
            ("inter_pae", "upstream"),
            ("plddt", "weighted"),
        ]:
            dest = arms / str(cfg.prediction.seed) / f"{strategy}-{method}"
            evaluate_arm(cfg, rows, dest.resolve(), strategy, method)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--config", default="configs/archaeal.yaml")
    a = p.parse_args()
    for seed in a.seeds:
        c = Config.load(a.config)
        name = c.experiment.name
        base = (
            c.output.directory
            if seed == c.prediction.seed
            else ROOT / f"runs/phase3/{name}-seeds/predictions-{seed}"
        )
        c.prediction.seed = seed
        augment(
            c,
            base,
            ROOT / f"runs/phase3/{name}-trimers-{seed}",
            ROOT / f"runs/phase3/{name}-trimer-seeds",
        )
