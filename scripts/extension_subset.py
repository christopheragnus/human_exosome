"""Measure added-subunit placement on an explicitly named subset of extension dimers."""

import argparse
from pathlib import Path
from human_exosome.assembly.combfold import assemble, prepare
from human_exosome.config import Config
from human_exosome.evaluation.extended import import_model_one
from human_exosome.evaluation.metrics import report
from human_exosome.msa import ROOT
from human_exosome.subunits import load_subunits

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=["exo10", "exo11"], required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("additional", type=Path, nargs="+")
    args = p.parse_args()
    c = Config.load(ROOT / f"configs/{args.target}.yaml")
    c.prediction.num_models = 1
    c.output.directory = args.output.resolve()
    units = load_subunits(c.experiment.subunits)
    fastas = {f.stem: f for f in prepare(c, units, "pairs")}
    base = args.base.resolve()
    jobs = sorted(p.parent for p in (base / "pairs").glob("*/run.json"))
    jobs += sorted(p.parent for p in (base / "groups").glob("*/run.json"))
    for parent in args.additional:
        dest = c.output.directory / "pairs" / parent.name
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            import_model_one(parent.resolve(), fastas[parent.name], dest, c)
        jobs.append(dest)
    if len({p.name for p in jobs}) != len(jobs):
        raise ValueError("Repeated subcomplex")
    results = assemble(c, jobs)
    print(report(c, units, results, jobs))
