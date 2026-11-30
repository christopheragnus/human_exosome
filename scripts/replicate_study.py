"""Repeat the baseline and scoring arms from independent AFM seeds on a control."""

import argparse
from pathlib import Path
from human_exosome.cli import execute
from human_exosome.config import Config
from human_exosome.evaluation.ablation import evaluate_arm, extract_library

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        cfg = Config.load(args.config)
        if seed != cfg.prediction.seed:
            cfg.output.directory = args.output.resolve() / f"predictions-{seed}"
        cfg.prediction.seed = seed
        try:
            execute("pipeline", cfg)
        except RuntimeError as exc:
            if "no ranked assemblies" not in str(exc):
                raise
        rows = extract_library(cfg)
        for strategy, method in [
            ("plddt", "upstream"),
            ("authors_pae", "upstream"),
            ("inter_pae", "upstream"),
            ("plddt", "weighted"),
        ]:
            dest = args.output.resolve() / str(seed) / f"{strategy}-{method}"
            if not (dest / "metrics.json").is_file():
                evaluate_arm(cfg, rows, dest, strategy, method)
