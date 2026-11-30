"""Apply a locked development-selected score/alignment to a separate input library."""

import argparse
import json
from pathlib import Path
import yaml
from human_exosome.config import Config
from human_exosome.evaluation.ablation import evaluate_arm, extract_library

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument(
        "--input-run", type=Path, help="Completed alternative group or domain assembly"
    )
    p.add_argument(
        "--design", type=Path, default=Path("configs/experiments/combined.yaml")
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cfg = Config.load(a.config)
    if a.input_run:
        cfg.output.directory = a.input_run.resolve()
    d = yaml.safe_load(a.design.read_text())
    result = evaluate_arm(cfg, extract_library(cfg), a.output.resolve(), **d)
    if not result:
        print("No complete assembly")
        raise SystemExit(0)
    print(
        json.dumps(
            {
                k: result[0][k]
                for k in ("complete", "tm_score_native", "mean_dockq_observed")
            }
        )
    )
