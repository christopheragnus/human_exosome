"""Summarize top-ranked variation by seed separately from within-seed rankings."""

import argparse
import json
from pathlib import Path
from human_exosome.evaluation.statistics import distributions

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    a = parser.parse_args()
    groups = {}
    for method in (
        "plddt-upstream",
        "authors_pae-upstream",
        "inter_pae-upstream",
        "plddt-weighted",
    ):
        runs = [
            json.loads((a.root / str(seed) / method / "metrics.json").read_text())
            for seed in a.seeds
        ]
        groups[method] = dict(seeds=a.seeds, statistics=distributions(runs))
    a.output.write_text(json.dumps(groups, indent=2) + "\n")
