"""Run incrementally from verified Phase 2 predictions, keeping model settings fixed."""

import argparse
from human_exosome.config import Config
from human_exosome.evaluation.extended import extend

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["exo10", "exo11"])
    args = parser.parse_args()
    print(
        extend(
            Config.load(f"configs/{args.target}.yaml"),
            Config.load("configs/exo9.yaml"),
            Config.load("configs/exo10.yaml") if args.target == "exo11" else None,
        )
    )
