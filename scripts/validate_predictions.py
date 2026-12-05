"""Validate CombFold inputs and compare a matched Intel/reference model pair."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from human_exosome.evaluation.prediction import invalid_number, read_prediction


def compare(candidate, reference):
    names, x, a = read_prediction(candidate)
    ref_names, y, b = read_prediction(reference)
    model_tags = [path.stem.rsplit("_rank_", 1)[1].split("_", 1)[1]
                  for path in (candidate, reference)]
    if names != ref_names or model_tags[0] != model_tags[1]:
        raise ValueError("Residues, model or seed differ")
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    u, _, vt = np.linalg.svd(x.T @ y)
    u[:, -1] *= np.linalg.det(u @ vt)
    squared = np.sum((x @ u @ vt - y) ** 2, axis=1)
    from tmtools import tm_align
    sequence = "".join(aa for _, _, aa in names)
    fit = tm_align(x, y, sequence, sequence, alignment=(sequence, sequence))
    metrics = {"ca_rmsd_angstrom": float(np.sqrt(squared.mean())),
               "tm_score": fit.tm_norm_chain2}
    for key in a:
        delta = np.abs(a[key] - b[key])
        metrics[key + "_mae"] = float(delta.mean())
        metrics[key + "_max_abs"] = float(delta.max())
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    tolerance = parser.add_mutually_exclusive_group()
    tolerance.add_argument("--write-limits", type=Path, help="Calibrate a regression envelope with two reference runs")
    tolerance.add_argument("--limits", type=Path, help="JSON with calibrated upper error bounds and minimum TM-score")
    args = parser.parse_args()
    metadata = []
    for structure in (args.candidate, args.reference):
        run = json.loads((structure.parent / "run.json").read_text())
        msa = structure.parent / (run["name"] + ".a3m")
        keys = ("weight_sha256", "sequence", "seed", "models", "recycles", "model_type",
                "msa_mode", "precision")
        config = json.loads((structure.parent / "config.json").read_text())
        metadata.append(([run[key] for key in keys], config, msa.read_bytes()))
    if metadata[0] != metadata[1]:
        raise SystemExit("Model settings, weights or MSA inputs differ")
    values = compare(args.candidate, args.reference)
    print(json.dumps(values, indent=2))
    if args.write_limits:
        # This is a workload-specific engineering regression bound from two runs.
        # Use the PDB/JSON reporting precision as a floor for rounded quantities.
        limits = {key: max(0.01, 2 * value) for key, value in values.items()}
        limits["ca_rmsd_angstrom"] = max(0.001, 2 * values["ca_rmsd_angstrom"])
        limits["tm_score"] = max(0, 1 - max(1e-6, 2 * (1 - values["tm_score"])))
        args.write_limits.write_text(json.dumps(limits, indent=2) + "\n")
    if args.limits:
        limits = json.loads(args.limits.read_text(), parse_constant=invalid_number)
        if not limits:
            raise SystemExit("No numerical limits supplied")
        for key, limit in limits.items():
            if key not in values or not np.isfinite(limit):
                raise SystemExit(f"Invalid bound for {key}")
            outside = values[key] < limit if key == "tm_score" else values[key] > limit
            if outside:
                raise SystemExit(f"{key} outside reference tolerance {limit}")
