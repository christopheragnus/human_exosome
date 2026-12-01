"""Validate every subcomplex and the ranked top assembly against a paired FP32 run."""

import json

from .parity import compare
from .bench import fixtures, write


def evaluate_batch(candidate, reference):
    rows = fixtures()
    results = {}
    for name, row in rows.items():
        stage = row["stage"]
        if stage in ("pairs", "groups"):
            results[name] = compare(
                name,
                candidate / stage / name,
                reference / stage / name,
                row["sequence"],
            )

    def top(path):
        model = json.loads((path / "evaluation.json").read_text())["ranked"][0]
        return {
            k: model[k]
            for k in (
                "complete",
                "tm_score_native",
                "mean_dockq_observed",
                "interfaces",
                "combfold_score",
            )
        }

    baseline = top(reference)
    assembled = top(candidate)
    passed = (
        assembled["complete"]
        and baseline["tm_score_native"] - assembled["tm_score_native"] <= 0.01
        and baseline["mean_dockq_observed"] - assembled["mean_dockq_observed"] <= 0.02
        and all(x["passed"] for x in results.values())
    )

    def ranking(path):
        return [
            {
                k: model[k]
                for k in (
                    "file",
                    "combfold_rank",
                    "combfold_score",
                    "tm_score_native",
                    "mean_dockq_observed",
                )
            }
            for model in json.loads((path / "evaluation.json").read_text())["ranked"]
        ]

    result = dict(
        ranking=ranking(candidate),
        reference_ranking=ranking(reference),
        reference=str(reference),
        top=assembled,
        reference_top=baseline,
        passed=passed,
        subcomplexes=results,
    )
    write(candidate / "batch-parity.json", result)
    return result
