"""Descriptive statistics with the prediction seed as the replicate."""

import numpy as np

METRICS = ("tm_score_native", "mean_dockq_observed", "ca_rmsd_angstrom", "ca_lddt")


def distributions(ranked_runs):
    if not ranked_runs:
        raise ValueError("No prediction seeds supplied")

    def describe(values):
        data = np.asarray([v for v in values if v is not None], dtype=float)
        if not len(data):
            return dict(n=0)
        return dict(
            n=len(data),
            mean=float(data.mean()),
            median=float(np.median(data)),
            min=float(data.min()),
            max=float(data.max()),
            sample_sd=float(data.std(ddof=1)) if len(data) > 1 else None,
        )

    return {
        key: dict(
            attempted_seeds=len(ranked_runs),
            assembled_seeds=sum(bool(run) for run in ranked_runs),
            top_rank_by_seed=describe([run[0][key] for run in ranked_runs if run]),
            ranks_within_seed=[
                describe([model[key] for model in run]) for run in ranked_runs
            ],
        )
        for key in METRICS
    }
