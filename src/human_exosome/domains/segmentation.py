"""Contiguous, one-based partitions for same-chain CombFold assembly."""

import json
import numpy as np
from ..subunits import combfold_schema
from ..msa import ROOT


def partition(length, cuts):
    bounds = [0, *sorted(set(cuts)), length]
    if any(b <= a for a, b in zip(bounds, bounds[1:])):
        raise ValueError("Domain cut outside the protein")
    return [(a + 1, b) for a, b in zip(bounds, bounds[1:])]


def annotation_cuts(features):
    domains = sorted((f["start"], f["end"]) for f in features if f["type"] == "Domain")
    return [
        (left[1] + right[0] - 1) // 2
        for left, right in zip(domains, domains[1:])
        if left[1] < right[0]
    ]


def pae_cuts(pae, min_length=60, min_contrast=3.0, max_domains=4, disorder=()):
    """Bisect the block with largest excess inter-block over intra-block PAE (Å)."""
    pae = np.asarray(pae, dtype=float)
    if (
        pae.ndim != 2
        or pae.shape[0] != pae.shape[1]
        or not np.isfinite(pae).all()
        or np.any(pae < 0)
    ):
        raise ValueError("Expected a square nonnegative PAE matrix")
    matrix = (pae + pae.T) / 2
    ps = np.pad(matrix.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def mean(a, b, c, d):
        return (ps[b, d] - ps[a, d] - ps[b, c] + ps[a, c]) / ((b - a) * (d - c))

    cuts = []
    for _ in range(max_domains - 1):
        candidates = []
        for start, end in partition(len(pae), cuts):
            a = start - 1
            for k in range(a + min_length, end - min_length + 1):
                if disorder and not any(s <= k <= e for s, e in disorder):
                    continue
                contrast = (
                    mean(a, k, k, end) - (mean(a, k, a, k) + mean(k, end, k, end)) / 2
                )
                candidates.append((contrast, k))
        if not candidates or max(candidates)[0] < min_contrast:
            break
        cuts.append(max(candidates)[1])
    return sorted(cuts)


def segmented_schema(units, names, method, pae_by_unit):
    records = json.loads((ROOT / "data/references/uniprot_features.json").read_text())
    schema = combfold_schema(units)
    for name in names:
        u = units[name]
        features = records[u.accession]
        if features["sequence_version"] != u.sequence_version:
            raise ValueError(f"Sequence version changed for {name}")
        ann = features["features"]
        if method == "annotation":
            cuts = annotation_cuts(ann)
        elif method == "pae":
            cuts = pae_cuts(pae_by_unit[name])
        elif method == "disorder":
            intervals = [
                (f["start"], f["end"])
                for f in ann
                if f["description"].lower() == "disordered"
            ]
            cuts = pae_cuts(pae_by_unit[name], disorder=intervals) if intervals else []
        else:
            raise ValueError(f"Unknown segmentation {method}")
        if not cuts:
            continue
        schema.pop(name)
        for i, (start, end) in enumerate(partition(len(u.sequence), cuts), 1):
            label = f"{name}D{i}"
            schema[label] = dict(
                name=label,
                chain_names=u.chain_names,
                start_res=u.start_res + start - 1,
                sequence=u.sequence[start - 1 : end],
            )
    return schema
