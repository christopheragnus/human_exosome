"""Validate provenance and segregate experimental assembly and validation restraints."""

import csv
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Restraint:
    chain_a: str
    pos_a: int
    chain_b: str
    pos_b: int
    lower: float
    upper: float
    weight: float
    source: str
    split: str


def load_links(file, units):
    positions = {
        c: range(u.start_res, u.start_res + len(u.sequence))
        for u in units.values()
        for c in u.chain_names
    }
    links = []
    seen = set()
    with file.open() as handle:
        for r in csv.DictReader(handle, delimiter="\t"):
            a, b = r["chain_a"], r["chain_b"]
            i, j = int(r["pos_a"]), int(r["pos_b"])
            lo, hi, w = map(float, (r["lower"], r["upper"], r["weight"]))
            identity = tuple(sorted(((a, i), (b, j))))
            if (
                identity in seen
                or (a, i) == (b, j)
                or i not in positions.get(a, ())
                or j not in positions.get(b, ())
                or not 0 <= lo < hi
                or not math.isfinite(hi)
                or not 0 < w <= 1
                or not r["source"].strip()
                or r["split"] not in ("assembly", "holdout")
            ):
                raise ValueError(f"Invalid or duplicate restraint {identity}")
            seen.add(identity)
            links.append(Restraint(a, i, b, j, lo, hi, w, r["source"], r["split"]))
    return links


def write_assembly_links(links, path):
    path.write_text(
        "".join(
            f"{r.pos_a} {r.chain_a} {r.pos_b} {r.chain_b} {r.lower} {r.upper} {r.weight}\n"
            for r in links
            if r.split == "assembly"
        )
    )


def assess_links(links, coords):
    results = []
    for r in links:
        a, b = (r.chain_a, r.pos_a), (r.chain_b, r.pos_b)
        d = (
            float(np.linalg.norm(coords[a] - coords[b]))
            if a in coords and b in coords
            else None
        )
        results.append(
            dict(
                link=[*a, *b],
                source=r.source,
                split=r.split,
                distance=d,
                satisfied=None if d is None else r.lower <= d <= r.upper,
            )
        )
    return results
