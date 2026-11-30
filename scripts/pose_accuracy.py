"""Compare each transformation with the native ligand pose after anchoring its partner."""

import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation
from human_exosome.assembly.alignment import fit
from human_exosome.config import Config
from human_exosome.evaluation.metrics import canonical_coordinates
from human_exosome.subunits import load_subunits


def evaluate(c, library):
    units = load_subunits(c.experiment.subunits)
    reps = c.output.directory / "assembly/_unified_representation/assembly_output"
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "mapped.pdb"
        native = canonical_coordinates(c.experiment.reference_pdb, units, output)[0]
        mappings = {}
        for p in sorted(reps.glob("*.pdb")):
            coords = canonical_coordinates(p, units, output)[0]
            ids = sorted(coords.keys() & native.keys())
            moving = np.array([coords[i] for i in ids])
            fixed = np.array([native[i] for i in ids])
            r, t = fit(moving, fixed, np.ones(len(ids)), np.ones(len(ids)), "all")
            mappings[p.stem] = (moving, fixed, r, t)
    per_pair = {}
    for row in library:
        first, second = row["pair"].split("_plus_")
        _, _, r, t = mappings[first]
        mobile, experimental, _, _ = mappings[second]
        scores = per_pair.setdefault(row["pair"], {})
        for mode, trans in row["transforms"].items():
            values = np.fromstring(trans, sep=" ")
            values[1] *= -1
            ligand = Rotation.from_euler("xyz", values[:3]).apply(mobile) + values[3:]
            rmsd = np.sqrt(
                np.mean(np.sum((ligand @ r.T + t - experimental) ** 2, axis=1))
            )
            scores.setdefault(mode, []).append(float(rmsd))
    return {
        pair: {
            mode: dict(n=len(values), median_angstrom=float(np.median(values)))
            for mode, values in modes.items()
        }
        for pair, modes in per_pair.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/exo9.yaml")
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    a.output.write_text(
        json.dumps(
            evaluate(Config.load(a.config), json.loads(a.library.read_text())), indent=2
        )
        + "\n"
    )
