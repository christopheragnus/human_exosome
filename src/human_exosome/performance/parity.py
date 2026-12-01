"""Matched scientific gates for the performance study."""

import json
import tempfile
from pathlib import Path
import numpy as np

from ..config import Config
from ..evaluation.metrics import score_structure
from ..evaluation.prediction import read_prediction
from ..msa import ROOT
from ..subunits import load_subunits


def accuracy(name, pdb, sequences):
    if name.endswith("-direct"):
        target = name.removesuffix("-direct")
    elif name == "PNP_PNP":
        target = "pnpase"
    elif name == "RRP44_RRP6":
        target = "exo11"
    elif ":" in ":".join(sequences):
        target = "exo9"
    elif name == "MTR3":
        target = "exo9"
    else:
        return {}
    cfg = Config.load(ROOT / f"configs/{target}.yaml")
    units = load_subunits(cfg.experiment.subunits)
    if name == "PNP_PNP":
        # The fixed A/B interface in the reference homotrimer is the paired dimer control.
        units = {"PNP": units["PNP"].model_copy(update={"chain_names": ["A", "B"]})}
    selected = [
        (u, c) for u in units.values() for c in u.chain_names if u.sequence in sequences
    ]
    if sorted(u.sequence for u, c in selected) != sorted(sequences):
        raise ValueError(f"Cannot map reference chains for {name}")
    used = set()
    mapping = {}
    for i, seq in enumerate(sequences):
        chain = next(c for u, c in selected if u.sequence == seq and c not in used)
        used.add(chain)
        mapping[chr(65 + i)] = chain
    subset = {u.name: u for u, _ in selected}
    with tempfile.TemporaryDirectory() as tmp:
        remapped = Path(tmp) / "model.pdb"
        remapped.write_text(
            "\n".join(
                line[:21] + mapping[line[21]] + line[22:]
                for line in pdb.read_text().splitlines()
                if line.startswith("ATOM")
            )
            + "\nEND\n"
        )
        r = score_structure(remapped, cfg.experiment.reference_pdb, subset)
    return {k: r[k] for k in ("complete", "tm_score_native", "mean_dockq_observed")}


def compare(name, folder, reference, sequence):
    run = json.loads((folder / "run.json").read_text())
    baseline = json.loads((reference / "run.json").read_text())
    keys = (
        "sequence",
        "seed",
        "models",
        "num_seeds",
        "model_type",
        "msa_sha256",
        "msa_mode",
        "max_seq",
        "max_extra_seq",
        "recycles",
    )
    if (
        any(run.get(k) != baseline.get(k) for k in keys)
        or baseline["precision"] != "fp32"
    ):
        raise ValueError(f"Unmatched inputs or FP32 settings for {name}")
    suffix = "ptm" if run["model_type"] == "alphafold2_ptm" else "multimer_v3"
    weight = f"params_model_1_{suffix}.npz"
    if run["weight_sha256"][weight] != baseline["weight_sha256"][weight]:
        raise ValueError(f"Active model weights differ for {name}")
    pattern = (
        f"*_unrelaxed_rank_*_{run['model_type']}_model_1_seed_{run['seed']:03d}.pdb"
    )
    (pdb,) = folder.glob(pattern)
    (ref,) = reference.glob(pattern)
    chains = sequence.split(":")
    ids, _, scores = read_prediction(pdb, chains)
    other, _, base = read_prediction(ref, chains)
    if ids != other:
        raise ValueError("Residue mapping differs")
    diff = {
        "mean_plddt_delta": abs(float(scores["plddt"].mean() - base["plddt"].mean())),
        "pae_mae": float(np.abs(scores["pae"] - base["pae"]).mean()),
        "ptm_delta": abs(float(scores["ptm"] - base["ptm"])),
    }
    if "iptm" in base:
        diff["iptm_delta"] = abs(float(scores["iptm"] - base["iptm"]))
    result = accuracy(name, pdb, chains)
    native = accuracy(name, ref, chains)
    if result:
        diff["tm_loss"] = native["tm_score_native"] - result["tm_score_native"]
        if native["mean_dockq_observed"] is not None:
            diff["dockq_loss"] = (
                native["mean_dockq_observed"] - result["mean_dockq_observed"]
            )
    limits = dict(
        mean_plddt_delta=1,
        pae_mae=0.5,
        ptm_delta=0.02,
        iptm_delta=0.02,
        tm_loss=0.01,
        dockq_loss=0.02,
    )
    return dict(
        passed=all(v <= limits[k] + 1e-12 for k, v in diff.items())
        and result.get("complete", True),
        differences=diff,
        accuracy=result,
    )
