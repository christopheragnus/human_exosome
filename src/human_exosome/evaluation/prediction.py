import json
import string

import numpy as np
from Bio.Data.PDBData import protein_letters_3to1


def invalid_number(value):
    raise ValueError(f"Non-finite JSON number {value}")


def read_prediction(pdb, expected=None):
    prefix, tag = pdb.stem.rsplit("_unrelaxed_rank_", 1)
    score_path = pdb.with_name(f"{prefix}_scores_rank_{tag}.json")
    scores = json.loads(score_path.read_text(), parse_constant=invalid_number)
    coords, factors, residues = [], [], []
    residue_b_factors = {}
    for line in pdb.read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        xyz = [float(line[i : i + 8]) for i in (30, 38, 46)]
        bf = float(line[60:66])
        if not np.isfinite([*xyz, bf]).all() or not 0 <= bf <= 100:
            raise ValueError(f"Invalid atom in {pdb}")
        resid = (line[21], int(line[22:26]))
        if residue_b_factors.setdefault(resid, bf) != bf:
            raise ValueError(f"Inconsistent atom pLDDT at {resid} in {pdb}")
        if line[12:16].strip() == "CA":
            coords.append(xyz)
            factors.append(bf)
            residues.append(
                (line[21], int(line[22:26]), protein_letters_3to1.get(line[17:20], "X"))
            )
    n = len(coords)
    chains = list(dict.fromkeys(chain for chain, _, _ in residues))
    chain_ids = string.ascii_uppercase + string.ascii_lowercase + string.digits
    if not n or n != len(residue_b_factors) or chains != list(chain_ids[: len(chains)]):
        raise ValueError(f"Unexpected chains in {pdb}")
    sequences = expected or [
        "".join(aa for c, _, aa in residues if c == chain) for chain in chains
    ]
    if residues != [
        (chain, i, aa)
        for chain, seq in zip(chains, sequences, strict=True)
        for i, aa in enumerate(seq, 1)
    ]:
        raise ValueError(f"Sequence or numbering mismatch in {pdb}")
    shapes = {"plddt": (n,), "pae": (n, n), "ptm": ()}
    if len(chains) > 1:
        shapes["iptm"] = ()
    for key, shape in shapes.items():
        value = np.asarray(scores[key], dtype=float)
        if value.shape != shape or not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError(f"Invalid {key} in {pdb}")
        upper = {"iptm": 1, "ptm": 1, "plddt": 100}.get(key, np.inf)
        if np.any(value > upper):
            raise ValueError(f"Invalid {key} in {pdb}")
        scores[key] = value
    np.testing.assert_allclose(factors, scores["plddt"], atol=0.011, rtol=0)
    return residues, np.asarray(coords), {key: scores[key] for key in shapes}
