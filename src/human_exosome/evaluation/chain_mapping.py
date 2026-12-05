"""Export only the author chains assigned to target UniProt accessions."""

from Bio.PDB import MMCIFParser, PDBIO, Structure, Model, Select
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


class ProteinAtoms(Select):
    def accept_residue(self, residue):
        return residue.id[0] == " "


def export_reference(cif, units, output):
    fields = MMCIF2Dict(str(cif))
    assignments = {}
    for accession, chain in zip(
        fields["_struct_ref_seq.pdbx_db_accession"],
        fields["_struct_ref_seq.pdbx_strand_id"],
        strict=True,
    ):
        assignments.setdefault(accession, set()).add(chain)
    source = MMCIFParser(QUIET=True).get_structure("native", cif)[0]
    result = Structure.Structure("reference")
    model = Model.Model(0)
    result.add(model)
    mapping = {}
    for unit in units.values():
        ids = sorted(assignments[unit.accession])
        if len(ids) != len(unit.chain_names):
            raise ValueError(f"Ambiguous author chains for {unit.accession}: {ids}")
        for author, target in zip(ids, unit.chain_names, strict=True):
            chain = source[author].copy()
            chain.id = target
            model.add(chain)
            mapping[target] = dict(accession=unit.accession, author_chain=author)
    writer = PDBIO()
    writer.set_structure(result)
    writer.save(str(output), ProteinAtoms())
    return mapping


def equivalent_assignment(units, candidate, reference):
    """Maximize matched positions then minimize global fitted RMSD for identical copies."""
    from itertools import permutations, product
    import numpy as np

    groups = [u.chain_names for u in units.values()]
    if all(len(g) == 1 for g in groups):
        return {c: c for g in groups for c in g}
    best = None
    assignment = None
    for choices in product(*(permutations(g) for g in groups)):
        mapping = {a: b for g, p in zip(groups, choices) for a, b in zip(g, p)}
        pairs = [
            (coord, reference[mapping[c], i])
            for (c, i), coord in candidate.items()
            if (mapping[c], i) in reference
        ]
        if len(pairs) < 3:
            continue
        a, b = np.array(pairs).transpose(1, 0, 2)
        a -= a.mean(0)
        b -= b.mean(0)
        u, _, v = np.linalg.svd(a.T @ b)
        u[:, -1] *= np.linalg.det(u @ v)
        key = (-len(pairs), float(np.mean((a @ u @ v - b) ** 2)))
        if best is None or key < best:
            best, assignment = key, mapping
    if assignment is None:
        raise ValueError("No valid symmetry-equivalent chain assignment")
    return assignment
