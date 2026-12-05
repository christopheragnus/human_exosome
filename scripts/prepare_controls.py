"""Prepare deposited protein constructs from RCSB biological assembly 1 coordinates."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import string
from Bio.PDB import MMCIFParser, Model, PDBIO, Structure
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from human_exosome.evaluation.chain_mapping import ProteinAtoms
from human_exosome.msa import ROOT

TARGETS = {
    "yeast": (
        "4IFD",
        ["RRP45", "SKI6", "RRP43", "RRP46", "RRP42", "MTR3", "RRP40", "RRP4", "CSL4"],
    ),
    "archaeal": ("2BR2", ["RRP42", "RRP41"]),
    "pnpase": ("3CDI", ["PNP"]),
    "combfold6f0k": ("6F0K", ["ActA", "ActB", "ActC", "ActD", "ActE", "ActF", "ActH"]),
}


def prepare(name, cache):
    pdb, names = TARGETS[name]
    file = cache / (pdb + "-assembly1.cif.gz")
    url = "https://files.rcsb.org/download/" + file.name
    with gzip.open(file, "rt") as f:
        data = MMCIF2Dict(f)
    with gzip.open(file, "rt") as f:
        coords = MMCIFParser(auth_chains=False, QUIET=True).get_structure(pdb, f)[0]
    seqs = dict(
        zip(
            data["_entity_poly.entity_id"],
            data["_entity_poly.pdbx_seq_one_letter_code_can"],
            strict=True,
        )
    )
    assigned = sorted(
        set(zip(data["_atom_site.label_entity_id"], data["_atom_site.label_asym_id"]))
    )
    units = {}
    structure = Structure.Structure(name)
    model = Model.Model(0)
    structure.add(model)
    available = iter(string.ascii_uppercase + string.ascii_lowercase)
    records = {}
    for n, label in enumerate(names, 1):
        entity = str(n)
        seq = seqs[entity].replace("\n", "")
        aliases = []
        for eid, original in assigned:
            if eid != entity:
                continue
            chain = coords[original].copy()
            chain.id = next(available)
            aliases.append(chain.id)
            records[chain.id] = dict(entity=eid, label_asym_id=original)
            model.add(chain)
        if not aliases:
            raise ValueError(f"Missing {label}")
        units[label] = dict(
            name=label,
            accession=f"{pdb}_{entity}",
            gene=label,
            isoform="deposited construct",
            sequence_version="assembly1",
            chain_names=aliases,
            start_res=1,
            sequence=seq,
            release=pdb,
            retrieved="2026-12-01",
            source=url,
            sha256=hashlib.sha256(seq.encode()).hexdigest(),
        )
    out = ROOT / "data" / name
    out.mkdir(exist_ok=True)
    (out / "subunits.json").write_text(json.dumps(units, indent=2) + "\n")
    writer = PDBIO()
    writer.set_structure(structure)
    writer.save(str(out / "reference.pdb"), ProteinAtoms())
    meta = dict(
        source=url,
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        chain_map=records,
    )
    (out / "reference.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    for target in TARGETS:
        prepare(target, args.cache)
