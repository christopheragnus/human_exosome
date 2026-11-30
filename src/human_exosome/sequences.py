"""Refresh versioned, reviewed human UniProt reference sets."""

import hashlib
import json
from datetime import date
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

# Short names and author chain IDs from 2NN6. J/K designate the EXO11 additions.
IDENTITIES = [
    ("RRP45", "EXOSC9", "Q06265", "A"),
    ("RRP41", "EXOSC4", "Q9NPD3", "B"),
    ("RRP43", "EXOSC8", "Q96B26", "C"),
    ("RRP46", "EXOSC5", "Q9NQT4", "D"),
    ("RRP42", "EXOSC7", "Q15024", "E"),
    ("MTR3", "EXOSC6", "Q5RKV6", "F"),
    ("RRP40", "EXOSC3", "Q9NQT5", "G"),
    ("RRP4", "EXOSC2", "Q13868", "H"),
    ("CSL4", "EXOSC1", "Q9Y3B2", "I"),
    ("RRP44", "DIS3", "Q9Y2L1", "J"),
    ("RRP6", "EXOSC10", "Q01780", "K"),
]


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def canonical(entries, release, retrieved):
    by_id = {entry["primaryAccession"]: entry for entry in entries}
    records = {}
    for name, gene, accession, chain in IDENTITIES:
        entry = by_id[accession]
        if (
            entry["organism"]["taxonId"] != 9606
            or entry["genes"][0]["geneName"]["value"] != gene
            or entry["entryType"] != "UniProtKB reviewed (Swiss-Prot)"
        ):
            raise ValueError(f"Unexpected UniProt identity for {name}")
        isoforms = [
            i["isoformIds"][0]
            for c in entry.get("comments", [])
            if c["commentType"] == "ALTERNATIVE PRODUCTS"
            for i in c["isoforms"]
            if i["isoformSequenceStatus"] == "Displayed"
        ]
        sequence = entry["sequence"]["value"]
        records[name] = dict(
            name=name,
            gene=gene,
            accession=accession,
            chain_names=[chain],
            start_res=1,
            sequence=sequence,
            isoform=next(iter(isoforms), accession),
            sequence_version=str(entry["entryAudit"]["sequenceVersion"]),
            source=f"https://rest.uniprot.org/uniprotkb/{accession}.json",
            release=release,
            retrieved=retrieved,
            sha256=digest(sequence),
        )
    return records


def refresh(output: Path):
    query = " OR ".join("accession:" + row[2] for row in IDENTITIES)
    params = urlencode(dict(query=query, size=50, format="json"))
    with urlopen(
        "https://rest.uniprot.org/uniprotkb/search?" + params, timeout=60
    ) as response:
        records = canonical(
            json.load(response)["results"],
            response.headers["X-UniProt-Release"],
            date.today().isoformat(),
        )
    for name, size in [("exo9", 9), ("exo11", 11)]:
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "subunits.json").write_text(
            json.dumps(dict(list(records.items())[:size]), indent=2) + "\n"
        )
