"""Extract unambiguous interprotein URPs from Bartolec et al. Dataset S1."""

import argparse
import csv
from hashlib import sha256
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile
from human_exosome.msa import ROOT
from human_exosome.subunits import load_subunits

DOI = "10.1073/pnas.2219418120"


def extract(workbook, dest):
    units = {
        u.accession: u for u in load_subunits(ROOT / "data/exo9/subunits.json").values()
    }
    links = {}
    with ZipFile(workbook) as z:
        strings = [
            "".join(item.itertext())
            for item in ET.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        for _, row in ET.iterparse(z.open("xl/worksheets/sheet2.xml"), events=["end"]):
            if not row.tag.endswith("}row"):
                continue
            values = {}
            for cell in row:
                value = cell.findtext("{*}v")
                if value is not None:
                    values[re.sub(r"\d", "", cell.get("r"))] = (
                        strings[int(value)] if cell.get("t") == "s" else value
                    )
            row.clear()
            if (
                values.get("E") not in units
                or values.get("J") not in units
                or values["E"] == values["J"]
                or values.get("Q") != "1"
            ):
                continue
            ua, ub = units[values["E"]], units[values["J"]]
            i, j = int(values["I"]), int(values["N"])
            if ua.sequence[i - 1] != values["H"] or ub.sequence[j - 1] != values["M"]:
                raise ValueError(f"Residue identity differs for {values['A']}")
            ends = tuple(sorted(((ua.chain_names[0], i), (ub.chain_names[0], j))))
            upper = {"DMTMM": 25, "DHSO": 30, "DSSO": 30}[values["C"]]
            previous = links.get(ends)
            if previous is None or upper < previous[0]:
                links[ends] = (upper, f"{DOI} Dataset S1; {values['A']}; {values['C']}")
    keys = sorted(links, key=lambda k: sha256(str(k).encode()).digest())
    # Nearby links on the same interface must stay in the same partition.
    pairs = sorted(
        {(a[0], b[0]) for a, b in keys}, key=lambda k: sha256(str(k).encode()).digest()
    )
    if len(pairs) < 2:
        raise ValueError(
            "Need at least two experimentally linked interfaces for holdout"
        )
    holdout = set(pairs[: max(1, len(pairs) // 3)])
    with dest.open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(
            "chain_a pos_a chain_b pos_b lower upper weight source split".split()
        )
        for key in keys:
            hi, source = links[key]
            writer.writerow(
                [
                    *key[0],
                    *key[1],
                    0,
                    hi,
                    1,
                    source,
                    "holdout" if (key[0][0], key[1][0]) in holdout else "assembly",
                ]
            )
    print(f"{len(keys)} unique interprotein residue pairs")


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    extract(a.workbook, a.output)
