"""Export the compact scientific report and top-ranked coordinates for an extension."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    r = json.loads((a.run / "evaluation.json").read_text())
    top = r["ranked"][0]
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in r["ranked"]:
        rows.append({k: v for k, v in model.items() if k != "mapping"})
    coords = (a.run / "assembly/assembled_results" / top["file"]).read_bytes()
    if hashlib.sha256(coords).hexdigest() != top["sha256"]:
        raise ValueError("Coordinate checksum changed")
    name = a.run.name
    with (
        (out / (name + "-top.pdb.gz")).open("wb") as sink,
        gzip.GzipFile(fileobj=sink, filename="", mtime=0, mode="wb") as g,
    ):
        g.write(coords)
    (out / (name + ".json")).write_text(
        json.dumps(
            dict(
                ranked=rows,
                reference_sha256=r["reference_sha256"],
                source_model_count=r["config"]["prediction"]["num_models"],
                seed=r["config"]["prediction"]["seed"],
                source_jobs=len(r["subcomplex_confidence"]),
                combfold_revision=r["provenance"]["combfold_revision"],
            ),
            indent=2,
        )
        + "\n"
    )
