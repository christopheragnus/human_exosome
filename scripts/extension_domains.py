"""Compare full-length and same-chain segmented catalytic subunits on fixed predictions."""

import argparse
import json
from pathlib import Path
from human_exosome.config import Config
from human_exosome.evaluation.study import domain
from human_exosome.msa import ROOT, lock

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=["exo10", "exo11"])
    p.add_argument("--input-run", type=Path)
    a = p.parse_args()
    c = Config.load(ROOT / f"configs/{a.target}.yaml")
    c.output.directory = ROOT / f"runs/phase3/{a.target}-model1"
    if a.input_run:
        c.output.directory = a.input_run.resolve()
    names = ["RRP44"] if a.target == "exo10" else ["RRP44", "RRP6"]
    for method in ["annotation", "pae", "disorder"]:
        dest = c.output.directory.parent / f"{c.output.directory.name}-domain-{method}"
        with lock(dest / ".study.lock"):
            out = dest / "result.json"
            if out.exists():
                continue
            try:
                result = domain(c, dest, method, names)
            except RuntimeError as exc:
                if "no domain assembly" not in str(exc).lower():
                    raise
                result = {
                    "status": "no_complete_assembly",
                    "method": method,
                    "detail": str(exc),
                }
            out.write_text(json.dumps(result, indent=2, allow_nan=False))
            print(out, flush=True)
