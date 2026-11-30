"""Compare full-length and same-chain segmented catalytic subunits on fixed predictions."""

import argparse
import json
from human_exosome.config import Config
from human_exosome.evaluation.study import domain
from human_exosome.msa import ROOT, lock

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=["exo10", "exo11"])
    a = p.parse_args()
    c = Config.load(ROOT / f"configs/{a.target}.yaml")
    c.output.directory = ROOT / f"runs/phase3/{a.target}-model1"
    names = ["RRP44"] if a.target == "exo10" else ["RRP44", "RRP6"]
    for method in ["annotation", "pae", "disorder"]:
        dest = c.output.directory.parent / f"{a.target}-domain-{method}"
        with lock(dest / ".study.lock"):
            out = dest / "result.json"
            if out.exists():
                continue
            result = domain(c, dest, method, names)
            out.write_text(json.dumps(result, indent=2, allow_nan=False))
            print(out, flush=True)
