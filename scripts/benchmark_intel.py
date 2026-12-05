"""Run the compatibility workloads in order and report measured resources."""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from check_intel_gpu import ROOT

UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"


def workloads():
    subunits = json.loads((ROOT / "notebooks/reference-subunits.json").read_text())
    yield "ubiquitin", UBIQUITIN
    for names in [("MTR3",), ("RRP41", "RRP45"), ("CSL4", "MTR3"),
                  ("RRP6",), ("RRP44", "RRP45", "CSL4"),
                  ("RRP45", "RRP41", "RRP43", "MTR3", "RRP40", "RRP4")]:
        yield "_".join(names), ":".join(subunits[name]["sequence"] for name in names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", choices=["0", "1", "cpu"], default="0")
    parser.add_argument("--through", type=int, choices=range(1, 8), default=6,
                        help="Run through this stage. Stage 7 tests the 1,800-residue endpoint.")
    args = parser.parse_args()
    inputs = args.output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    with (args.output / "benchmark.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["job", "residues", "device", "status", "seconds",
                         "peak_jax_bytes", "sampled_peak_vram_bytes"])
        for name, sequence in list(workloads())[:args.through]:
            fasta = inputs / (name + ".fasta")
            fasta.write_text(f">{name}\n{sequence}\n")
            output = args.output / "predictions"
            start = time.monotonic()
            proc = subprocess.run([sys.executable, ROOT / "scripts/run_colabfold.py",
                                   fasta, output, "--gpus", args.gpu])
            record = {} if proc.returncode else json.loads((output / name / "run.json").read_text())
            if record and record["gpu"] != args.gpu:
                sys.exit(f"{name} was measured on {record['gpu']}. Choose a fresh output directory for {args.gpu}.")
            writer.writerow([name, len(sequence.replace(":", "")), args.gpu,
                             "failed" if proc.returncode else "completed", record.get("seconds", time.monotonic() - start),
                             record.get("peak_jax_bytes"), record.get("sampled_peak_vram_bytes")])
            handle.flush()
            if proc.returncode:
                sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
