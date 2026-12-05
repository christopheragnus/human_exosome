import argparse
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta_paths", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    runner = Path(__file__).resolve().parents[2] / "scripts/run_colabfold.py"
    sys.exit(subprocess.call([sys.executable, runner, args.fasta_paths, args.output_dir]))
