"""Materialize and verify pinned inputs before starting a timed benchmark."""

import hashlib
import subprocess

from ..config import Config
from ..msa import ROOT, alignment


def prepare(rows, names):
    config = Config.load(ROOT / "configs/exo9.yaml")
    models = {rows[n]["model"] for n in names}
    for model in sorted(models):
        subprocess.run(
            [
                config.prediction.python,
                "-c",
                "from colabfold.download import download_alphafold_params; "
                "from pathlib import Path; import sys; "
                "download_alphafold_params(sys.argv[1],Path(sys.argv[2]))",
                model,
                ROOT / ".intel-data",
            ],
            check=True,
        )
    for n in names:
        row = rows[n]
        path = ROOT / row["msa"]
        if not path.exists():
            restored = alignment(
                row["sequence"].split(":"),
                config.msa.search_settings(),
                config.msa.cache_dir,
                config.prediction.python,
            )
            if restored != path:
                raise ValueError(f"Could not recreate pinned MSA fixture for {n}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["msa_sha256"]:
            raise ValueError(
                f"Pinned MSA no longer matches the upstream database for {n}"
            )
