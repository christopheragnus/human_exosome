import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from ..msa import ROOT


class ColabFold:
    def __init__(self, settings):
        self.settings = settings

    def predict(self, fasta: Path, output_dir: Path, device: int, msa: Path) -> Path:
        if str(ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts"))
        from check_intel_gpu import environment
        from run_colabfold import queries

        p = self.settings
        name, sequence = next(iter(queries(fasta).items()))
        job = dict(
            name=name,
            sequence=sequence,
            data=str(ROOT / ".intel-data"),
            model_type=p.model,
            models=p.num_models,
            recycles=p.num_recycles,
            seed=p.seed,
            num_seeds=p.num_seeds,
            precision="fp32",
            msa_mode=json.loads((msa.parent / "manifest.json").read_text())["mode"],
            msa=str(msa),
            msa_sha256=hashlib.sha256(msa.read_bytes()).hexdigest(),
            max_seq=p.max_seq,
            max_extra_seq=p.max_extra_seq,
        )
        gpu = str(device)
        if p.accelerator == "oneapi":
            env = environment(device)
        else:
            env = dict(
                os.environ,
                JAX_PLATFORMS=p.accelerator,
                JAX_ENABLE_COMPILATION_CACHE="false",
                CUDA_VISIBLE_DEVICES=gpu,
                XLA_PYTHON_CLIENT_PREALLOCATE="false",
                TF_FORCE_UNIFIED_MEMORY="0",
                XLA_PYTHON_CLIENT_MEM_FRACTION="0.8",
            )
            if p.accelerator == "cpu":
                gpu = "cpu"
        logs = output_dir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with (logs / (name + ".log")).open("a") as log:
            proc = subprocess.run(
                [
                    p.python,
                    ROOT / "scripts/run_colabfold.py",
                    "_worker",
                    output_dir,
                    gpu,
                ],
                input=json.dumps(job),
                text=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )
        if proc.returncode:
            tail = (logs / (name + ".log")).read_text()[-2000:]
            raise RuntimeError(f"ColabFold exit {proc.returncode} for {name}: {tail}")
        return output_dir / name
