import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ..msa import ROOT
from ..subunits import combfold_schema

REVISION = "f16de0376075df310f20fe75ef4fb64b4422e55b"


def upstream(config, script, *args):
    repo = config.assembly.checkout
    if (
        subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "HEAD"], text=True
        ).strip()
        != REVISION
    ):
        raise ValueError("CombFold checkout differs from pinned revision")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, [str(ROOT / ".tools/lib"), env.get("LD_LIBRARY_PATH")])
    )
    subprocess.run(
        [sys.executable, repo / "scripts" / script, *map(str, args)],
        check=True,
        env=env,
    )


def prepare(config, units, stage, pairs=None):
    root = config.output.directory
    root.mkdir(parents=True, exist_ok=True)
    subunits = root / "subunits.json"
    schema = combfold_schema(units)
    if subunits.exists() and json.loads(subunits.read_text()) != schema:
        raise ValueError("Run directory contains a different subunit dataset")
    subunits.write_text(json.dumps(schema, indent=2))
    target = root / (stage + "-fastas")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp) / "fastas"
            extra = ["--input-pairs-results", pairs] if pairs else []
            upstream(
                config,
                "prepare_fastas.py",
                subunits,
                "--stage",
                stage,
                "--max-af-size",
                config.assembly.max_af_size,
                "--output-fasta-folder",
                out,
                *extra,
            )
            if stage == "pairs":
                count = len(units) * (len(units) - 1) // 2 + sum(
                    len(s.chain_names) > 1 for s in units.values()
                )
                if len(list(out.glob("*.fasta"))) != count:
                    raise RuntimeError("Incomplete pair FASTAs")
            out.rename(target)
    return sorted(target.glob("*.fasta"))


def collect(root, jobs, name):
    target = root / name
    # Job manifests are immutable after publication.
    target.mkdir(exist_ok=True)
    for job in jobs:
        files = sorted(job.glob("*_unrelaxed_rank_*.pdb"))
        if not files:
            raise ValueError(f"No structures in {job}")
        for pdb in files:
            scores = pdb.with_name(
                pdb.name.replace("_unrelaxed_rank_", "_scores_rank_")
            ).with_suffix(".json")
            for path in (pdb, scores):
                if not path.is_file():
                    raise ValueError(f"Missing {path}")
                link = target / path.name
                if link.is_symlink() and link.resolve() == path.resolve():
                    continue
                link.symlink_to(path.resolve())
    return target


def assemble(config, jobs):
    root = config.output.directory
    inputs = collect(root, jobs, "assembly-inputs")
    dest = root / "assembly"
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp) / "assembly"
            upstream(config, "run_on_pdbs.py", root / "subunits.json", inputs, out)
            if not list(out.glob("assembled_results/output_clustered_*.pdb")):
                failed = root / f"unranked-assembly-{time.time_ns()}"
                out.rename(failed)
                raise RuntimeError(
                    f"CombFold returned no ranked assemblies. Candidate transformations and logs: {failed}"
                )
            scores = out / "assembled_results/confidence.txt"
            ranking = []
            for rank, line in enumerate(scores.read_text().splitlines(), 1):
                filename, confidence = line.rsplit(maxsplit=1)
                model = Path(filename).name
                if not (scores.parent / model).is_file():
                    raise ValueError(f"Missing ranked assembly {model}")
                ranking.append(dict(rank=rank, file=model, score=float(confidence)))
            scores.write_text("".join(f"{r['file']} {r['score']}\n" for r in ranking))
            (scores.parent / "ranking.json").write_text(json.dumps(ranking, indent=2))
            out.rename(dest)
    return dest / "assembled_results"
