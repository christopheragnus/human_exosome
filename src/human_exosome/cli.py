from contextlib import ExitStack
import argparse
import json
import shutil
import subprocess

from .assembly.combfold import assemble, collect, prepare
from .config import Config
from .msa import ROOT, lock
from .scheduler import Store, run_stage
from .sequences import refresh
from .subunits import load_subunits


def execute(command, config):
    c = config
    units = load_subunits(c.experiment.subunits)
    # Lock spans stage construction and transitions. A process exit releases it.
    with lock(c.output.directory / ".orchestration.lock"), ExitStack() as resources:
        if command == "predict-groups" and not c.assembly.predict_groups:
            return {"groups": 0}
        backend = None
        if c.prediction.worker_mode == "persistent" and command in (
            "predict",
            "predict-groups",
            "pipeline",
        ):
            from .backends.colabfold import ColabFold

            backend = ColabFold(c.prediction)
            resources.callback(backend.close)
        store = Store(c)
        pairs = prepare(c, units, "pairs")
        for fasta in pairs:
            store.add(fasta, "pairs", c.prediction)
        if command == "prepare":
            return {"pairs": len(pairs), "subunits": len(units)}
        if command in ("msa", "predict", "pipeline"):
            run_stage(
                c, store, pairs, "pairs", msa_only=command == "msa", backend=backend
            )
            if command != "pipeline":
                return {"stage": command, "pairs": len(pairs)}
        pair_outputs = store.outputs("pairs")
        if (
            command in ("predict-groups", "assemble", "evaluate", "pipeline")
            and c.assembly.predict_groups
        ):
            folder = collect(store.root, pair_outputs, "pair-inputs")
            groups = prepare(c, units, "groups", folder)
            if command in ("predict-groups", "pipeline"):
                run_stage(c, store, groups, "groups", backend=backend)
            group_outputs = store.outputs("groups")
            if len(groups) != len(group_outputs):
                raise ValueError(
                    "Higher-order predictions are incomplete. Run predict-groups."
                )
            if command == "predict-groups":
                return {"groups": len(groups)}
        else:
            group_outputs = []
        results = assemble(c, pair_outputs + group_outputs)
        if command == "assemble":
            return {"ranked": str(results)}
        from .evaluation.metrics import report

        return report(c, units, results, pair_outputs + group_outputs)


def main():
    parser = argparse.ArgumentParser(prog="exosome")
    parser.add_argument(
        "command",
        choices=[
            "doctor",
            "prepare",
            "msa",
            "predict",
            "predict-groups",
            "assemble",
            "evaluate",
            "pipeline",
            "status",
            "refresh-sequences",
        ],
    )
    parser.add_argument("--config", default=ROOT / "configs/exo9.yaml")
    parser.add_argument("--output", help="Directory for a fresh UniProt snapshot")
    args = parser.parse_args()
    c = Config.load(args.config)
    if args.command == "status":
        from contextlib import closing
        import sqlite3

        with closing(
            sqlite3.connect(f"file:{c.output.directory}/jobs.sqlite3?mode=ro", uri=True)
        ) as db:
            print(
                json.dumps(
                    dict(
                        db.execute("SELECT status,count(*) FROM jobs GROUP BY status")
                    ),
                    indent=2,
                )
            )
        return
    if args.command == "refresh-sequences":
        from pathlib import Path

        if not args.output or Path(args.output).exists():
            parser.error("Supply a new directory with --output")
        refresh(Path(args.output))
        return
    if args.command == "doctor":
        from .assembly.combfold import REVISION

        p = c.prediction
        if p.backend == "alphafold2":
            if not shutil.which(p.reference_command[0]):
                raise RuntimeError(
                    f"Missing native AlphaFold launcher {p.reference_command[0]}"
                )
        elif p.accelerator == "oneapi":
            subprocess.run(
                [p.python, "-c", "import jax,colabfold; print('JAX',jax.__version__)"],
                check=True,
            )
            subprocess.run([p.python, ROOT / "scripts/check_intel_gpu.py"], check=True)
        else:
            import os

            for device in p.devices:
                subprocess.run(
                    [
                        p.python,
                        "-c",
                        "import colabfold,jax,sys; print(jax.devices(sys.argv[1]))",
                        p.accelerator,
                    ],
                    env=dict(
                        os.environ,
                        JAX_PLATFORMS=p.accelerator,
                        CUDA_VISIBLE_DEVICES=str(device),
                    ),
                    check=True,
                )
        repo = c.assembly.checkout
        if (
            subprocess.check_output(
                ["git", "-C", repo, "rev-parse", "HEAD"], text=True
            ).strip()
            != REVISION
        ):
            raise RuntimeError("Incorrect CombFold revision")
        for name in ("CombinatorialAssembler.out", "AF2trans.out"):
            if not shutil.which(str(repo / "CombinatorialAssembler" / name)):
                raise RuntimeError(f"Missing CombFold executable {name}")
        print("Orchestration, inference and CombFold environments ready")
        return
    print(json.dumps(execute(args.command, c), indent=2))


if __name__ == "__main__":
    main()
