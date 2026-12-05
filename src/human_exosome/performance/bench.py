"""Run pinned Phase 4 measurements independently of scientific output directories."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

from ..msa import ROOT

MANIFEST = ROOT / "configs/performance/workloads.json"
ROUTINE = [
    "ubiquitin",
    "MTR3",
    "CSL4_MTR3",
    "CSL4_MTR3_RRP40",
    "CSL4_MTR3_RRP40_RRP46",
    "PNP_PNP",
    "archaeal-direct",
    "RRP44_RRP6",
    "pnpase-direct",
    "exo9-direct",
    "yeast-direct",
]
sys.path.insert(0, str(ROOT / "scripts"))
from check_intel_gpu import PYTHON, environment  # noqa: E402


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def fixtures():
    rows = json.loads(MANIFEST.read_text())
    return rows


@lru_cache
def weight_hash(path, identity):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def make_job(name, row, policy, depth):
    msa = ROOT / row["msa"]
    sequence = row["sequence"]
    if hashlib.sha256(sequence.encode()).hexdigest() != row["sequence_sha256"]:
        raise ValueError(f"Sequence digest mismatch for {name}")
    if hashlib.sha256(msa.read_bytes()).hexdigest() != row["msa_sha256"]:
        raise ValueError(f"MSA digest mismatch for {name}")
    suffix = "ptm" if row["model"] == "alphafold2_ptm" else "multimer_v3"
    weight = ROOT / ".intel-data/params" / f"params_model_1_{suffix}.npz"
    stat = weight.stat()
    if (
        weight_hash(
            weight, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        )
        != row["weight_sha256"]
    ):
        raise ValueError(f"Weight digest mismatch for {name}")
    return dict(
        name=name,
        sequence=sequence,
        data=str(ROOT / ".intel-data"),
        model_type=row["model"],
        expected_weight_sha256=row["weight_sha256"],
        models=1,
        recycles=3,
        seed=42,
        num_seeds=1,
        precision=policy,
        msa=str(msa),
        msa_sha256=row["msa_sha256"],
        msa_mode=row.get("msa_mode", "mmseqs2_uniref_env"),
        max_seq=64,
        max_extra_seq=128,
        instrument=True,
        msa_depth_multiple=depth,
    )


def model_environment(gpu, job):
    env = environment(gpu)
    if job.get("model_type") == "alphafold2_ptm" and gpu != "cpu":
        # ColabFold's monomer feature pipeline explicitly dispatches some work to CPU.
        env["JAX_PLATFORMS"] = "oneapi,cpu"
    if job.get("disk_cache"):
        env.update(
            JAX_ENABLE_COMPILATION_CACHE="true",
            JAX_COMPILATION_CACHE_DIR=str(Path(job["disk_cache"]) / str(gpu)),
            JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
            JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="0",
            JAX_EXPLAIN_CACHE_MISSES="1",
            JAX_LOG_COMPILES="1",
        )
    return env


def attempt(job, output, gpu, runner=None):
    output.mkdir(parents=True, exist_ok=True)
    name = job["name"]
    if (output / name).exists() or (output / (name + ".measurement.json")).exists():
        raise ValueError(f"Benchmark output exists: {output / name}")
    log = output / (name + ".log")
    started = time.perf_counter()
    error = None
    try:
        if runner is None:
            env = model_environment(gpu, job)
            if gpu == "cpu":
                env.update(JAX_PLATFORMS="cpu", XLA_FLAGS="")
                env.pop("ONEAPI_DEVICE_SELECTOR", None)
            with log.open("w") as handle:
                p = subprocess.run(
                    [
                        PYTHON,
                        ROOT / "scripts/run_colabfold.py",
                        "_worker",
                        output,
                        str(gpu),
                    ],
                    env=env,
                    input=json.dumps(job),
                    text=True,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                )
            if p.returncode:
                error = f"worker exit {p.returncode}"
        else:
            runner.predict(job, output, log)
    except (OSError, RuntimeError, ValueError) as exc:
        error = str(exc)
    if not error and not (output / name / "run.json").is_file():
        error = "Worker exited without publishing a validated prediction"
    seconds = time.perf_counter() - started
    files = (
        list(output.glob(f".{name}-*/run.json"))
        if error
        else [output / name / "run.json"]
    )
    record = (
        json.loads(files[-1].read_text()) if files and files[-1].exists() else dict(job)
    )
    diagnostic = (
        (log.read_text(errors="replace") if log.exists() else "") + " " + str(error)
    )
    status = (
        "completed"
        if not error
        else (
            "out_of_memory"
            if any(
                s in diagnostic.lower()
                for s in ("out of memory", "resource_exhausted", "ran out of memory")
            )
            else "failed"
        )
    )
    record.update(
        name=name,
        status=status,
        dispatch_start=started,
        dispatch_end=started + seconds,
        dispatch_seconds=seconds,
        gpu=str(gpu),
        error=error,
        diagnostic_tail=diagnostic[-3000:] if error else None,
    )
    for directory in (output, *output.parents):
        hardware = directory / "hardware.json"
        if hardware.is_file():
            host = json.loads(hardware.read_text())
            record.update(
                revision=host["revision"],
                driver_packages=host["driver_packages"],
                hardware_record=str(hardware.relative_to(directory)),
                benchmark_root=str(directory),
            )
            break
    write(output / (name + ".measurement.json"), record)
    return status


def run_batch(dest, rows, names, jobs, devices, persistent):
    from ..backends.colabfold import ColabFold
    from ..config import Config
    from ..scheduler import Store, run_stage

    cfg = Config.load(ROOT / "configs/exo9.yaml")
    cfg.output.directory = dest
    cfg.prediction.num_models = 1
    cfg.prediction.devices = devices
    cfg.prediction.worker_mode = "persistent" if persistent else "fresh"
    cfg.retries = 0
    store = Store(cfg)
    backend = ColabFold(cfg.prediction)

    class BenchBackend:
        def predict(self, fasta, output, device, msa):
            job = jobs[fasta.stem]
            if msa.resolve() != Path(job["msa"]).resolve():
                raise ValueError("Scheduler resolved a different alignment")
            runner = None
            if persistent:
                runner = backend.session(device)
                if runner.process is None:
                    runner.env = model_environment(device, job)
            if attempt(job, output, device, runner) != "completed":
                raise RuntimeError(f"{fasta.stem} failed; see {output}")
            return output / fasta.stem

    from ..assembly.combfold import assemble, prepare
    from ..subunits import load_subunits
    from ..evaluation.metrics import report

    units = load_subunits(cfg.experiment.subunits)
    prepare(cfg, units, "pairs")
    (dest / "groups-fastas").mkdir(exist_ok=True)
    for n in names:
        if rows[n]["stage"] == "groups":
            (dest / "groups-fastas" / (n + ".fasta")).write_text(
                ">" + n + "\n" + rows[n]["sequence"] + "\n"
            )
    try:
        start = time.perf_counter()
        for stage in ("pairs", "groups"):
            files = [
                dest / (stage + "-fastas") / (n + ".fasta")
                for n in names
                if rows[n]["stage"] == stage
            ]
            run_stage(cfg, store, files, stage, backend=BenchBackend())
        seconds = time.perf_counter() - start
    finally:
        if persistent:
            backend.close()
    paths = store.outputs("pairs") + store.outputs("groups")
    start = time.perf_counter()
    result = assemble(cfg, paths)
    assembly_seconds = time.perf_counter() - start
    report(cfg, units, result, paths)
    write(
        dest / "batch.json",
        dict(batch_seconds=seconds, assembly_seconds=assembly_seconds, jobs=len(paths)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["baseline", "precision", "workers", "compilation", "report"]
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--devices", nargs="+", type=int, choices=[0, 1], default=[0, 1]
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Prepare pinned inputs only, outside timed runs",
    )
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--workloads", nargs="+")
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Run isolated operator or disk-cache qualification",
    )
    parser.add_argument("--policy", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--fp32-reference", type=Path)
    parser.add_argument(
        "--reference-batch",
        type=Path,
        help="Completed fresh FP32 batch for parity scoring",
    )
    parser.add_argument(
        "--cpu-control", action="store_true", help="Run CPU FP32 on the small monomer"
    )
    parser.add_argument(
        "--stability", action="store_true", help="Run the 20-job per-card recovery test"
    )
    parser.add_argument("--length-order", action="store_true")
    parser.add_argument("--msa-padding", action="store_true")
    parser.add_argument(
        "--disk-cache", type=Path, help="Per-device experimental JAX cache directory"
    )
    parser.add_argument("--residue-padding", action="store_true")
    args = parser.parse_args()
    if len(set(args.devices)) != len(args.devices):
        parser.error("Devices must be distinct")
    dest = args.output.resolve()
    from .experiments import cells, probe, qualified

    if args.command == "report":
        from .report import summarize

        if args.reference_batch:
            from .batch_parity import evaluate_batch

            evaluate_batch(dest, args.reference_batch.resolve())
        summarize(dest)
        return
    dest.mkdir(parents=True, exist_ok=False)
    sources = [
        Path(__file__),
        ROOT / "scripts/run_colabfold.py",
        ROOT / "scripts/intel_instrumentation.py",
        ROOT / "scripts/intel_padding.py",
        ROOT / "scripts/probe_intel_precision.py",
    ]
    adapters = {}
    for path in sorted(Path("/sys/bus/pci/devices").glob("*")):
        if (path / "device").read_text().strip() == "0xe223":
            adapters[path.name] = (path / "uevent").read_text().splitlines()
    driver = subprocess.run(
        ["dpkg-query", "-W", "libze-intel-gpu1", "intel-opencl-icd", "libze1"],
        text=True,
        capture_output=True,
    )
    write(
        dest / "hardware.json",
        dict(
            kernel=platform.release(),
            driver_packages=driver.stdout.splitlines(),
            pci=adapters,
            revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT
            ).strip(),
            source_sha256={
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sources
            },
        ),
    )
    if args.probe:
        if args.command not in ("compilation", "precision"):
            parser.error("--probe requires compilation or precision")
        probe(args.command, dest, args.devices)
        return
    if args.stability and args.command != "workers":
        parser.error("--stability requires workers")
    if args.residue_padding and args.command not in ("compilation", "precision"):
        parser.error("Residue padding is a compilation experiment")
    if args.command == "precision" and not args.probe and args.policy != "bf16":
        parser.error("precision requires --probe or --policy bf16")
    if args.policy == "bf16":
        if not args.qualification or not args.fp32_reference:
            parser.error("BF16 requires --qualification and --fp32-reference")
        qualified(args.qualification, [0, 1])
    rows = fixtures()
    names = (
        [k for k, r in rows.items() if r["stage"] in ("pairs", "groups")]
        if args.batch
        else args.workloads or ROUTINE
    )
    if args.cpu_control:
        names = ["ubiquitin"]
    if args.stability:
        names = ["CSL4_MTR3", "CSL4_RRP4"]
    if args.prepare:
        from .prepare import prepare

        prepare(rows, names)
        for k in names:
            make_job(k, rows[k], "fp32", 0)
        return
    if args.command == "compilation" or args.length_order:
        names.sort(key=lambda k: len(rows[k]["sequence"].replace(":", "")))
    jobs = {
        k: make_job(
            k,
            rows[k],
            args.policy,
            32
            if (args.command == "compilation" or args.msa_padding)
            and len(rows[k]["sequence"]) < 1100
            else 0,
        )
        for k in names
    }
    if args.disk_cache:
        for job in jobs.values():
            job["disk_cache"] = str(args.disk_cache.resolve())
    if args.residue_padding:
        from .shapes import target_lengths

        bounds = target_lengths(rows)
        for k, j in jobs.items():
            if k in bounds:
                j["padded_length"] = bounds[k]
    write(
        dest / "metadata.json",
        dict(
            command=args.command,
            length_order=args.length_order or args.command == "compilation",
            msa_padding=args.msa_padding or args.command == "compilation",
            residue_padding=args.residue_padding,
            disk_cache=str(args.disk_cache.resolve()) if args.disk_cache else None,
            policy=args.policy,
            fp32_reference=str(args.fp32_reference.resolve())
            if args.fp32_reference
            else None,
            devices=args.devices,
            workloads=names,
            revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT
            ).strip(),
        ),
    )
    if args.cpu_control:
        if attempt(jobs["ubiquitin"], dest / "cpu", "cpu") != "completed":
            raise RuntimeError("CPU control failed")
        return
    if args.stability:
        from .experiments import stability

        stability(dest, jobs, args.devices)
        return
    if args.batch:
        run_batch(dest, rows, names, jobs, args.devices, args.command != "baseline")
        if args.reference_batch:
            from .batch_parity import evaluate_batch

            evaluate_batch(dest, args.reference_batch.resolve())
    else:
        cells(dest, jobs, args.devices, args.fp32_reference)


if __name__ == "__main__":
    main()
