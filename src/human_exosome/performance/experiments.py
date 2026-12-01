"""Qualification and measured cells for the Intel benchmark CLI."""

import json
import os
import re
from pathlib import Path
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from ..msa import ROOT, lock
from ..backends.intel_session import IntelSession
from .bench import PYTHON, attempt, environment, model_environment, write
from .parity import compare, accuracy


def probe(command, dest, devices):
    def one(gpu):
        env = environment(gpu)
        folder = dest / f"gpu{gpu}"
        folder.mkdir()

        def execute(script, result):
            with result.with_suffix(".log").open("w") as log:
                return subprocess.run(
                    [PYTHON, ROOT / "scripts" / script, result],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ).returncode

        with lock(Path("/tmp") / f"colabfold-{os.getuid()}" / str(gpu)):
            if command == "precision":
                env["JAX_PLATFORMS"] = "oneapi,cpu"
                result = folder / "operators.json"
                rc = execute("probe_intel_precision.py", result)
                if rc:
                    write(
                        folder / "probe_failure.json", dict(exit_code=rc, passed=False)
                    )
            else:
                env.update(
                    JAX_ENABLE_COMPILATION_CACHE="true",
                    JAX_COMPILATION_CACHE_DIR=str(folder / "cache"),
                    JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
                    JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="0",
                    JAX_LOG_COMPILES="1",
                    JAX_EXPLAIN_CACHE_MISSES="1",
                )
                results = []
                for i in range(2):
                    path = folder / f"process-{i}.json"
                    rc = execute("probe_intel_cache.py", path)
                    results.append(
                        json.loads(path.read_text()) if rc == 0 else dict(exit_code=rc)
                    )
                hits = (
                    results[1]
                    .get("events", [])
                    .count("/jax/compilation_cache/cache_hits")
                )
                write(
                    folder / "disk.json",
                    dict(
                        verified=bool(
                            hits
                            and results[0].get("checksum") == results[1].get("checksum")
                        ),
                        second_process_hits=hits,
                        processes=results,
                    ),
                )

        if (
            command == "compilation"
            and json.loads((folder / "disk.json").read_text())["verified"]
        ):
            from .bench import fixtures, make_job

            name = "CSL4_MTR3"
            job = make_job(name, fixtures()[name], "fp32", 0)
            job["disk_cache"] = str(folder / "model-cache")
            statuses = []
            for number in range(2):
                out = folder / f"model-{number}"
                statuses.append(attempt(job, out, gpu))
                if statuses[-1] != "completed":
                    break
            model_hits = []
            parity = None
            if statuses == ["completed", "completed"]:
                logs = (folder / "model-1" / (name + ".log")).read_text()
                hits = re.findall(
                    r"Persistent compilation cache hit for '([^']+)'", logs
                )
                model_hits = sorted(
                    {key for key in hits if "apply" in key or "forward" in key}
                )
                parity = compare(
                    name,
                    folder / "model-1" / name,
                    folder / "model-0" / name,
                    job["sequence"],
                )
            write(
                folder / "model-disk.json",
                dict(
                    statuses=statuses,
                    model_cache_hits=model_hits,
                    parity=parity,
                    verified=bool(model_hits and parity and parity["passed"]),
                ),
            )

    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(one, devices))


def qualified(root, devices):
    for gpu in devices:
        r = json.loads((root / f"gpu{gpu}/operators.json").read_text())
        if not r.get("complete") or not r.get("passed"):
            raise ValueError(f"BF16 operator qualification failed on GPU {gpu}")


def validate_repeatability(folder, name):
    cold = json.loads((folder / "cold" / (name + ".measurement.json")).read_text())
    if cold["status"] == "out_of_memory" and name in ("exo9-direct", "yeast-direct"):
        return
    for phase in ("warm1", "warm2", "warm3"):
        result = json.loads((folder / phase / "parity.json").read_text())
        if result["passed"] is not True:
            raise ValueError(
                f"FP32 repeatability exceeded scientific bounds: {folder} {phase}"
            )


def cells(dest, jobs, devices, reference=None):
    def one(gpu):
        failures = set()
        for name, job in jobs.items():
            if failures and name not in ("ubiquitin", "MTR3"):
                break
            if reference and job["precision"] == "bf16":
                validate_repeatability(reference / f"gpu{gpu}" / name, name)
            folder = dest / f"gpu{gpu}" / name
            session = IntelSession(PYTHON, gpu, model_environment(gpu, job))
            try:
                for phase in ["cold", "warmup", "warm1", "warm2", "warm3"]:
                    out = folder / phase
                    status = attempt(
                        job, out, gpu, None if phase == "cold" else session
                    )
                    if status != "completed":
                        if status != "out_of_memory" and reference:
                            raise RuntimeError(
                                f"{name} GPU {gpu} {phase}: {status}, see {out}"
                            )
                        break
                    if reference:
                        fp32 = reference / f"gpu{gpu}" / name / "cold" / name
                    else:
                        fp32 = folder / "cold" / name
                    if fp32.is_dir():
                        result = compare(name, out / name, fp32, job["sequence"])
                    else:
                        measurement = fp32.with_suffix(".measurement.json")
                        if (
                            not measurement.exists()
                            or json.loads(measurement.read_text())["status"]
                            != "out_of_memory"
                        ):
                            raise ValueError(
                                f"Missing FP32 reference for {name} on GPU {gpu}"
                            )
                        pdb = next((out / name).glob("*_unrelaxed_rank_001*.pdb"))
                        result = dict(
                            passed=None,
                            reason="FP32 direct capacity limit",
                            accuracy=accuracy(name, pdb, job["sequence"].split(":")),
                        )
                    write(out / "parity.json", result)
                    if reference and result["passed"] is False:
                        failures.add(name)
            finally:
                session.close()
        return sorted(failures)

    with ThreadPoolExecutor(len(devices)) as pool:
        failures = dict(zip(devices, pool.map(one, devices), strict=True))
    if any(failures.values()):
        raise RuntimeError(
            f"Scientific parity failed for these measured cells: {failures}"
        )


def stability(dest, jobs, devices):
    """Repeat identical shape cycles, then terminate the idle worker and recover."""

    def one(gpu):
        folder = dest / f"gpu{gpu}"
        session = IntelSession(PYTHON, gpu, environment(gpu))
        measurements = []
        try:
            names = list(jobs)
            for i in range(20):
                name = names[i % len(names)]
                out = folder / str(i)
                if attempt(jobs[name], out, gpu, session) != "completed":
                    raise RuntimeError(f"Failed stability job {i} on GPU {gpu}")
                measurements.append(
                    json.loads((out / (name + ".measurement.json")).read_text())
                )
            pid = session.process.pid
            name = names[0]
            interrupted = folder / "interrupted"
            with ThreadPoolExecutor(1) as injector:
                inflight = injector.submit(
                    attempt, jobs[name], interrupted, gpu, session
                )
                deadline = time.monotonic() + 60
                while not any(interrupted.glob(f".{name}-*")):
                    if inflight.done() or time.monotonic() >= deadline:
                        raise RuntimeError("Worker did not start the injection attempt")
                    time.sleep(0.05)
                session.process.kill()
                if inflight.result() == "completed" or (interrupted / name).exists():
                    raise RuntimeError("Interrupted prediction was published")
            restored = (
                attempt(jobs[name], folder / "retry", gpu, session) == "completed"
                and session.process.pid != pid
            )
            from ..evaluation.prediction import read_prediction

            for i in range(20):
                prior = names[i % len(names)]
                model = next(
                    (folder / str(i) / prior).glob("*_unrelaxed_rank_001*.pdb")
                )
                read_prediction(model, jobs[prior]["sequence"].split(":"))
            group = measurements[4:]

            def growth(values):
                return max(values[-4:]) - max(values[:4])

            rss = [r["performance"]["peak_rss_bytes"] for r in group]
            vram = [r["sampled_peak_vram_bytes"] for r in group]

            def limit(x):
                return max(256 * 1024**2, 0.05 * max(x[:4]))

            stable = growth(rss) <= limit(rss) and growth(vram) <= limit(vram)
            write(
                folder / "stability.json",
                dict(
                    consecutive=len(measurements),
                    rss_growth=growth(rss),
                    vram_growth=growth(vram),
                    recovered=restored,
                    passed=bool(
                        stable
                        and restored
                        and all(
                            r["performance"]["worker_pid"] == pid for r in measurements
                        )
                        and all(r["performance"]["runner_cache_hit"] for r in group)
                    ),
                ),
            )
        finally:
            session.close()

    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(one, devices))
