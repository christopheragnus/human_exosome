"""Run independent ColabFold jobs on selected Intel GPUs."""
import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from queue import Empty, Queue

from check_intel_gpu import PYTHON, ROOT, devices, environment, xe_clients

MODEL = "alphafold2_multimer_v3"


def queries(path):
    """CombFold writes either one chain per record or colon-separated complexes."""
    paths = sorted(path.glob("*.fasta")) if path.is_dir() else [path]
    jobs = {}
    for file in paths:
        records = []
        for line in file.read_text().splitlines():
            line = line.strip()
            if line.startswith(">"):
                records.append([line[1:], ""])
            elif line:
                if not records:
                    raise ValueError(f"Missing FASTA header in {file}")
                records[-1][1] += line.upper()
        if not records or any(not re.fullmatch("[A-Z]+(:[A-Z]+)*", seq) for _, seq in records):
            raise ValueError(f"Invalid or empty FASTA in {file}")
        if len(records) == 1 or all(":" not in seq for _, seq in records):
            records = [(file.stem, ":".join(seq for _, seq in records))]
        for name, seq in records:
            if not re.fullmatch(r"[\w.-]+", name) or name in (".", "..") or name in jobs:
                raise ValueError(f"Unsafe or duplicate job name {name!r} in {file}")
            jobs[name] = seq
    if not jobs:
        raise ValueError(f"No input FASTAs in {path}")
    return jobs


@contextmanager
def lock(path, *, blocking=True):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise RuntimeError(f"Device lock is busy: {path}") from exc
        yield


def sample_vram(stop, record):
    """Linux xe reports resident local memory per DRM client in fdinfo."""
    scales = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}
    while True:
        if "performance" in record:
            from intel_instrumentation import sample
            sample(record["performance"])
        clients = {}
        for fields in xe_clients():
            key = (fields["drm-pdev"], fields["drm-client-id"])
            total = 0
            for field, value in fields.items():
                if field.startswith("drm-resident-vram"):
                    number, *unit = value.split()
                    total += int(number) * scales[unit[0] if unit else "B"]
            clients[key] = total
        if clients:
            # Include driver allocations on every adapter opened by this worker.
            record["sampled_peak_vram_bytes"] = max(sum(clients.values()),
                                                     record.get("sampled_peak_vram_bytes", 0))
        if stop.wait(0.5):
            break


@lru_cache(maxsize=2)
def intel_device(gpu):
    return devices(1)[0]


def predict(job, target, gpu, performance=None, runners=None):
    from colabfold import batch
    import jax

    if os.environ["JAX_PLATFORMS"] == "cuda":
        found = jax.devices("cuda")
        if len(found) != 1:
            raise RuntimeError("CUDA worker must see one physical device")
        device = found[0]
    else:
        device = jax.devices("cpu")[0] if gpu == "cpu" else intel_device(gpu)
    data = Path(job["data"])
    from colabfold.download import download_alphafold_params
    data.mkdir(parents=True, exist_ok=True)
    with lock(data / ".weights.lock"):
        download_alphafold_params(job.get("model_type", MODEL), data)
    seq = job["sequence"].split(":")
    query = seq if len(seq) > 1 else seq[0]
    batch.setup_logging(target / "colabfold.log")
    a3m = None
    msa_start = time.perf_counter()
    if "msa" in job:
        content = Path(job["msa"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != job["msa_sha256"]:
            raise ValueError("Cached MSA checksum changed")
        a3m = [content.decode()]
        _, _, unique, copies, _ = batch.unserialize_msa(a3m, query)
        if [s for s, n in zip(unique, copies) for _ in range(n)] != seq:
            raise ValueError("Cached A3M query chains differ from FASTA")
    context = nullcontext()
    if performance is not None:
        from intel_instrumentation import observe
        performance["msa_load_seconds"] = time.perf_counter() - msa_start
        context = observe(performance, runners, job)
    with context:
        batch.run(queries=[(job["name"], query, a3m, None)], result_dir=target,
              num_models=job["models"], is_complex=len(seq) > 1, model_type=job.get("model_type", MODEL),
              data_dir=data, num_recycles=job["recycles"], random_seed=job["seed"],
              msa_mode=job["msa_mode"], num_seeds=job.get("num_seeds", 1),
              max_seq=job.get("max_seq"), max_extra_seq=job.get("max_extra_seq"), use_bfloat16=job["precision"] == "bf16", use_fast_kernels=False,
              compile_mode="full", num_relax=0, keep_existing_results=False)
    verify_outputs(target, job)
    weights = weight_checksums(job)
    if job.get("expected_weight_sha256") and set(weights.values()) != {job["expected_weight_sha256"]}:
        raise ValueError("Active weights differ from the pinned benchmark manifest")
    return dict(peak_jax_bytes=(device.memory_stats() or {}).get("peak_bytes_in_use"),
                weight_sha256=weights)


def verify_outputs(target, job):
    from validate_predictions import read_prediction

    for suffix in ("done.txt", "a3m"):
        if not (target / f"{job['name']}.{suffix}").is_file():
            raise ValueError(f"Missing {suffix} in {target}")
    structures = sorted(target.glob("*_unrelaxed_rank_*.pdb"))
    if len(structures) != job["models"] * job.get("num_seeds", 1):
        raise RuntimeError("ColabFold did not produce all requested predictions")
    for structure in structures:
        read_prediction(structure, job["sequence"].split(":"))


@lru_cache(maxsize=16)
def digest_weight(path, identity):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def weight_checksums(job):
    data = Path(job["data"])
    weights = {}
    for number in range(1, job["models"] + 1):
        suffix = "ptm" if job.get("model_type") == "alphafold2_ptm" else "multimer_v3"
        weight = data / "params" / f"params_model_{number}_{suffix}.npz"
        stat = weight.stat()
        weights[weight.name] = digest_weight(weight, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return weights


def worker(job, output, gpu, *, runners=None, device_locked=False):
    output.mkdir(parents=True, exist_ok=True)
    lock_dir = Path("/tmp") / f"colabfold-{os.getuid()}"
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    packages = ["jax", "jaxlib", "colabfold", "alphafold-colabfold"]
    if "oneapi" in os.environ["JAX_PLATFORMS"].split(","):
        packages.append("jax-oneapi-pjrt")
    job["versions"] = {package: version(package) for package in packages}
    signature = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
    destination = output / job["name"]
    def validate_existing():
        record = json.loads((destination / "run.json").read_text())
        expected = signature
        # Older CPU manifests also recorded the unused Intel package version.
        legacy_plugin = record.get("versions", {}).get("jax-oneapi-pjrt")
        if os.environ["JAX_PLATFORMS"] == "cpu" and legacy_plugin is not None:
            legacy_job = dict(job, versions=job["versions"] | {"jax-oneapi-pjrt": legacy_plugin})
            expected = hashlib.sha256(json.dumps(legacy_job, sort_keys=True).encode()).hexdigest()
        if record["signature"] != expected or record["backend"] != os.environ["JAX_PLATFORMS"]:
            raise ValueError(f"Existing settings differ in {destination}. Choose another output directory.")
        if (record.get("xla_flags", "") != os.environ.get("XLA_FLAGS", "") or
                record["weight_sha256"] != weight_checksums(job)):
            raise ValueError(f"Weights or compiler settings differ in {destination}")
        verify_outputs(destination, job)
        print(f"Skipping completed {destination}", flush=True)
    if destination.exists():
        validate_existing()
        return
    device_name = f"cuda-{gpu}" if os.environ["JAX_PLATFORMS"]=="cuda" else gpu
    device_lock = nullcontext() if device_locked else lock(lock_dir/device_name)
    with device_lock, lock(output / f".{job['name']}.lock"):
        if destination.exists():
            validate_existing()
            return
        attempt = Path(tempfile.mkdtemp(prefix=f".{job['name']}-", dir=output))
        start = time.monotonic()
        record = dict(job, xla_flags=os.environ.get("XLA_FLAGS", ""), signature=signature,
                      gpu=gpu, backend=os.environ["JAX_PLATFORMS"])
        print(f"Running {job['name']} on {gpu}, logs in {attempt}", flush=True)
        if job.get("instrument"):
            record["performance"] = {}
        stop = threading.Event()
        monitor = threading.Thread(target=sample_vram, args=(stop, record), daemon=True)
        if gpu != "cpu":
            monitor.start()
        try:
            record.update(predict(job, attempt, gpu, record.get("performance"), runners))
        except BaseException as exc:
            record["error"] = repr(exc)
            raise
        finally:
            stop.set()
            if monitor.is_alive():
                monitor.join()
            record["seconds"] = time.monotonic() - start
            (attempt / "run.json").write_text(json.dumps(record, indent=2))
        attempt.rename(destination)


def serve(gpu):
    from collections import OrderedDict
    import traceback

    lock_dir = Path("/tmp") / f"colabfold-{os.getuid()}"
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    runners = OrderedDict()
    with os.fdopen(os.dup(1), "wb") as rpc, ExitStack() as resources:
        reserved = False
        for line in sys.stdin.buffer:
            msg = json.loads(line)
            error = None
            with open(msg["log"], "a") as handle:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(handle.fileno(), 1)
                os.dup2(handle.fileno(), 2)
                try:
                    if not reserved:
                        resources.enter_context(lock(lock_dir / gpu, blocking=False))
                        reserved = True
                    worker(
                        dict(msg["job"], worker_mode="persistent"),
                        Path(msg["output"]), gpu, runners=runners, device_locked=True,
                    )
                except Exception as exc:
                    traceback.print_exc()
                    error = repr(exc)
                finally:
                    sys.stdout.flush()
                    sys.stderr.flush()
            rpc.write(json.dumps(dict(error=error)).encode()+b"\n")
            rpc.flush()
            if error:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, nargs="?", default=Path("predictions"))
    parser.add_argument("--gpus", default="0,1", help="0, 1, 0,1 or cpu for a reference run")
    parser.add_argument("--models", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--recycles", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", type=Path, default=ROOT / ".intel-data")
    args = parser.parse_args()
    gpus = args.gpus.split(",")
    if args.recycles < 0 or len(set(gpus)) != len(gpus) or (
            gpus != ["cpu"] and not set(gpus) <= {"0", "1"}):
        parser.error("Invalid recycle count or device selection")
    args.output.mkdir(parents=True, exist_ok=True)
    queue = Queue()
    for name, seq in queries(args.input).items():
        queue.put(dict(name=name, sequence=seq, models=args.models, recycles=args.recycles,
                       seed=args.seed, data=str(args.data.resolve()), model_type=MODEL,
                       msa_mode="single_sequence", precision="fp32"))

    def consume(gpu):
        env = environment(gpu)
        if gpu == "cpu":
            env["JAX_PLATFORMS"] = "cpu"
            env.pop("ONEAPI_DEVICE_SELECTOR")
            env["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "")
        failed = []
        while True:
            try:
                job = queue.get_nowait()
            except Empty:
                return failed
            print(f"Device {gpu}: {job['name']}", flush=True)
            start = time.monotonic()
            with tempfile.NamedTemporaryFile(mode="w", dir=args.output, delete=False,
                                             prefix=f".{job['name']}-", suffix=".log") as log:
                result = subprocess.run([PYTHON, __file__, "_worker", str(args.output), gpu],
                                        input=json.dumps(job), text=True, env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
                log.write(f"\nExit {result.returncode}, elapsed {time.monotonic()-start:.2f} s\n")
            if result.returncode:
                print(f"Device {gpu} failed: see {log.name}", file=sys.stderr)
                failed.append(job["name"])
    with ThreadPoolExecutor(len(gpus)) as pool:
        failures = [name for group in pool.map(consume, gpus) for name in group]
    if failures:
        sys.exit("Failed jobs: " + ", ".join(failures))


if __name__ == "__main__":
    if sys.argv[1:2] == ["_serve"]:
        serve(sys.argv[2])
    elif sys.argv[1:2] == ["_worker"]:
        worker(json.load(sys.stdin), Path(sys.argv[2]), sys.argv[3])
    else:
        main()
