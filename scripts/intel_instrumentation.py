"""Per-attempt instrumentation inside the isolated Intel interpreter."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
import json
import os
from pathlib import Path
import platform
import re
import time
from unittest.mock import patch

from check_intel_gpu import xe_clients


def sample(record):
    rss = re.search(r"^VmRSS:\s+(\d+)", Path("/proc/self/status").read_text(), re.M)
    if rss:
        record["peak_rss_bytes"] = max(
            record.get("peak_rss_bytes", 0), int(rss[1]) * 1024
        )
    clients = {}
    cycles = Counter()
    total_cycles = Counter()
    for fields in xe_clients():
        pci = fields["drm-pdev"]
        client = (pci, fields["drm-client-id"])
        if client in clients:
            continue
        cycles[pci] += int(fields.get("drm-cycles-ccs", "0"))
        total_cycles[pci] += int(fields.get("drm-total-cycles-ccs", "0"))
        clients[client] = sum(
            int(v.split()[0])
            * {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}[v.split()[-1]]
            for k, v in fields.items()
            if k.startswith("drm-resident-vram")
        )
    for pci in {k[0] for k in clients}:
        peaks = record.setdefault("peak_vram_by_pci", {})
        peaks[pci] = max(
            peaks.get(pci, 0), sum(v for k, v in clients.items() if k[0] == pci)
        )
        hw = Path("/sys/bus/pci/devices") / pci
        if total_cycles[pci]:
            pairs = record.setdefault("ccs_cycles", {}).setdefault(
                pci, [[cycles[pci], total_cycles[pci]], None]
            )
            pairs[1] = [cycles[pci], total_cycles[pci]]
        for file in hw.glob("hwmon/hwmon*/temp*_input"):
            try:
                temps = record.setdefault("peak_temperature_c", {})
                temps[pci] = max(temps.get(pci, 0), int(file.read_text()) / 1000)
            except (OSError, ValueError):
                pass
        for file in hw.glob("hwmon/hwmon*/energy1_input"):
            try:
                counter = int(file.read_text())
                energy = record.setdefault("energy_counter_uj", {}).setdefault(
                    pci, [counter, counter]
                )
                energy[1] = counter
            except (OSError, ValueError):
                pass


@contextmanager
def observe(record, runners, job):
    import jax
    from alphafold.model.model import RunModel
    from colabfold import batch
    from colabfold.alphafold import models

    times = record["stage_seconds"] = Counter()
    events = record["jax_seconds"] = Counter()
    counts = record["jax_events"] = Counter()
    if os.environ.get("JAX_PLATFORMS", "").split(",")[0] == "oneapi":
        selected = int(os.environ["ONEAPI_DEVICE_SELECTOR"].rsplit(":", 1)[1])
        record["selected_pci"] = sorted(
            p.name
            for p in Path("/sys/bus/pci/devices").iterdir()
            if (p / "device").read_text().strip() == "0xe223"
            and (p / "vendor").read_text().strip() == "0x8086"
        )[selected]
    record.update(
        worker_pid=os.getpid(), kernel=platform.release(), sample_interval_seconds=0.5
    )

    def duration(event, value, **kwargs):
        events[event] += value
        counts[event] += 1

    def span(event, start, end, **kwargs):
        duration(event, end - start)

    def timed(fn, key):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                times[key] += time.perf_counter() - start

        return wrapped

    load = models.load_models_and_params

    def load_runner(**kwargs):
        key = json.dumps(kwargs, sort_keys=True, default=str)
        record["effective_runner"] = json.loads(key)
        if runners is not None and key in runners:
            runners.move_to_end(key)
            record["runner_cache_hit"] = True
            return runners[key]
        record["runner_cache_hit"] = False
        result = load(**kwargs)
        if runners is not None:
            runners[key] = result
            if len(runners) > 4:
                runners.popitem(last=False)
        return result

    predict = RunModel.predict

    def measured_predict(runner, feat, *args, **kwargs):
        length = len(feat["aatype"])
        padded = job.get("padded_length", 0)
        if padded and padded != length:
            from intel_padding import pad_features

            if not runner.multimer_mode or length <= 256:
                raise ValueError(
                    "Padding trial requires a multimer longer than 256 residues"
                )
            feat = pad_features(feat, padded)
        record["feature_shapes"] = {
            k: list(v.shape) for k, v in feat.items() if hasattr(v, "shape")
        }
        apply = runner.apply

        def measured_apply(*args, **kwargs):
            start = time.perf_counter()
            result = jax.block_until_ready(apply(*args, **kwargs))
            record.setdefault("synchronized_apply_seconds", []).append(
                time.perf_counter() - start
            )
            return result

        with patch.object(runner, "apply", measured_apply):
            result = predict(runner, feat, *args, **kwargs)
        record.setdefault("actual_recycles", []).append(int(result[1]))
        if padded and padded != length:
            from intel_padding import trim_result

            return trim_result(result[0], length, padded), result[1]
        return result

    original = batch.predict_structure

    def prediction_stage(**kwargs):
        multiple = job.get("msa_depth_multiple", 0)
        if multiple and "multimer" in kwargs["model_type"]:
            depth = kwargs["msa_pad_depth"]
            kwargs["msa_pad_depth"] = ((depth + multiple - 1) // multiple) * multiple
        return original(**kwargs)

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                models, "load_models_and_params", timed(load_runner, "runner_init")
            )
        )
        stack.enter_context(
            patch.object(
                batch,
                "generate_input_feature",
                timed(batch.generate_input_feature, "features"),
            )
        )
        stack.enter_context(
            patch.object(
                RunModel,
                "process_features",
                timed(RunModel.process_features, "features"),
            )
        )
        stack.enter_context(
            patch.object(RunModel, "predict", timed(measured_predict, "predict"))
        )
        stack.enter_context(
            patch.object(
                batch,
                "predict_structure",
                timed(prediction_stage, "predict_and_postprocess"),
            )
        )

        def cache_event(event, **kwargs):
            if event.startswith("/jax/compilation_cache/"):
                counts[event] += 1

        jax.monitoring.register_event_listener(cache_event)
        stack.callback(jax.monitoring.unregister_event_listener, cache_event)
        jax.monitoring.register_event_duration_secs_listener(duration)
        stack.callback(jax.monitoring.unregister_event_duration_listener, duration)
        jax.monitoring.register_event_time_span_listener(span)
        stack.callback(jax.monitoring.unregister_event_time_span_listener, span)
        yield
