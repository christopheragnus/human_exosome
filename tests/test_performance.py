import json
import os
import sys

import numpy as np
import pytest

from human_exosome.backends.intel_session import IntelSession
from human_exosome.config import Config
from human_exosome.performance.bench import MANIFEST, ROOT
from human_exosome.performance.shapes import target_lengths
from human_exosome.scheduler import Store

sys.path.insert(0, str(ROOT / "scripts"))
from intel_padding import pad_features, trim_result


def test_padded_features_preserve_real_residues_and_masks():
    x = np.arange(3)
    m = np.ones((2, 3))
    data = dict(
        aatype=x,
        asym_id=x,
        entity_id=x + 1,
        sym_id=x,
        msa_mask=m,
        seq_mask=m[0],
        seq_length=3,
    )
    padded = pad_features(data, 5)
    for k in ["aatype", "asym_id", "entity_id", "sym_id", "seq_mask"]:
        np.testing.assert_array_equal(padded[k][:3], data[k])
        assert not padded[k][3:].any()
    np.testing.assert_array_equal(padded["msa_mask"][:, :3], m)
    assert not padded["msa_mask"][:, 3:].any()
    assert padded["seq_length"] == 3
    out = trim_result(dict(pae=np.arange(25).reshape(5, 5), plddt=np.arange(5)), 3, 5)
    assert out["pae"].shape == (3, 3) and out["plddt"].shape == (3,)
    with pytest.raises(ValueError):
        pad_features(dict(data, unknown=m), 5)


def test_buckets_follow_manifest_and_exclude_capacity_probes():
    rows = json.loads(MANIFEST.read_text())
    bounds = target_lengths(rows)
    assert len(bounds) == 47 and "exo9-direct" not in bounds
    for k, target in bounds.items():
        n = len(rows[k]["sequence"].replace(":", ""))
        assert n <= target and target**2 <= 1.10 * n**2


def test_legacy_store_resumes_only_in_fresh_mode(
    tmp_path,
):
    c = Config.load(ROOT / "configs/exo9.yaml")
    c.output.directory = tmp_path
    store = Store(c)
    with store.connect() as db:
        data = json.loads(db.execute("select metadata from experiment").fetchone()[0])
        del data["config"]["prediction"]["worker_mode"]
        db.execute("update experiment set metadata=?", (json.dumps(data),))
    Store(c)
    c.prediction.worker_mode = "persistent"
    with pytest.raises(ValueError, match="settings"):
        Store(c)
    c.prediction.worker_mode = "fresh"
    c.prediction.num_recycles += 1
    with pytest.raises(ValueError, match="settings"):
        Store(c)


def test_session_restarts_after_process_loss(tmp_path, monkeypatch):
    # Real process pipes and fresh interpreter, without model weights.
    import human_exosome.backends.intel_session as module

    monkeypatch.setattr(module, "ROOT", tmp_path)
    path = tmp_path / "scripts"
    path.mkdir()
    (path / "run_colabfold.py").write_text(
        "import json, os, socket, sys\n"
        "for line in sys.stdin.buffer:\n"
        "  if json.loads(line)['job']['name']=='crash': os._exit(7)\n"
        "  sys.stdout.buffer.write(b'{\"error\":null}\\n'); sys.stdout.buffer.flush()\n"
    )
    session = IntelSession(sys.executable, 0, os.environ.copy())
    try:
        session.predict(dict(name="ok"), tmp_path, tmp_path / "log")
        pid = session.process.pid
        session.predict(dict(name="ok"), tmp_path, tmp_path / "log")
        assert pid == session.process.pid
        with pytest.raises(RuntimeError, match="exited"):
            session.predict(dict(name="crash"), tmp_path, tmp_path / "log")
        session.predict(dict(name="ok"), tmp_path, tmp_path / "log")
        assert pid != session.process.pid
    finally:
        session.close()


def test_benchmark_records_cold_failure_and_stops_oom_repeats(tmp_path, monkeypatch):
    from human_exosome.performance import experiments

    seen = []

    def fail(job, output, gpu, runner):
        seen.append((gpu, output.name))
        return "out_of_memory"

    monkeypatch.setattr(experiments, "attempt", fail)
    experiments.cells(tmp_path, {"yeast-direct": {"precision": "fp32"}}, [0, 1])
    assert sorted(seen) == [(0, "cold"), (1, "cold")]


def test_bf16_requires_completed_fp32_repeats(tmp_path):
    from human_exosome.performance.experiments import validate_repeatability

    (tmp_path / "cold").mkdir()
    (tmp_path / "cold/job.measurement.json").write_text('{"status":"completed"}')
    (tmp_path / "warm1").mkdir()
    (tmp_path / "warm1/parity.json").write_text('{"passed":false}')
    with pytest.raises(ValueError, match="repeatability"):
        validate_repeatability(tmp_path, "job")


def test_crash_attempt_retains_inputs_and_rejects_overwrite(tmp_path):
    from human_exosome.performance.bench import attempt

    class Crashed:
        def predict(self, *args):
            raise RuntimeError("lost connection")

    job = dict(name="control", sequence="AC", precision="fp32")
    assert attempt(job, tmp_path, 0, Crashed()) == "failed"
    row = json.loads((tmp_path / "control.measurement.json").read_text())
    assert row["sequence"] == "AC" and row["status"] == "failed"
    with pytest.raises(ValueError, match="exists"):
        attempt(job, tmp_path, 0, Crashed())


def test_monomer_features_can_dispatch_to_cpu_with_one_isolated_gpu():
    from human_exosome.performance.bench import model_environment

    env = model_environment(1, {"model_type": "alphafold2_ptm"})
    assert env["JAX_PLATFORMS"] == "oneapi,cpu"
    assert env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:1"
    assert (
        model_environment(1, {"model_type": "alphafold2_multimer_v3"})["JAX_PLATFORMS"]
        == "oneapi"
    )


def test_published_prediction_reuse_distinguishes_precision_and_compilation(
    tmp_path, monkeypatch
):
    import hashlib
    import run_colabfold as intel

    monkeypatch.setenv("JAX_PLATFORMS", "oneapi")
    monkeypatch.setenv("XLA_FLAGS", "")
    monkeypatch.setattr(intel, "version", lambda package: "pinned")
    monkeypatch.setattr(intel, "weight_checksums", lambda job: {"weight": "digest"})
    monkeypatch.setattr(intel, "verify_outputs", lambda folder, job: None)
    job = dict(
        name="control",
        precision="fp32",
        seed=42,
        versions=dict.fromkeys(
            ["jax", "jaxlib", "colabfold", "alphafold-colabfold", "jax-oneapi-pjrt"],
            "pinned",
        ),
    )
    signature = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
    folder = tmp_path / "control"
    folder.mkdir()
    (folder / "run.json").write_text(
        json.dumps(
            dict(
                signature=signature,
                backend="oneapi",
                weight_sha256={"weight": "digest"},
                xla_flags="",
            )
        )
    )
    intel.worker(dict(job), tmp_path, "0")
    for change in (
        dict(worker_mode="persistent", instrument=True),
        dict(precision="bf16"),
        dict(padded_length=512),
        dict(msa_depth_multiple=32),
        dict(seed=43),
    ):
        with pytest.raises(ValueError, match="Existing settings differ"):
            intel.worker(dict(job, **change), tmp_path, "0")


def test_persistent_worker_reports_occupied_device(tmp_path):
    import subprocess
    import run_colabfold as intel

    device_lock = tmp_path / "device"
    message = dict(job={"name": "control"}, output=str(tmp_path), log=str(tmp_path / "log"))
    with intel.lock(device_lock):
        process = subprocess.run(
            [sys.executable, intel.__file__, "_serve", str(device_lock)],
            input=json.dumps(message) + "\n",
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    assert "Device lock is busy" in json.loads(process.stdout)["error"]


def test_cpu_worker_does_not_require_intel_plugin(tmp_path, monkeypatch):
    import run_colabfold as intel

    packages = {"jax", "jaxlib", "colabfold", "alphafold-colabfold"}
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(intel, "version", dict.fromkeys(packages, "pinned").__getitem__)
    monkeypatch.setattr(intel, "predict", lambda *args: {})
    intel.worker({"name": "control"}, tmp_path, "cpu")
    record = json.loads((tmp_path / "control/run.json").read_text())
    assert set(record["versions"]) == packages


def test_baseline_propagates_worker_failure(tmp_path, monkeypatch):
    from human_exosome.performance import experiments

    monkeypatch.setattr(experiments, "attempt", lambda *args: "failed")
    with pytest.raises(RuntimeError, match="control GPU 0 cold: failed"):
        experiments.cells(tmp_path, {"control": {"precision": "fp32"}}, [0])
