import json
import shutil
import subprocess
import threading
import time
import zipfile
from collections import Counter
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import ValidationError
from human_exosome import msa, scheduler
from human_exosome.assembly.combfold import assemble, prepare
from human_exosome.config import Config
from human_exosome.evaluation.metrics import report, score_structure
from human_exosome.evaluation.prediction import read_prediction
from human_exosome.subunits import Subunit, load_subunits


@pytest.fixture
def config(tmp_path):
    c = Config.load(msa.ROOT / "configs/exo9-validation.yaml")
    c.output.directory = tmp_path / "run"
    c.msa.cache_dir = tmp_path / "msa"
    return c


@pytest.fixture
def prediction(tmp_path):
    folder = tmp_path / "fixture"
    with zipfile.ZipFile(Path(__file__).parent / "fixtures/CSL4_MTR3.zip") as archive:
        archive.extractall(folder)
    return folder


def test_datasets(config):
    units = load_subunits(config.experiment.subunits)
    assert len(units) == 9 and sum(len(v.sequence) for v in units.values()) == 2521
    assert len(load_subunits(msa.ROOT / "data/exo11/subunits.json")) == 11
    assert (
        units["CSL4"].sequence
        != load_subunits(msa.ROOT / "data/2nn6/subunits.json")["CSL4"].sequence
    )
    raw = units["CSL4"].model_dump()
    for bad in (
        dict(chain_names="A"),
        dict(start_res=0),
        dict(sequence="AA"),
        dict(chain_names=["XYZ"]),
    ):
        with pytest.raises(ValidationError):
            Subunit.model_validate(raw | bad)


def test_cache(config, monkeypatch):
    settings = config.msa.search_settings()
    chains = ["AAAA", "CCC"]
    calls = []

    def fetch(command, **kwargs):
        calls.append(command)
        command[-1].write_text("#4,3\t1,1\n>A\tB\nAAAACCC\n")

    monkeypatch.setattr(subprocess, "run", fetch)
    a = msa.alignment(chains, settings, config.msa.cache_dir, "python")
    assert (
        a == msa.alignment(chains, settings, config.msa.cache_dir, "python")
        and len(calls) == 1
    )
    for changed in (list(reversed(chains)), chains + ["CCC"], ["AAAT", "CCC"]):
        assert msa.cache_key(changed, settings) != msa.cache_key(chains, settings)
    for field in ("strategy", "database_version", "host", "mode"):
        assert msa.cache_key(chains, settings | {field: "changed"}) != msa.cache_key(
            chains, settings
        )
    a.write_text("truncated")
    with pytest.raises(ValueError, match="Corrupt"):
        msa.alignment(chains, settings, config.msa.cache_dir, "python")


def test_parsing(config, prediction):
    u = load_subunits(config.experiment.subunits)
    pdb = next(prediction.glob("*.pdb"))
    _, coords, scores = read_prediction(pdb, [u[k].sequence for k in ("CSL4", "MTR3")])
    assert coords.shape == (467, 3) and scores["pae"].shape == (467, 467)
    f = next(prediction.glob("*.json"))
    data = json.loads(f.read_text())
    data["plddt"][0] = float("nan")
    f.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        read_prediction(pdb)


def test_resume_and_devices(config, prediction, tmp_path, monkeypatch):
    u = load_subunits(config.experiment.subunits)
    store = scheduler.Store(config)
    fastas = []
    for i in range(4):
        f = tmp_path / f"test{i}.fasta"
        f.write_text(f">{f.stem}\n{u['CSL4'].sequence}:{u['MTR3'].sequence}\n")
        fastas.append(f)
    store.add(fastas[0], "pairs", config.prediction)
    store.transition("test0", "running", device=1)
    calls = Counter()
    active = set()
    guard = threading.Lock()

    class Backend:
        def predict(self, fasta, output, device, alignment):
            name = fasta.stem
            with guard:
                assert device not in active
                active.add(device)
                calls[name] += 1
            try:
                time.sleep(0.02)
                if name == "test1" and calls[name] == 1:
                    raise RuntimeError("simulated interruption")
                dest = output / name
                dest.parent.mkdir(exist_ok=True)
                shutil.copytree(prediction, dest)
                (dest / "run.json").write_text('{"seconds":1.5}')
                return dest
            finally:
                with guard:
                    active.remove(device)

    monkeypatch.setattr(scheduler, "alignment", lambda *args: tmp_path / "cached.a3m")
    for _ in range(2):
        scheduler.run_stage(config, store, fastas, "pairs", backend=Backend())
    assert calls == {"test0": 1, "test1": 2, "test2": 1, "test3": 1}
    with closing(store.connect()) as db:
        assert db.execute(
            "SELECT count(*) FROM jobs WHERE status='completed'"
        ).fetchone() == (4,)
        assert db.execute(
            "SELECT count(*) FROM events WHERE state='failed'"
        ).fetchone() == (1,)
        assert db.execute("SELECT count(DISTINCT device) FROM jobs").fetchone() == (2,)
    fastas[0].write_text(">test0\nAAAA:CC\n")
    with pytest.raises(ValueError, match="Duplicate"):
        store.add(fastas[0], "pairs", config.prediction)


def test_metrics(config, prediction):
    u = load_subunits(config.experiment.subunits)
    u = {
        k: u[k].model_copy(update={"chain_names": [c]})
        for k, c in (("CSL4", "A"), ("MTR3", "B"))
    }
    p = next(prediction.glob("*.pdb"))
    scores = score_structure(p, p, u)
    assert scores["tm_score_native"] == pytest.approx(1)
    assert scores["ca_rmsd_angstrom"] < 1e-6
    assert (
        scores["ca_lddt"]
        == scores["ca_contact_recall"]
        == scores["ca_contact_precision"]
        == 1
    )
    assert scores["complete"] and scores["interfaces"]["AB"]["DockQ"] == pytest.approx(
        1, abs=1e-6
    )


def test_upstream_assembly(config, prediction):
    if not (
        config.assembly.checkout / "CombinatorialAssembler/CombinatorialAssembler.out"
    ).exists():
        pytest.skip(
            "Run scripts/setup_combfold.sh for the CPU assembly integration test"
        )
    u = load_subunits(config.experiment.subunits)
    all_pairs = prepare(config, u, "pairs")
    assert len(all_pairs) == 36
    assert all(f.read_text().splitlines()[1].count(":") == 1 for f in all_pairs)
    config.output.directory = config.output.directory / "pair-assembly"
    pair = {k: u[k] for k in ("CSL4", "MTR3")}
    prepare(config, pair, "pairs")
    out = assemble(config, [prediction])
    assert list(out.glob("output_clustered_*.pdb"))
    (prediction / "run.json").write_text(json.dumps({"backend": "fixture"}))
    summary = report(config, pair, out, [prediction])
    result = json.loads(Path(summary["report"]).read_text())
    first = result["ranked"][0]
    assert first["combfold_rank"] == 1 and first["complete"]
    assert result["provenance"]["predictions"]["fixture"]["backend"] == "fixture"


def test_native_reference_adapter(config, prediction, tmp_path, monkeypatch):
    import pickle
    import numpy as np
    from human_exosome.backends.alphafold2 import AlphaFold2
    from human_exosome.config import Prediction

    units = load_subunits(config.experiment.subunits)
    chains = [units[k].sequence for k in ("CSL4", "MTR3")]
    fasta = tmp_path / "native_pair.fasta"
    fasta.write_text(">native_pair\n" + ":".join(chains) + "\n")
    settings = Prediction.model_validate(
        config.prediction.model_dump()
        | dict(
            backend="alphafold2",
            reference_command=["test-native-launcher"],
            accelerator="cuda",
            num_models=5,
            num_recycles=20,
            templates=True,
            precision="native",
            max_seq="native",
            max_extra_seq="native",
        )
    )
    scores = json.loads(next(prediction.glob("*.json")).read_text())
    native_scores = {k: np.array(scores[k]) for k in ("plddt", "ptm", "iptm")}
    native_scores["predicted_aligned_error"] = np.array(scores["pae"])
    order = [f"model_{i}_multimer_v3_pred_0" for i in range(1, 6)]

    def launch(args, **kwargs):
        flags = dict(s.removeprefix("--").split("=", 1) for s in args[1:])
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "1"
        assert Path(flags["fasta_paths"]).read_text().splitlines()[1::2] == chains
        dest = Path(flags["output_dir"]) / fasta.stem
        dest.mkdir(parents=True)
        (dest / "ranking_debug.json").write_text(json.dumps({"order": order}))
        (dest / "timings.json").write_text("{}")
        for name in order:
            shutil.copyfile(
                next(prediction.glob("*.pdb")), dest / f"unrelaxed_{name}.pdb"
            )
            (dest / f"result_{name}.pkl").write_bytes(pickle.dumps(native_scores))

    monkeypatch.setattr(subprocess, "run", launch)
    folder = AlphaFold2(settings).predict(fasta, tmp_path / "outputs", 1)
    result = scheduler.validate_output(folder, fasta, settings)
    assert result["msa_source"] == "native AlphaFold databases"


def test_predict_groups_disabled_without_pair_outputs(config):
    from human_exosome.cli import execute

    config.assembly.predict_groups = False
    assert execute("predict-groups", config) == {"groups": 0}


def test_assembly_tracks_replaced_and_removed_inputs(config, prediction, monkeypatch):
    from human_exosome.assembly import combfold

    config.output.directory.mkdir()
    calls = []

    def upstream(config, script, subunits, inputs, out):
        calls.append(sorted(path.name for path in inputs.iterdir()))
        ranked = out / "assembled_results"
        ranked.mkdir(parents=True)
        (ranked / "output_clustered_1.pdb").write_text(str(len(calls)))
        (ranked / "confidence.txt").write_text("output_clustered_1.pdb 1\n")

    monkeypatch.setattr(combfold, "upstream", upstream)
    ranked = assemble(config, [prediction])
    assert assemble(config, [prediction]) == ranked
    assert len(calls) == 1
    next(prediction.glob("*.json")).write_text("{}")
    assemble(config, [prediction])
    assert (ranked / "output_clustered_1.pdb").read_text() == "2"
    assemble(config, [])
    assert calls[-1] == []


def test_regenerated_groups_use_current_pair_scores(config, monkeypatch):
    from human_exosome.assembly import combfold

    root = config.output.directory
    inputs = root / "pair-inputs"
    inputs.mkdir(parents=True)
    score = inputs / "pair.json"
    score.write_text("old")
    units = load_subunits(config.experiment.subunits)
    store = scheduler.Store(config)
    calls = []

    def upstream(config, script, *args):
        out = args[args.index("--output-fasta-folder") + 1]
        out.mkdir()
        name = score.read_text()
        calls.append(name)
        (out / (name + ".fasta")).write_text(f">{name}\nAC\n")

    monkeypatch.setattr(combfold, "upstream", upstream)
    (old,) = prepare(config, units, "groups", inputs)
    store.add(old, "groups", config.prediction)
    prepare(config, units, "groups", inputs)
    score.write_text("new")
    (new,) = prepare(config, units, "groups", inputs)
    assert calls == ["old", "new"] and not old.exists()
    with pytest.raises(ValueError, match="incomplete"):
        store.outputs("groups")
    store.add(new, "groups", config.prediction)
    store.transition(new.stem, "completed")
    monkeypatch.setattr(scheduler, "validate_output", lambda *args: {})
    assert store.outputs("groups") == [root / "groups" / new.stem]
