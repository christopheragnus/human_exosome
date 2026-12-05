"""SQLite state transitions with a run-level process lock and one queue consumer per device."""

import hashlib
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from queue import Queue

from .msa import alignment
from .backends.colabfold import ColabFold
from .backends.base import PredictionBackend
from .config import Config


class Store:
    def __init__(self, config):
        self.settings = config.prediction
        self.root = config.output.directory
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "jobs.sqlite3"
        metadata = dict(
            config=config.model_dump(mode="json"),
            subunits=hashlib.sha256(
                config.experiment.subunits.read_bytes()
            ).hexdigest(),
            reference=hashlib.sha256(
                config.experiment.reference_pdb.read_bytes()
            ).hexdigest(),
        )
        signature = json.dumps(metadata, sort_keys=True)
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS experiment(metadata TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS jobs(
                 id TEXT PRIMARY KEY, stage TEXT NOT NULL, sequence_length INTEGER NOT NULL,
                 sequence_sha256 TEXT NOT NULL, model TEXT, models INTEGER, seed INTEGER,
                 output TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER DEFAULT 0,
                 device INTEGER, msa TEXT, seconds REAL, peak_vram_bytes INTEGER, error TEXT, category TEXT);
                CREATE TABLE IF NOT EXISTS events(time REAL, job TEXT, state TEXT, details TEXT);
            """)
            existing = db.execute("SELECT metadata FROM experiment").fetchone()
            if existing:
                previous = json.loads(existing[0])
                previous["config"] = Config.model_validate(
                    previous["config"]
                ).model_dump(mode="json")
                if previous != metadata:
                    raise ValueError(
                        "Experiment settings or input checksums changed. Select a new run directory."
                    )
            if not existing:
                db.execute("INSERT INTO experiment VALUES(?)", (signature,))

    def connect(self):
        return sqlite3.connect(self.path, timeout=60)

    def add(self, fasta, stage, p):
        sequence = fasta.read_text().splitlines()[1]
        signature = hashlib.sha256(sequence.encode()).hexdigest()
        with closing(self.connect()) as db, db:
            db.execute(
                """INSERT OR IGNORE INTO jobs(id,stage,sequence_length,sequence_sha256,model,
                       models,seed,output) VALUES(?,?,?,?,?,?,?,?)""",
                (
                    fasta.stem,
                    stage,
                    len(sequence.replace(":", "")),
                    signature,
                    p.model,
                    p.num_models,
                    p.seed,
                    str(self.root / stage / fasta.stem),
                ),
            )
            if db.execute(
                "SELECT sequence_sha256,stage FROM jobs WHERE id=?", (fasta.stem,)
            ).fetchone() != (signature, stage):
                raise ValueError(f"Duplicate job ID {fasta.stem} with different inputs")

    def transition(self, name, state, **fields):
        columns = ["status=?"] + [f"{key}=?" for key in fields]
        if state == "running":
            columns.append("attempts=attempts+1")
        with closing(self.connect()) as db, db:
            db.execute(
                f"UPDATE jobs SET {','.join(columns)} WHERE id=?",
                (state, *fields.values(), name),
            )
            db.execute(
                "INSERT INTO events VALUES(?,?,?,?)",
                (time.time(), name, state, json.dumps(fields)),
            )

    def outputs(self, stage):
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT output,status FROM jobs WHERE stage=? ORDER BY id", (stage,)
            ).fetchall()
        fasta_dir = self.root / (stage + "-fastas")
        if stage == "groups" and (fasta_dir / "input-checksums.json").is_file():
            # Regenerating group FASTAs can retire jobs from an older selection.
            current = {fasta.stem for fasta in fasta_dir.glob("*.fasta")}
            rows = [(path, state) for path, state in rows if Path(path).name in current]
            if len(rows) != len(current):
                raise ValueError("Higher-order predictions are incomplete. Run predict-groups.")
        if any(state != "completed" for _, state in rows):
            raise ValueError(f"Unfinished {stage} predictions")
        outputs = [Path(path) for path, _ in rows]
        for folder in outputs:
            validate_output(
                folder,
                self.root / (stage + "-fastas") / (folder.name + ".fasta"),
                self.settings,
            )
        return outputs


def validate_output(folder, fasta, settings):
    from .evaluation.prediction import read_prediction

    record = json.loads((folder / "run.json").read_text())
    if record.get("worker_mode", "fresh") != settings.worker_mode:
        raise ValueError(f"Prediction worker mode differs in {folder}")
    if "msa_sha256" in record:
        cache = Path(record["msa"])
        if hashlib.sha256(cache.read_bytes()).hexdigest() != record["msa_sha256"]:
            raise ValueError(f"MSA provenance differs in {folder}")
    structures = sorted(folder.glob("*_unrelaxed_rank_*.pdb"))
    if len(structures) != settings.num_models * settings.num_seeds:
        raise ValueError(f"Incorrect prediction count in {folder}")
    seq = fasta.read_text().splitlines()[1].split(":")
    for pdb in structures:
        read_prediction(pdb, seq)
    return record


def classify(error):
    msg = str(error).lower()
    if "resource_exhausted" in msg or "out of memory" in msg:
        return "out_of_memory"
    if isinstance(error, ValueError):
        return "validation"
    return "prediction"


def run_stage(
    config,
    store,
    fastas,
    stage,
    msa_only=False,
    backend: PredictionBackend | None = None,
):
    p = config.prediction
    owns_backend = backend is None
    if backend is None:
        if p.backend == "alphafold2":
            from .backends.alphafold2 import AlphaFold2

            backend = AlphaFold2(p)
        else:
            backend = ColabFold(p)
    queue = Queue()
    failures = []

    def consume(device):
        while (item := queue.get()) is not None:
            fasta, msa = item
            for attempt in range(config.retries + 1):
                store.transition(
                    fasta.stem, "running", device=device, error=None, category=None
                )
                try:
                    folder = backend.predict(fasta, store.root / stage, device, msa)
                    store.transition(fasta.stem, "validating")
                    record = validate_output(folder, fasta, p)
                    store.transition(
                        fasta.stem,
                        "completed",
                        seconds=record["seconds"],
                        peak_vram_bytes=record.get("sampled_peak_vram_bytes"),
                    )
                    break
                except Exception as exc:
                    store.transition(
                        fasta.stem, "failed", error=str(exc), category=classify(exc)
                    )
                    if attempt == config.retries:
                        failures.append((fasta.stem, str(exc)))

    with ThreadPoolExecutor(len(p.devices)) as pool:
        workers = (
            [] if msa_only else [pool.submit(consume, device) for device in p.devices]
        )
        try:
            for fasta in fastas:
                store.add(fasta, stage, p)
                with closing(store.connect()) as db:
                    state = db.execute(
                        "SELECT status FROM jobs WHERE id=?", (fasta.stem,)
                    ).fetchone()[0]
                if state == "completed":
                    folder = store.root / stage / fasta.stem
                    try:
                        validate_output(folder, fasta, p)
                    except (OSError, ValueError, KeyError, AssertionError) as exc:
                        store.transition(
                            fasta.stem, "failed", error=str(exc), category="validation"
                        )
                        if folder.exists():
                            folder.rename(
                                folder.with_name(
                                    f".invalid-{folder.name}-{time.time_ns()}"
                                )
                            )
                    else:
                        continue
                chains = fasta.read_text().splitlines()[1].split(":")
                for attempt in range(config.retries + 1):
                    try:
                        msa = (
                            alignment(
                                chains,
                                config.msa.search_settings(),
                                config.msa.cache_dir,
                                p.python,
                            )
                            if p.backend == "colabfold"
                            else None
                        )
                    except Exception as exc:
                        store.transition(
                            fasta.stem, "failed", error=str(exc), category="msa"
                        )
                        if attempt == config.retries:
                            raise
                    else:
                        break
                store.transition(fasta.stem, "msa_ready", msa=str(msa) if msa else None)
                if not msa_only:
                    queue.put((fasta, msa))
        finally:
            for _ in workers:
                queue.put(None)
            try:
                for worker in workers:
                    worker.result()
            finally:
                if owns_backend and isinstance(backend, ColabFold):
                    backend.close()
    if failures:
        raise RuntimeError(f"Failed {stage} jobs: {failures}")
