"""Compare direct and decomposed predictions, keeping model count and seed explicit."""

import argparse
import json
import sqlite3
from pathlib import Path
from human_exosome.config import Config


def cost(config):
    root = config.output.directory
    db = sqlite3.connect(f"file:{root}/jobs.sqlite3?mode=ro", uri=True)
    try:
        rows = db.execute(
            "select stage,sequence_length,seconds,peak_vram_bytes,output from jobs where status='completed'"
        ).fetchall()
        times = db.execute("select min(time), max(time) from events").fetchone()
    finally:
        db.close()
    if not rows:
        return dict(completed_jobs=0)
    rec = [json.loads((Path(r[4]) / "run.json").read_text()) for r in rows]
    imported = [
        Path(row[4]).is_symlink() or "source_job" in record
        for row, record in zip(rows, rec)
    ]
    return dict(
        completed_jobs=len(rows),
        fresh_gpu_hours=sum(row[2] for row, reused in zip(rows, imported) if not reused)
        / 3600,
        imported_jobs=sum(imported),
        reported_source_job_hours=sum(
            row[2] for row, reused in zip(rows, imported) if reused
        )
        / 3600,
        matched_workload_gpu_hours=sum(row[2] for row in rows) / 3600
        if all(r.get("source_model_count", r["models"]) == r["models"] for r in rec)
        else None,
        sampled_peak_vram_bytes=max(
            (r[3] for r in rows if r[3] is not None), default=None
        ),
        event_window_seconds=times[1] - times[0],
        max_prediction_residues=max(r[1] for r in rows),
        models_per_job=sorted(set(r["models"] for r in rec)),
        seeds=sorted(set(r["seed"] for r in rec)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--assembly-run", type=Path)
    parser.add_argument("--direct-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    c = Config.load(args.config)
    if args.assembly_run:
        c.output.directory = args.assembly_run
    result = json.loads((args.direct_run / "result.json").read_text())
    paired = json.loads((c.output.directory / "evaluation.json").read_text())
    summary = dict(assembly=cost(c))
    summary["assembly"]["structure"] = {
        k: paired["ranked"][0][k]
        for k in (
            "tm_score_native",
            "ca_rmsd_angstrom",
            "mean_dockq_observed",
            "complete",
            "interfaces",
        )
    }
    c.output.directory = args.direct_run
    summary["direct"] = cost(c)
    summary["direct"].update({k: v for k, v in result.items() if k != "metrics"})
    if "metrics" in result:
        summary["direct"]["structure"] = {
            k: result["metrics"][k] for k in summary["assembly"]["structure"]
        }
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
