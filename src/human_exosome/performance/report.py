"""Aggregate benchmark attempts; unavailable metrics remain null."""

from collections import defaultdict
import json
import re
from statistics import median
import sqlite3

from .bench import write

COMPILE = "/jax/core/compile/backend_compile_duration"


def load(path):
    return json.loads(path.read_text())


def summarize(root):
    records = []
    batches = {}
    cells = defaultdict(list)
    for path in sorted(root.rglob("*.measurement.json")):
        r = load(path)
        p = r.get("performance", {})
        times = p.get("stage_seconds", {})
        energy = p.get("energy_counter_uj", {})
        counters = p.get("ccs_cycles", {})
        utilization = {}
        for pci, (first, last) in counters.items():
            if last and last[1] > first[1]:
                utilization[pci] = (last[0] - first[0]) / (last[1] - first[1])
        duration = (
            p.get("jax_seconds", {}).get(COMPILE, 0) if "jax_seconds" in p else None
        )
        selected = p.get("selected_pci")
        if not selected:
            log = path.with_name(r["name"] + ".log")
            if log.exists():
                with log.open(errors="replace") as f:
                    match = re.search(
                        r"Verified Level Zero device [01] at PCI ([0-9a-f:.]+)",
                        f.read(8192),
                    )
                if match:
                    selected = match[1]
        peaks = p.get("peak_vram_by_pci", {})
        rec = dict(
            path=str(path.relative_to(root)),
            name=r["name"],
            gpu=r["gpu"],
            status=r["status"],
            policy=r.get("precision"),
            length=len(r.get("sequence", "").replace(":", "")),
            elapsed=r["dispatch_seconds"],
            selected_pci=selected,
            peak_vram_bytes=peaks.get(selected),
            all_adapters_peak_bytes=r.get("sampled_peak_vram_bytes"),
            alignment_load_seconds=p.get("msa_load_seconds"),
            postprocess_seconds=times["predict_and_postprocess"] - times["predict"]
            if "predict" in times and "predict_and_postprocess" in times
            else None,
            rss=p.get("peak_rss_bytes"),
            vram_by_pci=p.get("peak_vram_by_pci"),
            temperature_c=p.get("peak_temperature_c"),
            energy_j_by_pci={
                k: (end - start) / 1e6
                for k, (start, end) in energy.items()
                if end >= start
            },
            utilization_by_pci=utilization,
            compile_seconds=duration,
            disk_cache_hits=p.get("jax_events", {}).get(
                "/jax/compilation_cache/cache_hits", 0
            )
            if r.get("disk_cache")
            else None,
            synchronized_apply_seconds=sum(p.get("synchronized_apply_seconds", [])),
            stage_seconds=times,
            actual_recycles=p.get("actual_recycles"),
            runner_hit=p.get("runner_cache_hit"),
            worker_pid=p.get("worker_pid"),
        )
        records.append(rec)
        if (
            path.parent.name.startswith("warm")
            and path.parent.name != "warmup"
            and r["status"] == "completed"
        ):
            cells[str(path.parent.parent.relative_to(root))].append(rec)
    for f in sorted(root.rglob("batch.json")):
        d = load(f)
        if "batch_seconds" not in d:
            continue
        rel = str(f.parent.relative_to(root))
        attempts = [r for r in records if rel == "." or r["path"].startswith(rel + "/")]
        with sqlite3.connect(f"file:{f.parent}/jobs.sqlite3?mode=ro", uri=True) as db:
            first, last = db.execute(
                "select min(case when state='running' then time end),max(case when state='completed' then time end) from events"
            ).fetchone()
        top = load(f.parent / "evaluation.json")["ranked"][0]
        d.update(
            dispatch_to_last_validation_seconds=last - first,
            top_tm=top["tm_score_native"],
            top_dockq=top["mean_dockq_observed"],
            complete=top["complete"],
            cumulative_compile_seconds=sum(
                r["compile_seconds"]
                for r in attempts
                if r["compile_seconds"] is not None
            ),
            disk_cache_hits=sum(r["disk_cache_hits"] or 0 for r in attempts),
            jobs_by_worker={
                str(pid): sum(r["worker_pid"] == pid for r in attempts)
                for pid in {r["worker_pid"] for r in attempts}
            },
        )
        batches[rel] = d
    summary = {
        k: dict(
            n=len(v),
            median_warm_apply_seconds=median(
                r["synchronized_apply_seconds"] for r in v
            ),
            median_wall_seconds=median(r["elapsed"] for r in v),
            peak_vram_bytes=max(
                (r["peak_vram_bytes"] for r in v if r["peak_vram_bytes"] is not None),
                default=None,
            ),
        )
        for k, v in cells.items()
    }
    data = dict(attempts=records, batches=batches, warm_cells=summary)
    from .outcomes import outcomes

    data.update(outcomes(root.resolve(), records, batches, summary))
    write(root / "summary.json", data)
    tables(root, data)
    print(
        json.dumps(
            dict(attempts=len(records), batches=list(batches), warm_cells=len(summary))
        )
    )
    return data


def tables(root, data):
    lines = [
        "# B70 benchmark results",
        "",
        "## Full EXO9 batch",
        "",
        "| Run | Validated jobs | Dispatch to validation (s) | Assembly (s) | Summed compile (s) | TM-score | Mean DockQ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, b in data["batches"].items():
        lines.append(
            f"| {key} | {b['jobs']} | {b['dispatch_to_last_validation_seconds']:.1f} | {b['assembly_seconds']:.1f} | {b['cumulative_compile_seconds']:.1f} | {b['top_tm']:.4f} | {b['top_dockq']:.4f} |"
        )
    for is_monomer, title in [
        (True, "Monomer numerical controls"),
        (False, "Multimer measurements"),
    ]:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Workload and device | Warm runs | Median synchronized model time (s) | Median elapsed (s) | Peak resident VRAM (GiB) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for key, r in data["warm_cells"].items():
            if (key.split("/")[-1] in {"ubiquitin", "MTR3"}) != is_monomer:
                continue
            peak = r["peak_vram_bytes"]
            peak_text = f"{peak / 2**30:.2f}" if peak is not None else "unavailable"
            lines.append(
                f"| {key} | {r['n']} | {r['median_warm_apply_seconds']:.2f} | {r['median_wall_seconds']:.2f} | {peak_text} |"
            )
    lines.extend(
        [
            "",
            "## Single-card capacity",
            "",
            "| Policy | Device | Workload | Outcome |",
            "|---|---|---|---|",
        ]
    )
    for r in data["capacity"]:
        lines.append(f"| {r['policy']} | {r['gpu']} | {r['name']} | {r['status']} |")
    (root / "summary.md").write_text("\n".join(lines) + "\n")
