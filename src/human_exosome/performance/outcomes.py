"""Summarize completed comparisons without interpreting missing results as passes."""

import json
from pathlib import Path


def outcomes(root, records, batches, warm_cells):
    def read(path):
        return json.loads(path.read_text())

    capacity = []
    for r in records:
        if (
            r["name"] in {"yeast-direct", "exo9-direct"}
            and r["path"].split("/")[-2] == "cold"
        ):
            parity = (root / r["path"]).with_name("parity.json")
            capacity.append(
                {
                    **{
                        k: r[k]
                        for k in (
                            "path",
                            "name",
                            "gpu",
                            "policy",
                            "status",
                            "peak_vram_bytes",
                        )
                    },
                    "accuracy": read(parity).get("accuracy")
                    if parity.exists()
                    else None,
                }
            )
    largest = {}
    for r in records:
        if r["status"] == "completed" and r["gpu"] != "cpu":
            key = f"{r['policy']}/gpu{r['gpu']}"
            if r["length"] > largest.get(key, {}).get("residues", 0):
                largest[key] = dict(name=r["name"], residues=r["length"])
    meta_by_batch = {key: read(root / key / "metadata.json") for key in batches}
    comparisons = {}
    for key, b in batches.items():
        parity = root / key / "batch-parity.json"
        if not parity.exists():
            continue
        p = read(parity)
        ref_dir = Path(p["reference"])
        try:
            ref = batches[str(ref_dir.relative_to(root))]
        except (KeyError, ValueError):
            continue
        comparisons[key] = dict(
            baseline=str(ref_dir.relative_to(root)),
            scientific_parity=p["passed"],
            batch_speedup=ref["dispatch_to_last_validation_seconds"]
            / b["dispatch_to_last_validation_seconds"],
            compile_reduction=1
            - b["cumulative_compile_seconds"] / ref["cumulative_compile_seconds"]
            if ref["cumulative_compile_seconds"]
            else None,
        )
        exact = [
            k
            for k, m in meta_by_batch.items()
            if m["command"] == "workers"
            and not m.get("length_order")
            and not m.get("msa_padding")
            and not m.get("disk_cache")
            and m.get("devices") == meta_by_batch[key].get("devices")
            and set(m["workloads"]) == set(meta_by_batch[key]["workloads"])
        ]
        if (
            meta_by_batch[key]["command"] == "compilation"
            or meta_by_batch[key].get("disk_cache")
        ) and len(exact) == 1:
            control = batches[exact[0]]["cumulative_compile_seconds"]
            if control:
                fraction = 1 - b["cumulative_compile_seconds"] / control
                comparisons[key].update(
                    exact_compile_control=exact[0],
                    compile_reduction_vs_exact=fraction,
                    compile_target_met=fraction >= 0.5,
                )
    matched = {}
    for f in sorted(root.rglob("metadata.json")):
        meta = read(f)
        if not meta.get("fp32_reference") or meta["command"] != "precision":
            continue
        for device in meta["devices"]:
            for workload in meta["workloads"]:
                rel = Path(f"gpu{device}") / workload
                a = warm_cells.get(str((f.parent / rel).relative_to(root)))
                try:
                    ref_key = str(
                        (Path(meta["fp32_reference"]) / rel).relative_to(root)
                    )
                except ValueError:
                    continue
                b = warm_cells.get(ref_key)
                if a and b and a["n"] == b["n"] == 3:
                    matched[str((f.parent / rel).relative_to(root))] = dict(
                        warm_speedup=b["median_warm_apply_seconds"]
                        / a["median_warm_apply_seconds"],
                        vram_reduction=1 - a["peak_vram_bytes"] / b["peak_vram_bytes"]
                        if b["peak_vram_bytes"] and a["peak_vram_bytes"] is not None
                        else None,
                    )
    for row in matched.values():
        row["warm_target_met"] = row["warm_speedup"] >= 1.25
        row["vram_target_met"] = (
            row["vram_reduction"] >= 0.20 if row["vram_reduction"] is not None else None
        )
    repeats = []
    for f in root.rglob("metadata.json"):
        m = read(f)
        if m.get("command") == "baseline" and not m.get("fp32_reference"):
            repeats.extend(
                str(p.relative_to(root))
                for p in f.parent.glob("gpu*/*/warm*/parity.json")
                if read(p).get("passed") is False
            )
    return dict(
        batch_comparisons=comparisons,
        capacity=capacity,
        largest_successful_tested=largest,
        precision_comparisons=matched,
        repeatability_failures=sorted(repeats),
        worker_stability={
            str(f.parent.relative_to(root)): read(f)
            for f in root.rglob("stability.json")
        },
    )
