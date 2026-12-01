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
                        if b["peak_vram_bytes"]
                        else None,
                    )
    return dict(
        batch_comparisons=comparisons,
        capacity=capacity,
        largest_successful_tested=largest,
        precision_comparisons=matched,
        repeatability_failures=[
            str(f.relative_to(root))
            for f in root.rglob("parity.json")
            if read(f).get("passed") is False
        ],
        worker_stability={
            str(f.parent.relative_to(root)): read(f)
            for f in root.rglob("stability.json")
        },
    )
