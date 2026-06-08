"""Aggregate Gaussian Quality Field experiment folders.

The runner writes one ``metrics.json`` per scene/budget/weight setting. This
script flattens those JSON files into a CSV and a compact Markdown summary for
paper-table drafting.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


METRIC_FIELDS = [
    "selected_count",
    "total_voxels",
    "mean_quality",
    "quality_gain",
    "initial_region_mean_quality_before",
    "initial_region_mean_quality_after",
    "initial_region_quality_gain",
    "low_quality_initial_voxels",
    "low_quality_region_mean_quality_before",
    "low_quality_region_mean_quality_after",
    "low_quality_region_quality_gain",
    "revisited_low_quality_region_mean_quality_before",
    "revisited_low_quality_region_mean_quality_after",
    "revisited_low_quality_region_quality_gain",
    "new_region_mean_quality",
    "low_quality_fraction",
    "mean_boundary_score",
    "mean_pairwise_redundancy",
    "selected_visible_voxels",
    "newly_covered_voxels",
    "new_voxels",
    "revisited_initial_voxels",
    "low_quality_revisited_voxels",
    "low_quality_revisited_fraction",
    "low_quality_revisited_mass",
    "selected_boundary_mass",
    "planning_utility_proxy",
]

OURS_METHODS = {
    "quality_field",
    "adaptive_quality_field",
    "repairable_adaptive_quality_field",
    "agqf_oed",
}


def load_rows(input_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    metrics_paths = sorted(input_root.rglob("metrics.json"))
    for metrics_path in metrics_paths:
        with metrics_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        run = str(metrics_path.parent.relative_to(input_root))
        scene = Path(data.get("scene", "")).name
        weights = data.get("quality_field_weights", {})
        params = data.get("parameters", {})
        methods = data.get("methods", {})

        for method, metrics in methods.items():
            row: dict[str, Any] = {
                "run": run,
                "scene": scene,
                "method": method,
                "budget": data.get("budget"),
                "initial_frames": data.get("initial_frames"),
                "candidate_frames": data.get("candidate_frames"),
                "initial_voxels": data.get("initial_voxels"),
                "initial_mean_quality": data.get("initial_mean_quality"),
                "runtime_seconds": data.get("runtime_seconds"),
                "qf_unseen_weight": weights.get("unseen"),
                "qf_low_quality_weight": weights.get("low_quality"),
                "qf_boundary_weight": weights.get("boundary"),
                "qf_angle_weight": weights.get("angle"),
                "qf_redundancy_weight": weights.get("redundancy"),
                "adaptive_coverage_gain": data.get("adaptive_parameters", {}).get("coverage_gain"),
                "adaptive_repair_gain": data.get("adaptive_parameters", {}).get("repair_gain"),
                "adaptive_redundancy_gain": data.get("adaptive_parameters", {}).get("redundancy_gain"),
                "voxel_size": params.get("voxel_size"),
                "sample_step": params.get("sample_step"),
                "seed": params.get("seed"),
            }
            for field in METRIC_FIELDS:
                row[field] = metrics.get(field)
            rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def metric_value(row: dict[str, Any], metric: str, fallback_metric: str | None = None) -> Any:
    value = row.get(metric)
    if value is None and fallback_metric is not None:
        value = row.get(fallback_metric)
    return value


def best_baseline(
    rows: list[dict[str, Any]],
    metric: str,
    fallback_metric: str | None = None,
) -> dict[str, Any] | None:
    baselines = [row for row in rows if row["method"] not in OURS_METHODS]
    if not baselines:
        return None
    return max(
        baselines,
        key=lambda row: metric_value(row, metric, fallback_metric) or float("-inf"),
    )


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["run"], []).append(row)

    lines = ["# GQF Experiment Aggregate", ""]
    lines.append(f"Runs: {len(grouped)}")
    lines.append(f"Rows: {len(rows)}")
    lines.append("")

    lines.append("## Ours Versus Best Baseline")
    lines.append("")
    lines.append(
        "| Run | Scene | K | Method | New Voxels | Best Base New | "
        "Revisited Low-Q Gain | Best Base Revisited Low-Q Gain | Utility | Best Base Utility | Redundancy |"
    )
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for run, run_rows in grouped.items():
        base_new = best_baseline(run_rows, "new_voxels")
        base_gain = best_baseline(
            run_rows,
            "revisited_low_quality_region_quality_gain",
            "low_quality_region_quality_gain",
        )
        base_utility = best_baseline(run_rows, "planning_utility_proxy")
        if base_new is None or base_gain is None or base_utility is None:
            continue
        for ours in [row for row in run_rows if row["method"] in OURS_METHODS]:
            lines.append(
                "| "
                f"{run} | {ours['scene']} | {ours['budget']} | {ours['method']} | "
                f"{ours['new_voxels']} | {base_new['new_voxels']} | "
                f"{fmt(metric_value(ours, 'revisited_low_quality_region_quality_gain', 'low_quality_region_quality_gain'))} | "
                f"{fmt(metric_value(base_gain, 'revisited_low_quality_region_quality_gain', 'low_quality_region_quality_gain'))} | "
                f"{fmt(ours['planning_utility_proxy'], 1)} | {fmt(base_utility['planning_utility_proxy'], 1)} | "
                f"{fmt(ours['mean_pairwise_redundancy'])} |"
            )

    lines.append("")
    lines.append("## Method-Level Rows")
    lines.append("")
    lines.append(
        "| Run | Method | New Voxels | Low-Q Revisited | Revisited Low-Q Gain | Low-Q Gain | All-Map Gain | Utility | Redundancy |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        lines.append(
            "| "
            f"{row['run']} | {row['method']} | {row['new_voxels']} | "
            f"{row['low_quality_revisited_voxels']} | "
            f"{fmt(metric_value(row, 'revisited_low_quality_region_quality_gain', 'low_quality_region_quality_gain'))} | "
            f"{fmt(metric_value(row, 'low_quality_region_quality_gain', 'quality_gain'))} | "
            f"{fmt(row['quality_gain'])} | "
            f"{fmt(row['planning_utility_proxy'], 1)} | {fmt(row['mean_pairwise_redundancy'])} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    args = parser.parse_args()

    rows = load_rows(args.input_root)
    write_csv(args.output_csv, rows)
    write_markdown(args.output_md, rows)
    print(f"Aggregated {len(rows)} rows from {args.input_root}")


if __name__ == "__main__":
    main()
