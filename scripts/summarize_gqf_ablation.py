"""Summarize A-GQF ablation aggregates for paper tables."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any


METRICS = [
    "new_voxels",
    "planning_utility_proxy",
    "revisited_low_quality_region_quality_gain",
    "low_quality_region_quality_gain",
    "low_quality_revisited_voxels",
    "low_quality_revisited_fraction",
    "mean_pairwise_redundancy",
]


def as_float(value: str | None) -> float | None:
    if value in {None, ""}:
        return None
    return float(value)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def config_from_run(run: str) -> str:
    parts = Path(run).parts
    return parts[-1] if parts else run


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["config"] = config_from_run(row["run"])
        for metric in METRICS:
            row[metric] = as_float(row.get(metric))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    args = parser.parse_args()

    rows = load_rows(args.input_csv)
    agqf_rows = [row for row in rows if row["method"] == "adaptive_quality_field"]

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in agqf_rows:
        grouped[row["config"]].append(row)

    summary_rows = []
    for config, config_rows in sorted(grouped.items()):
        out: dict[str, Any] = {
            "config": config,
            "runs": len(config_rows),
        }
        for metric in METRICS:
            values = [row[metric] for row in config_rows if row[metric] is not None]
            out[f"avg_{metric}"] = mean(values)
        summary_rows.append(out)

    write_csv(args.output_csv, summary_rows)

    lines = ["# A-GQF Ablation Summary", ""]
    lines.append("## Adaptive Quality Field")
    lines.append("")
    lines.append(
        "| Config | Runs | New Voxels | Utility | Revisited Low-Q Gain | "
        "Low-Q Gain | Low-Q Revisited | Redundancy |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in summary_rows:
        lines.append(
            "| "
            f"{row['config']} | {row['runs']} | "
            f"{fmt(row['avg_new_voxels'], 1)} | "
            f"{fmt(row['avg_planning_utility_proxy'], 1)} | "
            f"{fmt(row['avg_revisited_low_quality_region_quality_gain'])} | "
            f"{fmt(row['avg_low_quality_region_quality_gain'])} | "
            f"{fmt(row['avg_low_quality_revisited_voxels'], 1)} | "
            f"{fmt(row['avg_mean_pairwise_redundancy'])} |"
        )

    lines.append("")
    lines.append("## Per-Run Adaptive Rows")
    lines.append("")
    lines.append(
        "| Run | Scene | K | Config | New Voxels | Utility | Revisited Low-Q Gain | Redundancy |"
    )
    lines.append("|---|---|---:|---|---:|---:|---:|---:|")
    for row in agqf_rows:
        lines.append(
            "| "
            f"{row['run']} | {row['scene']} | {row['budget']} | {row['config']} | "
            f"{fmt(row['new_voxels'], 1)} | "
            f"{fmt(row['planning_utility_proxy'], 1)} | "
            f"{fmt(row['revisited_low_quality_region_quality_gain'])} | "
            f"{fmt(row['mean_pairwise_redundancy'])} |"
        )

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summarized {len(agqf_rows)} adaptive rows")


if __name__ == "__main__":
    main()
