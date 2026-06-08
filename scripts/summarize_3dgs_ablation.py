"""Summarize closed-loop 3DGS ablation summaries for paper tables."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any


METRICS = ["psnr", "ssim", "lpips"]


def parse_setting_dir(path: Path) -> tuple[str, int, str]:
    name = path.name
    if not name.endswith("_3run"):
        raise ValueError(f"Expected directory ending in _3run, got {path}")
    core = name.removesuffix("_3run")
    parts = core.split("_")
    if len(parts) < 3 or not parts[1].startswith("K"):
        raise ValueError(f"Expected name like room0_K8_full_3run, got {path}")
    scene = parts[0]
    budget = int(parts[1][1:])
    config = "_".join(parts[2:])
    return scene, budget, config


def load_summary(path: Path) -> dict[str, Any]:
    scene, budget, config = parse_setting_dir(path.parent)
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    agqf_rows = [row for row in rows if row["method"] == "agqf"]
    if len(agqf_rows) != 1:
        raise ValueError(f"Expected one agqf row in {path}, got {len(agqf_rows)}")
    row = agqf_rows[0]
    out: dict[str, Any] = {"scene": scene, "budget": budget, "config": config}
    for metric in METRICS:
        out[f"{metric}_mean"] = float(row[f"{metric}_mean"])
        out[f"{metric}_std"] = float(row[f"{metric}_std"])
    return out


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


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
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def config_sort_key(config: str) -> tuple[int, str]:
    order = {
        "full": 0,
        "no_adaptive": 1,
        "no_angle": 2,
        "no_boundary": 3,
        "no_low_quality": 4,
        "no_redundancy": 5,
    }
    return order.get(config, 99), config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    args = parser.parse_args()

    summary_paths = sorted(args.input_root.glob("*_3run/closed_loop_summary_mean_std.csv"))
    rows = [load_summary(path) for path in summary_paths]
    rows.sort(key=lambda row: (row["scene"], row["budget"], config_sort_key(row["config"])))
    write_csv(args.output_csv, rows)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["config"]].append(row)

    aggregate_rows: list[dict[str, Any]] = []
    for config in sorted(grouped, key=config_sort_key):
        config_rows = grouped[config]
        aggregate_rows.append(
            {
                "config": config,
                "settings": len(config_rows),
                "psnr_mean": mean([row["psnr_mean"] for row in config_rows]),
                "ssim_mean": mean([row["ssim_mean"] for row in config_rows]),
                "lpips_mean": mean([row["lpips_mean"] for row in config_rows]),
            }
        )

    aggregate_csv = args.output_csv.with_name(args.output_csv.stem + "_aggregate.csv")
    write_csv(aggregate_csv, aggregate_rows)

    lines = ["# Closed-loop 3DGS Ablation", ""]
    lines.append("## Average over Table-3 settings")
    lines.append("")
    lines.append("| Config | Settings | PSNR | SSIM | LPIPS |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in aggregate_rows:
        lines.append(
            "| "
            f"{row['config']} | {row['settings']} | "
            f"{fmt(row['psnr_mean'], 3)} | {fmt(row['ssim_mean'])} | {fmt(row['lpips_mean'])} |"
        )

    lines.append("")
    lines.append("## Per setting")
    lines.append("")
    lines.append("| Setting | Config | PSNR | SSIM | LPIPS |")
    lines.append("|---|---|---:|---:|---:|")
    for row in rows:
        setting = f"{row['scene']} K={row['budget']}"
        lines.append(
            "| "
            f"{setting} | {row['config']} | "
            f"{fmt(row['psnr_mean'], 3)} +/- {fmt(row['psnr_std'], 3)} | "
            f"{fmt(row['ssim_mean'])} +/- {fmt(row['ssim_std'])} | "
            f"{fmt(row['lpips_mean'])} +/- {fmt(row['lpips_std'])} |"
        )

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.output_csv}")
    print(f"Wrote {aggregate_csv}")
    print(f"Wrote {args.output_md}")


if __name__ == "__main__":
    main()
