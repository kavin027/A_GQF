"""Aggregate repeated closed-loop 3DGS summaries.

Each input directory should contain a ``closed_loop_summary.csv`` written by
``run_3dgs_closed_loop_experiment.py``. The output matches the existing
``closed_loop_summary_mean_std.csv`` format used by the paper tables.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


METRICS = [
    "psnr",
    "masked_psnr",
    "ssim",
    "lpips",
    "alpha_mean",
    "final_loss",
]


def sample_std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def read_summary(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def aggregate(input_dirs: list[Path]) -> list[dict[str, str]]:
    grouped: dict[str, dict[str, list[float]]] = {}
    method_order: list[str] = []
    for input_dir in input_dirs:
        rows = read_summary(input_dir / "closed_loop_summary.csv")
        for row in rows:
            method = row["method"]
            if method not in grouped:
                grouped[method] = {metric: [] for metric in METRICS}
                method_order.append(method)
            for metric in METRICS:
                grouped[method][metric].append(float(row[metric]))

    output_rows: list[dict[str, str]] = []
    for method in method_order:
        row: dict[str, str] = {"method": method}
        for metric in METRICS:
            values = grouped[method][metric]
            mean = sum(values) / len(values)
            row[f"{metric}_mean"] = f"{mean:.6f}"
            row[f"{metric}_std"] = f"{sample_std(values):.6f}"
        output_rows.append(row)
    return output_rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dirs", nargs="+", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    args = parser.parse_args()

    rows = aggregate(args.input_dirs)
    write_csv(args.output_csv, rows)
    print(f"Wrote {args.output_csv}")


if __name__ == "__main__":
    main()
