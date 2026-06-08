"""Build a unified A-GQF candidate portfolio for renderer calibration."""

from __future__ import annotations

import argparse
import csv
from collections import OrderedDict
from pathlib import Path


DEFAULT_SOURCE_METHODS = [
    "coverage",
    "nbv_info_gain",
    "pop_gs_proxy",
    "agqf_oed",
    "quality_field",
    "adaptive_quality_field",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run-dir", required=True, type=Path)
    parser.add_argument("--variant-run-dir", required=True, type=Path)
    parser.add_argument("--output-run-dir", required=True, type=Path)
    parser.add_argument("--budget", required=True, type=int)
    parser.add_argument("--source-methods", nargs="*", default=DEFAULT_SOURCE_METHODS)
    parser.add_argument(
        "--variant-prefixes",
        nargs="*",
        default=[
            "interleave_",
            "rrf_",
            "agqf_tail_",
            "nbv_tail_",
            "agqf_swap_",
        ],
    )
    return parser.parse_args()


def read_selected(path: Path) -> dict[str, list[dict[str, str]]]:
    by_method: dict[str, list[dict[str, str]]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            by_method.setdefault(row["method"], []).append(row)
    for rows in by_method.values():
        rows.sort(key=lambda r: int(r["rank"]))
    return by_method


def frame_key(row: dict[str, str]) -> tuple[str, int]:
    return row["agent"], int(row["frame_id"])


def unique_budget(rows: list[dict[str, str]], budget: int) -> list[dict[str, str]]:
    out: OrderedDict[tuple[str, int], dict[str, str]] = OrderedDict()
    for row in rows:
        out.setdefault(frame_key(row), row)
        if len(out) >= budget:
            break
    return list(out.values())


def write_selected(path: Path, portfolio: dict[str, list[dict[str, str]]], budget: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["method", "rank", "agent", "frame_id", "visible_voxels", "boundary_mass"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for method, rows in portfolio.items():
            for rank, row in enumerate(unique_budget(rows, budget), start=1):
                writer.writerow(
                    {
                        "method": method,
                        "rank": rank,
                        "agent": row["agent"],
                        "frame_id": int(row["frame_id"]),
                        "visible_voxels": row.get("visible_voxels", 0),
                        "boundary_mass": row.get("boundary_mass", 0),
                    }
                )


def write_summary(path: Path, portfolio: dict[str, list[dict[str, str]]], budget: int) -> None:
    lines = ["# Unified A-GQF Portfolio", "", f"Budget: {budget}", ""]
    lines.append("| method | views | agent_1 | agent_2 | first views |")
    lines.append("| --- | ---: | ---: | ---: | --- |")
    for method, rows in portfolio.items():
        rows = unique_budget(rows, budget)
        a1 = sum(1 for row in rows if row["agent"] == "agent_1")
        a2 = sum(1 for row in rows if row["agent"] == "agent_2")
        first = " ".join(f"{row['agent'].replace('agent_', 'A')}:{row['frame_id']}" for row in rows[:8])
        lines.append(f"| {method} | {len(rows)} | {a1} | {a2} | {first} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    source = read_selected(args.source_run_dir / "selected_views.csv")
    variants = read_selected(args.variant_run_dir / "selected_views.csv")

    portfolio: OrderedDict[str, list[dict[str, str]]] = OrderedDict()
    for method in args.source_methods:
        if method in source:
            portfolio[method] = source[method]

    for method, rows in variants.items():
        if method in portfolio:
            continue
        if any(method.startswith(prefix) for prefix in args.variant_prefixes):
            portfolio[method] = rows

    if "adaptive_quality_field" not in portfolio:
        raise KeyError("adaptive_quality_field is required as the fallback candidate.")

    args.output_run_dir.mkdir(parents=True, exist_ok=True)
    write_selected(args.output_run_dir / "selected_views.csv", portfolio, args.budget)
    write_summary(args.output_run_dir / "summary.md", portfolio, args.budget)
    (args.output_run_dir / "methods.txt").write_text("\n".join(portfolio) + "\n", encoding="utf-8")
    print(f"Wrote {args.output_run_dir / 'selected_views.csv'}")
    print(f"Wrote {args.output_run_dir / 'methods.txt'}")


if __name__ == "__main__":
    main()
