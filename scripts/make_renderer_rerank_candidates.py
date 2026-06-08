"""Generate hybrid view-selection candidates for renderer-aware reranking."""

from __future__ import annotations

import argparse
import csv
from collections import OrderedDict
from pathlib import Path
from typing import Iterable


BASE_METHODS = ["coverage", "nbv_info_gain", "quality_field", "adaptive_quality_field"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run-dir", required=True, type=Path)
    parser.add_argument("--output-run-dir", required=True, type=Path)
    parser.add_argument("--budget", required=True, type=int)
    parser.add_argument("--scene-name", default="room1")
    parser.add_argument("--replace-counts", nargs="*", type=int, default=None)
    parser.add_argument("--max-single-swaps", type=int, default=6)
    return parser.parse_args()


def frame_key(row: dict[str, str]) -> tuple[str, int]:
    return row["agent"], int(row["frame_id"])


def read_selected(path: Path) -> dict[str, list[dict[str, str]]]:
    by_method: dict[str, list[dict[str, str]]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            by_method.setdefault(row["method"], []).append(row)
    for rows in by_method.values():
        rows.sort(key=lambda r: int(r["rank"]))
    return by_method


def unique_rows(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    seen: OrderedDict[tuple[str, int], dict[str, str]] = OrderedDict()
    for row in rows:
        seen.setdefault(frame_key(row), row)
    return list(seen.values())


def append_missing(base: list[dict[str, str]], donor: list[dict[str, str]], budget: int) -> list[dict[str, str]]:
    out = unique_rows(base)
    keys = {frame_key(row) for row in out}
    for row in donor:
        if frame_key(row) in keys:
            continue
        out.append(row)
        keys.add(frame_key(row))
        if len(out) >= budget:
            break
    return out[:budget]


def tail_replace(
    base: list[dict[str, str]],
    donor: list[dict[str, str]],
    replace_count: int,
    budget: int,
) -> list[dict[str, str]]:
    keep = max(0, budget - replace_count)
    return append_missing(base[:keep], donor, budget)


def interleave(a: list[dict[str, str]], b: list[dict[str, str]], budget: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for idx in range(max(len(a), len(b))):
        if idx < len(a):
            rows.append(a[idx])
        if idx < len(b):
            rows.append(b[idx])
    return unique_rows(rows)[:budget]


def reciprocal_rank_fusion(
    method_rows: list[tuple[list[dict[str, str]], float]],
    budget: int,
    k: float = 60.0,
) -> list[dict[str, str]]:
    scores: dict[tuple[str, int], float] = {}
    meta: dict[tuple[str, int], dict[str, str]] = {}
    for rows, weight in method_rows:
        for rank, row in enumerate(rows, start=1):
            key = frame_key(row)
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
            meta.setdefault(key, row)
    keys = sorted(scores, key=lambda key: (-scores[key], key[0], key[1]))
    return [meta[key] for key in keys[:budget]]


def single_swaps(
    base: list[dict[str, str]],
    donor: list[dict[str, str]],
    budget: int,
    max_swaps: int,
) -> dict[str, list[dict[str, str]]]:
    base = base[:budget]
    donor_unique = [row for row in donor if frame_key(row) not in {frame_key(b) for b in base}]
    variants: dict[str, list[dict[str, str]]] = {}
    tail_positions = list(range(max(0, budget - max_swaps), budget))
    for idx, donor_row in enumerate(donor_unique[:max_swaps], start=1):
        replace_pos = tail_positions[min(idx - 1, len(tail_positions) - 1)]
        rows = list(base)
        rows[replace_pos] = donor_row
        variants[f"agqf_swap_nbv_{idx:02d}"] = unique_rows(rows)[:budget]
    return variants


def write_selected(path: Path, candidates: dict[str, list[dict[str, str]]]) -> None:
    fieldnames = ["method", "rank", "agent", "frame_id", "visible_voxels", "boundary_mass"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for method, rows in candidates.items():
            for rank, row in enumerate(rows, start=1):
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


def write_summary(path: Path, candidates: dict[str, list[dict[str, str]]], budget: int) -> None:
    lines = ["# Renderer Rerank Candidate Sets", ""]
    lines.append(f"Budget: {budget}")
    lines.append("")
    lines.append("| method | views | agent_1 | agent_2 | first views |")
    lines.append("| --- | ---: | ---: | ---: | --- |")
    for method, rows in candidates.items():
        a1 = sum(1 for row in rows if row["agent"] == "agent_1")
        a2 = sum(1 for row in rows if row["agent"] == "agent_2")
        first = " ".join(f"{row['agent'].replace('agent_', 'A')}:{row['frame_id']}" for row in rows[:8])
        lines.append(f"| {method} | {len(rows)} | {a1} | {a2} | {first} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    source = read_selected(args.source_run_dir / "selected_views.csv")
    budget = args.budget
    replace_counts = args.replace_counts
    if replace_counts is None:
        replace_counts = [2, 4, 6, 8] if budget <= 16 else [4, 8, 12, 16]

    required = ["coverage", "nbv_info_gain", "quality_field", "adaptive_quality_field"]
    missing = [name for name in required if name not in source]
    if missing:
        raise KeyError(f"Missing source methods in selected_views.csv: {missing}")

    coverage = source["coverage"][:budget]
    nbv = source["nbv_info_gain"][:budget]
    gqf = source["quality_field"][:budget]
    agqf = source["adaptive_quality_field"][:budget]

    candidates: dict[str, list[dict[str, str]]] = {
        "coverage": coverage,
        "nbv_info_gain": nbv,
        "quality_field": gqf,
        "adaptive_quality_field": agqf,
        "interleave_agqf_nbv": interleave(agqf, nbv, budget),
        "interleave_agqf_coverage": interleave(agqf, coverage, budget),
        "rrf_agqf_nbv": reciprocal_rank_fusion([(agqf, 1.0), (nbv, 1.0)], budget),
        "rrf_agqf_nbv_coverage": reciprocal_rank_fusion([(agqf, 1.0), (nbv, 0.8), (coverage, 0.5)], budget),
    }

    for count in replace_counts:
        if 0 < count < budget:
            candidates[f"agqf_tail_nbv_{count:02d}"] = tail_replace(agqf, nbv, count, budget)
            candidates[f"agqf_tail_coverage_{count:02d}"] = tail_replace(agqf, coverage, count, budget)
            candidates[f"nbv_tail_agqf_{count:02d}"] = tail_replace(nbv, agqf, count, budget)

    candidates.update(single_swaps(agqf, nbv, budget, args.max_single_swaps))

    args.output_run_dir.mkdir(parents=True, exist_ok=True)
    write_selected(args.output_run_dir / "selected_views.csv", candidates)
    write_summary(args.output_run_dir / "summary.md", candidates, budget)
    (args.output_run_dir / "methods.txt").write_text("\n".join(candidates) + "\n", encoding="utf-8")
    print(f"Wrote {args.output_run_dir / 'selected_views.csv'}")
    print(f"Wrote {args.output_run_dir / 'methods.txt'}")


if __name__ == "__main__":
    main()
