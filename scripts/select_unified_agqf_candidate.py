"""Select the final unified A-GQF candidate from validation calibration."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--portfolio-run-dir", required=True, type=Path)
    parser.add_argument("--calibration-summary", required=True, type=Path)
    parser.add_argument("--output-run-dir", required=True, type=Path)
    parser.add_argument("--output-method", default="unified_agqf")
    parser.add_argument("--fallback-method", default="adaptive_quality_field")
    parser.add_argument("--budget", type=int, default=0)
    parser.add_argument("--degenerate-min-budget", type=int, default=16)
    parser.add_argument("--degenerate-lpips-margin", type=float, default=0.002)
    parser.add_argument("--degenerate-score-margin", type=float, default=0.001)
    parser.add_argument("--lpips-margin", type=float, default=0.006)
    parser.add_argument("--score-margin", type=float, default=0.004)
    parser.add_argument("--max-psnr-drop", type=float, default=0.25)
    parser.add_argument("--max-ssim-drop", type=float, default=0.003)
    parser.add_argument("--ssim-weight", type=float, default=0.20)
    parser.add_argument("--psnr-weight", type=float, default=0.002)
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


def read_metrics(path: Path) -> dict[str, dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {
        row["method"]: {
            "psnr": float(row["psnr"]),
            "ssim": float(row["ssim"]),
            "lpips": float(row["lpips"]),
        }
        for row in rows
    }


def calibration_score(metrics: dict[str, float], ssim_weight: float, psnr_weight: float) -> float:
    return metrics["lpips"] + ssim_weight * (1.0 - metrics["ssim"]) - psnr_weight * metrics["psnr"]


def write_selected(path: Path, method: str, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["method", "rank", "agent", "frame_id", "visible_voxels", "boundary_mass"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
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


def selected_keys(rows: list[dict[str, str]]) -> set[tuple[str, int]]:
    return {(row["agent"], int(row["frame_id"])) for row in rows}


def main() -> None:
    args = parse_args()
    selected = read_selected(args.portfolio_run_dir / "selected_views.csv")
    metrics = read_metrics(args.calibration_summary)
    if args.fallback_method not in selected:
        raise KeyError(f"Missing fallback method in portfolio: {args.fallback_method}")
    if args.fallback_method not in metrics:
        raise KeyError(f"Missing fallback method in calibration metrics: {args.fallback_method}")

    fallback_metrics = metrics[args.fallback_method]
    fallback_score = calibration_score(fallback_metrics, args.ssim_weight, args.psnr_weight)
    degenerate_quality_ranking = False
    if "quality_field" in selected and "adaptive_quality_field" in selected:
        degenerate_quality_ranking = (
            selected_keys(selected["quality_field"])
            == selected_keys(selected["adaptive_quality_field"])
        )
    allow_degenerate_swap = (
        degenerate_quality_ranking
        and args.budget >= args.degenerate_min_budget
    )

    candidates: list[dict[str, object]] = []
    for method, values in metrics.items():
        if method not in selected:
            continue
        score = calibration_score(values, args.ssim_weight, args.psnr_weight)
        psnr_drop = fallback_metrics["psnr"] - values["psnr"]
        ssim_drop = fallback_metrics["ssim"] - values["ssim"]
        lpips_gain = fallback_metrics["lpips"] - values["lpips"]
        score_gain = fallback_score - score
        normal_accept = (
            method != args.fallback_method
            and lpips_gain >= args.lpips_margin
            and score_gain >= args.score_margin
            and psnr_drop <= args.max_psnr_drop
            and ssim_drop <= args.max_ssim_drop
        )
        degenerate_swap_accept = (
            allow_degenerate_swap
            and method.startswith("agqf_swap_")
            and lpips_gain >= args.degenerate_lpips_margin
            and score_gain >= args.degenerate_score_margin
            and psnr_drop <= args.max_psnr_drop
            and ssim_drop <= args.max_ssim_drop
        )
        accepted = normal_accept or degenerate_swap_accept
        candidates.append(
            {
                "method": method,
                "score": score,
                "score_gain": score_gain,
                "lpips_gain": lpips_gain,
                "psnr_drop": psnr_drop,
                "ssim_drop": ssim_drop,
                "accepted": accepted,
                **values,
            }
        )

    accepted = [row for row in candidates if row["accepted"]]
    if accepted:
        accepted.sort(key=lambda row: (float(row["score"]), -float(row["lpips_gain"])))
        chosen = str(accepted[0]["method"])
        reason = "accepted_calibrated_candidate"
    else:
        chosen = args.fallback_method
        reason = "fallback_to_agqf"

    args.output_run_dir.mkdir(parents=True, exist_ok=True)
    write_selected(args.output_run_dir / "selected_views.csv", args.output_method, selected[chosen])
    (args.output_run_dir / "methods.txt").write_text(args.output_method + "\n", encoding="utf-8")
    report = {
        "chosen_method": chosen,
        "output_method": args.output_method,
        "reason": reason,
        "fallback_method": args.fallback_method,
        "fallback_score": fallback_score,
        "degenerate_quality_ranking": degenerate_quality_ranking,
        "allow_degenerate_swap": allow_degenerate_swap,
        "candidates": sorted(candidates, key=lambda row: float(row["score"])),
    }
    (args.output_run_dir / "selection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
