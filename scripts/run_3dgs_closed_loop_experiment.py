"""Run the small closed-loop Gaussian reconstruction experiment end to end."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


SPLITS = [
    "initial",
    "uniform_trajectory",
    "coverage",
    "nbv_info_gain",
    "pop_gs_proxy",
    "agqf_oed",
    "static_gqf",
    "agqf",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/AriaMultiagent"))
    parser.add_argument("--scene-name", default="room0")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("results/gqf/full_budget_sweep/room0_K16_full_s16"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("outputs/gs_closed_loop/room0_K16"))
    parser.add_argument("--methods", nargs="+", default=SPLITS)
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-scale", type=float, default=0.5)
    parser.add_argument("--heldout-stride", type=int, default=20)
    parser.add_argument("--heldout-offset", type=int, default=5)
    parser.add_argument("--max-test-views", type=int, default=24)
    parser.add_argument("--max-init-points", type=int, default=120000)
    parser.add_argument("--overwrite-export", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run(cmd: list[str], dry_run: bool = False) -> None:
    print(" ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def export_cmd(args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable,
        "scripts/export_3dgs_closed_loop_scene.py",
        "--data-root",
        str(args.data_root),
        "--scene-name",
        args.scene_name,
        "--run-dir",
        str(args.run_dir),
        "--output-root",
        str(args.output_root),
        "--image-scale",
        str(args.image_scale),
        "--heldout-stride",
        str(args.heldout_stride),
        "--heldout-offset",
        str(args.heldout_offset),
        "--max-test-views",
        str(args.max_test_views),
        "--max-init-points",
        str(args.max_init_points),
        "--seed",
        str(args.seed),
    ]
    if args.overwrite_export:
        cmd.append("--overwrite")
    cmd.extend(["--methods", *args.methods])
    return cmd


def train_cmd(args: argparse.Namespace, split: str) -> list[str]:
    return [
        sys.executable,
        "scripts/train_gsplat_closed_loop.py",
        "--scene-dir",
        str(args.output_root / split),
        "--output-dir",
        str(args.output_root / split / "gsplat_run"),
        "--iterations",
        str(args.iterations),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
    ]


def collect_metrics(output_root: Path, methods: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for split in methods:
        metrics_path = output_root / split / "gsplat_run" / "metrics.json"
        if not metrics_path.exists():
            continue
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        summary = data["summary"]
        rows.append(
            {
                "method": split,
                "train_views": f"{summary.get('train_views', float('nan')):.0f}",
                "test_views": f"{summary.get('test_views', float('nan')):.0f}",
                "gaussians": f"{summary.get('gaussians', float('nan')):.0f}",
                "psnr": f"{summary.get('psnr', float('nan')):.4f}",
                "masked_psnr": f"{summary.get('masked_psnr', float('nan')):.4f}",
                "ssim": f"{summary.get('ssim', float('nan')):.4f}",
                "lpips": f"{summary.get('lpips', float('nan')):.4f}",
                "alpha_mean": f"{summary.get('alpha_mean', float('nan')):.4f}",
                "final_loss": f"{summary.get('final_loss', float('nan')):.6f}",
            }
        )
    return rows


def write_summary(output_root: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    csv_path = output_root / "closed_loop_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = output_root / "closed_loop_summary.md"
    headers = list(rows[0].keys())
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row[h] for h in headers) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


def main() -> None:
    args = parse_args()
    if not args.skip_export:
        run(export_cmd(args), args.dry_run)
    for split in args.methods:
        run(train_cmd(args, split), args.dry_run)
    if not args.dry_run:
        write_summary(args.output_root, collect_metrics(args.output_root, args.methods))


if __name__ == "__main__":
    main()
