"""Export lightweight reproducibility metadata for the PG2026 A-GQF paper.

The raw RGB-D frames, exported training images, and 3DGS checkpoints are large.
This script copies only metadata that a reviewer needs to audit the experiment
protocol: selected views, fixed A-GQF-OED portfolios, validation-gate reports,
split manifests, metrics files, and aggregate summaries.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


SETTINGS = [
    ("room0", 8),
    ("room0", 16),
    ("room1", 8),
    ("room1", 16),
]


def copy_file(src: Path, dst: Path, copied: list[dict[str, str]]) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied.append({"source": src.as_posix(), "artifact": dst.as_posix()})


def copy_tree_files(src_root: Path, dst_root: Path, names: set[str], copied: list[dict[str, str]]) -> None:
    if not src_root.exists():
        return
    for src in sorted(src_root.rglob("*")):
        if src.is_file() and src.name in names:
            rel = src.relative_to(src_root)
            copy_file(src, dst_root / rel, copied)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("repro_artifacts"))
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    out = args.output.resolve()
    copied: list[dict[str, str]] = []

    for scene, budget in SETTINGS:
        tag = f"{scene}_K{budget}"

        selection = repo / "outputs" / "gqf" / "full_budget_sweep_with_uniform" / f"{tag}_full_s16"
        portfolio = repo / "outputs" / "gqf" / "unified_agqf_portfolio_table3" / tag
        selected = repo / "outputs" / "gqf" / "unified_agqf_selected_table3" / tag
        closed_loop_summary = repo / "outputs" / "gs_closed_loop" / f"table3_{tag}_3run_server"

        copy_file(selection / "selected_views.csv", out / "view_selection" / tag / "selected_views.csv", copied)
        copy_file(selection / "metrics.json", out / "view_selection" / tag / "metrics.json", copied)
        for name in ["selected_views.csv", "summary.md", "methods.txt"]:
            copy_file(portfolio / name, out / "agqf_oed_portfolio" / tag / name, copied)
        for name in ["selected_views.csv", "selection_report.json", "methods.txt"]:
            copy_file(selected / name, out / "agqf_oed_selected" / tag / name, copied)
        copy_file(
            closed_loop_summary / "closed_loop_summary_mean_std.csv",
            out / "closed_loop_3dgs" / tag / "closed_loop_summary_mean_std.csv",
            copied,
        )
        gs_root = repo / "outputs" / "gs_closed_loop"
        for closed_loop_run in sorted(gs_root.glob(f"{tag}*")):
            if not closed_loop_run.is_dir():
                continue
            copy_tree_files(
                closed_loop_run,
                out / "closed_loop_3dgs" / tag / closed_loop_run.name,
                {"closed_loop_summary.csv", "manifest.json", "metrics.json", "transforms_train.json", "transforms_test.json"},
                copied,
            )

    for rel in [
        Path("outputs/gs_closed_loop/table3_ablation/table3_ablation_summary.csv"),
        Path("outputs/gs_closed_loop/table3_ablation/table3_ablation_summary.md"),
        Path("outputs/gs_closed_loop/table5_quality_weights/table5_quality_weights_summary.csv"),
        Path("outputs/gs_closed_loop/table5_quality_weights/table5_quality_weights_summary.md"),
    ]:
        copy_file(repo / rel, out / rel.relative_to("outputs/gs_closed_loop"), copied)

    manifest = {
        "description": "Lightweight metadata for reproducing A-GQF paper tables and figures.",
        "settings": [{"scene": scene, "budget": budget} for scene, budget in SETTINGS],
        "copied_files": copied,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {out / 'MANIFEST.json'} with {len(copied)} files")


if __name__ == "__main__":
    main()
