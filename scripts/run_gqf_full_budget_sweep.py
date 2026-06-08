"""Run full-budget GQF view-selection sweeps."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def run_command(command: list[str], cwd: Path) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--scenes", nargs="+", default=["room0", "room1"])
    parser.add_argument("--budgets", nargs="+", type=int, default=[4, 8, 12, 16, 24, 32])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "random",
            "uniform_trajectory",
            "coverage",
            "nbv_info_gain",
            "pop_gs_proxy",
            "agqf_oed",
            "distance_spread",
            "boundary",
            "quality_field",
            "adaptive_quality_field",
            "repairable_adaptive_quality_field",
        ],
    )
    parser.add_argument("--initial-agent", default="agent_0")
    parser.add_argument("--candidate-agents", nargs="+", default=["agent_1", "agent_2"])
    parser.add_argument("--initial-stride", type=int, default=20)
    parser.add_argument("--candidate-stride", type=int, default=10)
    parser.add_argument("--voxel-size", type=float, default=0.08)
    parser.add_argument("--max-depth", type=float, default=5.0)
    parser.add_argument("--sample-step", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    runner = repo / "scripts" / "run_gqf_view_selection.py"
    aggregator = repo / "scripts" / "aggregate_gqf_results.py"
    args.output_root.mkdir(parents=True, exist_ok=True)

    for scene_name in args.scenes:
        scene = args.data_root / scene_name
        for budget in args.budgets:
            output = args.output_root / f"{scene_name}_K{budget}_full_s16"
            metrics_path = output / "metrics.json"
            if metrics_path.exists() and not args.overwrite:
                print(f"skip existing {metrics_path}", flush=True)
                continue
            if output.exists() and args.overwrite:
                shutil.rmtree(output)
            command = [
                sys.executable,
                str(runner),
                "--scene",
                str(scene),
                "--output",
                str(output),
                "--initial-agent",
                args.initial_agent,
                "--candidate-agents",
                *args.candidate_agents,
                "--initial-stride",
                str(args.initial_stride),
                "--candidate-stride",
                str(args.candidate_stride),
                "--budget",
                str(budget),
                "--voxel-size",
                str(args.voxel_size),
                "--max-depth",
                str(args.max_depth),
                "--sample-step",
                str(args.sample_step),
                "--methods",
                *args.methods,
                "--seed",
                str(args.seed),
            ]
            run_command(command, repo)

    aggregate_csv = args.output_root.parent / f"{args.output_root.name}_aggregate.csv"
    aggregate_md = args.output_root.parent / f"{args.output_root.name}_aggregate.md"
    run_command(
        [
            sys.executable,
            str(aggregator),
            "--input-root",
            str(args.output_root),
            "--output-csv",
            str(aggregate_csv),
            "--output-md",
            str(aggregate_md),
        ],
        repo,
    )


if __name__ == "__main__":
    main()
