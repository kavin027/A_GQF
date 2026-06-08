"""Run A-GQF ablation sweeps.

This orchestrates repeated calls to ``run_gqf_view_selection.py`` and writes
aggregate CSV/Markdown files after the sweep finishes.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


ABLATIONS = {
    "full": [],
    "no_low_quality": [
        "--qf-low-quality-weight",
        "0",
        "--adaptive-repair-gain",
        "0",
    ],
    "no_boundary": [
        "--qf-boundary-weight",
        "0",
    ],
    "no_angle": [
        "--qf-angle-weight",
        "0",
    ],
    "no_redundancy": [
        "--qf-redundancy-weight",
        "0",
        "--adaptive-redundancy-gain",
        "0",
    ],
    "no_adaptive": [
        "--adaptive-coverage-gain",
        "0",
        "--adaptive-repair-gain",
        "0",
        "--adaptive-redundancy-gain",
        "0",
    ],
}


def run_command(command: list[str], cwd: Path) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--scenes", nargs="+", default=["room0", "room1"])
    parser.add_argument("--budgets", nargs="+", type=int, default=[8, 16])
    parser.add_argument("--configs", nargs="+", default=list(ABLATIONS.keys()))
    parser.add_argument("--methods", nargs="+", default=["quality_field", "adaptive_quality_field"])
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
    summarizer = repo / "scripts" / "summarize_gqf_ablation.py"
    args.output_root.mkdir(parents=True, exist_ok=True)

    unknown = [name for name in args.configs if name not in ABLATIONS]
    if unknown:
        raise ValueError(f"Unknown ablation configs: {unknown}")

    for scene_name in args.scenes:
        scene = args.data_root / scene_name
        for budget in args.budgets:
            for config_name in args.configs:
                output = args.output_root / scene_name / f"k{budget:02d}" / config_name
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
                    *ABLATIONS[config_name],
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

    if summarizer.exists():
        run_command(
            [
                sys.executable,
                str(summarizer),
                "--input-csv",
                str(aggregate_csv),
                "--output-csv",
                str(args.output_root.parent / f"{args.output_root.name}_summary.csv"),
                "--output-md",
                str(args.output_root.parent / f"{args.output_root.name}_summary.md"),
            ],
            repo,
        )


if __name__ == "__main__":
    main()
