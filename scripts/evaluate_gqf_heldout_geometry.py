"""Held-out geometry validation for GQF view-selection runs.

The planner optimizes an internal quality proxy. This script evaluates selected
views against RGB-D frames that were not used for planning: held-out depth
samples are projected to world space, voxelized, and checked against the map
built from the initial capture plus selected views.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_gqf_view_selection import (  # noqa: E402
    FrameRef,
    VoxelStats,
    build_stats,
    frame_samples,
    load_frames,
    load_poses,
)


NEIGHBOR_OFFSETS = [
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
]


def load_frame_ids(scene: Path, agent: str, frame_ids: list[int]) -> list[FrameRef]:
    agent_dir = scene if agent in {".", "self", ""} else scene / agent
    results = agent_dir / "results"
    poses = load_poses(agent_dir / "traj.txt")
    rgb_paths = sorted(results.glob("frame*.jpg"))
    depth_paths = sorted(results.glob("depth*.png"))
    rgb_by_id = {_frame_id_from_path(path): path for path in rgb_paths}
    depth_by_id = {_frame_id_from_path(path): path for path in depth_paths}
    frames = []
    for frame_id in frame_ids:
        if frame_id >= len(poses):
            continue
        rgb_path = rgb_by_id.get(frame_id) if rgb_by_id else (
            rgb_paths[frame_id] if frame_id < len(rgb_paths) else None
        )
        depth_path = depth_by_id.get(frame_id) if depth_by_id else (
            depth_paths[frame_id] if frame_id < len(depth_paths) else None
        )
        if rgb_path is None or depth_path is None:
            continue
        frames.append(
            FrameRef(
                agent=agent,
                frame_id=frame_id,
                rgb_path=rgb_path,
                depth_path=depth_path,
                pose=poses[frame_id],
            )
        )
    return frames


def _frame_id_from_path(path: Path) -> int:
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    return int(digits) if digits else -1


def load_frames_offset(scene: Path, agent: str, stride: int, offset: int) -> list[FrameRef]:
    agent_dir = scene if agent in {".", "self", ""} else scene / agent
    results = agent_dir / "results"
    poses = load_poses(agent_dir / "traj.txt")
    rgb_paths = sorted(results.glob("frame*.jpg"))
    depth_paths = sorted(results.glob("depth*.png"))
    if rgb_paths and depth_paths:
        n = len(poses)
    else:
        n = min(len(poses), len(rgb_paths), len(depth_paths))
    ids = list(range(offset, n, stride))
    return load_frame_ids(scene, agent, ids)


def args_from_params(params: dict[str, Any], sample_step: int | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        fx=float(params.get("fx", 280.0)),
        fy=float(params.get("fy", 280.0)),
        cx=float(params.get("cx", 255.5)),
        cy=float(params.get("cy", 255.5)),
        depth_scale=float(params.get("depth_scale", 6553.5)),
        voxel_size=float(params.get("voxel_size", 0.08)),
        max_depth=float(params.get("max_depth", 5.0)),
        sample_step=int(sample_step if sample_step is not None else params.get("sample_step", 16)),
        tau_view=float(params.get("tau_view", 8.0)),
        sigma_depth=float(params.get("sigma_depth", 0.01)),
        sigma_color=float(params.get("sigma_color", 0.02)),
        quality_view_weight=float(params.get("quality_view_weight", 0.25)),
        quality_angle_weight=float(params.get("quality_angle_weight", 0.25)),
        quality_depth_weight=float(params.get("quality_depth_weight", 0.20)),
        quality_color_weight=float(params.get("quality_color_weight", 0.15)),
        quality_boundary_weight=float(params.get("quality_boundary_weight", 0.15)),
    )


def selected_frames_by_method(run_dir: Path, scene: Path) -> dict[str, list[FrameRef]]:
    path = run_dir / "selected_views.csv"
    grouped: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            grouped[row["method"]][row["agent"]].append(int(row["frame_id"]))

    result: dict[str, list[FrameRef]] = {}
    for method, agents in grouped.items():
        frames: list[FrameRef] = []
        for agent, ids in agents.items():
            frames.extend(load_frame_ids(scene, agent, ids))
        result[method] = frames
    return result


def scene_from_metrics(data_root: Path, metrics_scene: str) -> Path:
    scene_name = Path(metrics_scene).name
    return data_root / scene_name


def collect_heldout_samples(
    scene: Path,
    agents: list[str],
    stride: int,
    offset: int,
    sample_args: SimpleNamespace,
    excluded: set[tuple[str, int]],
) -> tuple[list[tuple[tuple[int, int, int], np.ndarray, float]], int]:
    samples: list[tuple[tuple[int, int, int], np.ndarray, float]] = []
    frame_count = 0
    for agent in agents:
        frames = [
            frame
            for frame in load_frames_offset(scene, agent, stride, offset)
            if (frame.agent, frame.frame_id) not in excluded
        ]
        frame_count += len(frames)
        for frame in frames:
            frame_samples_list, _ = frame_samples(
                frame,
                sample_args.fx,
                sample_args.fy,
                sample_args.cx,
                sample_args.cy,
                sample_args.depth_scale,
                sample_args.voxel_size,
                sample_args.max_depth,
                sample_args.sample_step,
            )
            for key, color, _depth, _view_dir, boundary in frame_samples_list:
                samples.append((key, color.astype(np.float64) / 255.0, float(boundary)))
    return samples, frame_count


def has_neighbor(key: tuple[int, int, int], keys: set[tuple[int, int, int]]) -> bool:
    x, y, z = key
    return any((x + dx, y + dy, z + dz) in keys for dx, dy, dz in NEIGHBOR_OFFSETS)


def mean_color(stats: VoxelStats) -> np.ndarray:
    return stats.color_sum / max(stats.count, 1)


def coverage_stats(
    stats: dict[tuple[int, int, int], VoxelStats],
    samples: list[tuple[tuple[int, int, int], np.ndarray, float]],
) -> dict[str, float]:
    keys = set(stats.keys())
    exact_hits = 0
    neighbor_hits = 0
    boundary_total = 0.0
    exact_boundary = 0.0
    neighbor_boundary = 0.0
    rgb_l1 = []
    rgb_mse = []

    for key, color, boundary in samples:
        boundary_total += boundary
        exact = key in keys
        neighbor = exact or has_neighbor(key, keys)
        if exact:
            exact_hits += 1
            exact_boundary += boundary
            diff = mean_color(stats[key]) - color
            rgb_l1.append(float(np.mean(np.abs(diff))))
            rgb_mse.append(float(np.mean(diff * diff)))
        if neighbor:
            neighbor_hits += 1
            neighbor_boundary += boundary

    n = len(samples)
    mse = float(np.mean(rgb_mse)) if rgb_mse else 0.0
    psnr = -10.0 * math.log10(max(mse, 1e-12)) if rgb_mse else 0.0
    return {
        "exact_hits": exact_hits,
        "neighbor_hits": neighbor_hits,
        "exact_recall": exact_hits / n if n else 0.0,
        "neighbor_recall": neighbor_hits / n if n else 0.0,
        "boundary_exact_recall": exact_boundary / boundary_total if boundary_total > 0 else 0.0,
        "boundary_neighbor_recall": neighbor_boundary / boundary_total if boundary_total > 0 else 0.0,
        "exact_rgb_l1": float(np.mean(rgb_l1)) if rgb_l1 else 0.0,
        "exact_rgb_psnr": psnr,
    }


def evaluate_method(
    initial_stats: dict[tuple[int, int, int], VoxelStats],
    method_stats: dict[tuple[int, int, int], VoxelStats],
    samples: list[tuple[tuple[int, int, int], np.ndarray, float]],
) -> dict[str, float]:
    initial = coverage_stats(initial_stats, samples)
    method = coverage_stats(method_stats, samples)
    initial_keys = set(initial_stats.keys())
    method_keys = set(method_stats.keys())

    new_region_total = 0
    new_region_hits = 0
    for key, _color, _boundary in samples:
        if has_neighbor(key, initial_keys):
            continue
        new_region_total += 1
        if has_neighbor(key, method_keys):
            new_region_hits += 1

    return {
        "heldout_exact_recall": method["exact_recall"],
        "heldout_neighbor_recall": method["neighbor_recall"],
        "heldout_boundary_neighbor_recall": method["boundary_neighbor_recall"],
        "heldout_exact_rgb_l1": method["exact_rgb_l1"],
        "heldout_exact_rgb_psnr": method["exact_rgb_psnr"],
        "initial_exact_recall": initial["exact_recall"],
        "initial_neighbor_recall": initial["neighbor_recall"],
        "initial_boundary_neighbor_recall": initial["boundary_neighbor_recall"],
        "heldout_exact_recall_gain": method["exact_recall"] - initial["exact_recall"],
        "heldout_neighbor_recall_gain": method["neighbor_recall"] - initial["neighbor_recall"],
        "heldout_boundary_neighbor_recall_gain": (
            method["boundary_neighbor_recall"] - initial["boundary_neighbor_recall"]
        ),
        "heldout_new_region_samples": new_region_total,
        "heldout_new_region_neighbor_hits": new_region_hits,
        "heldout_new_region_neighbor_recall": (
            new_region_hits / new_region_total if new_region_total else 0.0
        ),
    }


def fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Held-Out Geometry Validation", ""]
    lines.append(f"Rows: {len(rows)}")
    lines.append("")
    lines.append(
        "| Run | Scene | K | Method | Config | Neighbor Recall | Recall Gain | "
        "Boundary Gain | New-Region Recall | RGB L1 |"
    )
    lines.append("|---|---|---:|---|---|---:|---:|---:|---:|---:|")
    for row in rows:
        lines.append(
            "| "
            f"{row['run']} | {row['scene']} | {row['budget']} | {row['method']} | "
            f"{row['config']} | {fmt(row['heldout_neighbor_recall'])} | "
            f"{fmt(row['heldout_neighbor_recall_gain'])} | "
            f"{fmt(row['heldout_boundary_neighbor_recall_gain'])} | "
            f"{fmt(row['heldout_new_region_neighbor_recall'])} | "
            f"{fmt(row['heldout_exact_rgb_l1'])} |"
        )

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["config"])].append(row)

    lines.append("")
    lines.append("## Averages")
    lines.append("")
    lines.append(
        "| Method | Config | Runs | Neighbor Recall | Recall Gain | Boundary Gain | New-Region Recall | RGB L1 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for (method, config), group in sorted(grouped.items()):
        def avg(field: str) -> float:
            return sum(float(row[field]) for row in group) / len(group)

        lines.append(
            "| "
            f"{method} | {config} | {len(group)} | "
            f"{fmt(avg('heldout_neighbor_recall'))} | "
            f"{fmt(avg('heldout_neighbor_recall_gain'))} | "
            f"{fmt(avg('heldout_boundary_neighbor_recall_gain'))} | "
            f"{fmt(avg('heldout_new_region_neighbor_recall'))} | "
            f"{fmt(avg('heldout_exact_rgb_l1'))} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def config_from_run(run: str) -> str:
    parts = Path(run).parts
    if len(parts) >= 3:
        return parts[-1]
    return "default"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--initial-stride", type=int, default=20)
    parser.add_argument("--heldout-agents", nargs="+", default=["agent_1", "agent_2"])
    parser.add_argument("--heldout-stride", type=int, default=20)
    parser.add_argument("--heldout-offset", type=int, default=5)
    parser.add_argument("--heldout-sample-step", type=int, default=None)
    args = parser.parse_args()

    method_filter = set(args.methods) if args.methods else None
    rows: list[dict[str, Any]] = []
    heldout_cache: dict[str, tuple[list[tuple[tuple[int, int, int], np.ndarray, float]], int]] = {}
    initial_cache: dict[str, tuple[list[FrameRef], dict[tuple[int, int, int], VoxelStats]]] = {}

    for metrics_path in sorted(args.input_root.rglob("metrics.json")):
        run_dir = metrics_path.parent
        run = str(run_dir.relative_to(args.input_root))
        with metrics_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        scene = scene_from_metrics(args.data_root, data["scene"])
        scene_name = scene.name
        params = data.get("parameters", {})
        map_args = args_from_params(params)
        heldout_args = args_from_params(params, args.heldout_sample_step)

        if scene_name not in initial_cache:
            initial_frames = load_frames(scene, data.get("initial_agent", "agent_0"), args.initial_stride)
            initial_stats, _ = build_stats(initial_frames, map_args)
            initial_cache[scene_name] = (initial_frames, initial_stats)
        else:
            initial_frames, initial_stats = initial_cache[scene_name]

        if scene_name not in heldout_cache:
            excluded = {(frame.agent, frame.frame_id) for frame in initial_frames}
            samples, frame_count = collect_heldout_samples(
                scene,
                args.heldout_agents,
                args.heldout_stride,
                args.heldout_offset,
                heldout_args,
                excluded,
            )
            heldout_cache[scene_name] = (samples, frame_count)
        else:
            samples, frame_count = heldout_cache[scene_name]

        selected_by_method = selected_frames_by_method(run_dir, scene)
        for method, selected_frames in selected_by_method.items():
            if method_filter is not None and method not in method_filter:
                continue
            method_stats, _ = build_stats(initial_frames + selected_frames, map_args)
            eval_metrics = evaluate_method(initial_stats, method_stats, samples)
            method_metrics = data.get("methods", {}).get(method, {})
            row: dict[str, Any] = {
                "run": run,
                "scene": scene_name,
                "budget": data.get("budget"),
                "method": method,
                "config": config_from_run(run),
                "selected_count": len(selected_frames),
                "map_voxels": len(method_stats),
                "initial_voxels": len(initial_stats),
                "heldout_frames": frame_count,
                "heldout_samples": len(samples),
                "new_voxels": method_metrics.get("new_voxels"),
                "planning_utility_proxy": method_metrics.get("planning_utility_proxy"),
                "revisited_low_quality_region_quality_gain": method_metrics.get(
                    "revisited_low_quality_region_quality_gain"
                ),
                "mean_pairwise_redundancy": method_metrics.get("mean_pairwise_redundancy"),
                **eval_metrics,
            }
            rows.append(row)
            print(
                f"{run} {method}: neighbor={row['heldout_neighbor_recall']:.4f} "
                f"gain={row['heldout_neighbor_recall_gain']:.4f}",
                flush=True,
            )

    write_csv(args.output_csv, rows)
    write_markdown(args.output_md, rows)
    print(f"Wrote {len(rows)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
