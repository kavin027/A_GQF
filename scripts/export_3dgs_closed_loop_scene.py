"""Export small closed-loop Gaussian reconstruction splits.

The exported format is intentionally simple and self-contained:

split/
  images/*.jpg
  depths/*.png
  transforms_train.json
  transforms_test.json
  init_points.ply
  manifest.json

Each split can be consumed by train_gsplat_closed_loop.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_gqf_heldout_geometry import load_frame_ids, load_frames_offset  # noqa: E402
from run_gqf_view_selection import FrameRef, load_frames  # noqa: E402


METHOD_ALIASES = {
    "initial": None,
    "uniform_trajectory": "uniform_trajectory",
    "coverage": "coverage",
    "nbv_info_gain": "nbv_info_gain",
    "pop_gs_proxy": "pop_gs_proxy",
    "agqf_oed": "agqf_oed",
    "static_gqf": "quality_field",
    "agqf": "adaptive_quality_field",
    "repairable_agqf": "repairable_adaptive_quality_field",
    "soft_repairable_agqf": "soft_repairable_adaptive_quality_field",
    "cause_aware_agqf": "cause_aware_adaptive_quality_field",
    "repairable_adaptive_quality_field": "repairable_adaptive_quality_field",
    "soft_repairable_adaptive_quality_field": "soft_repairable_adaptive_quality_field",
    "cause_aware_adaptive_quality_field": "cause_aware_adaptive_quality_field",
}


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
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "initial",
            "uniform_trajectory",
            "coverage",
            "nbv_info_gain",
            "pop_gs_proxy",
            "agqf_oed",
            "static_gqf",
            "agqf",
        ],
    )
    parser.add_argument("--initial-agent", default="agent_0")
    parser.add_argument("--candidate-agents", nargs="+", default=["agent_1", "agent_2"])
    parser.add_argument("--initial-stride", type=int, default=20)
    parser.add_argument("--heldout-stride", type=int, default=20)
    parser.add_argument("--heldout-offset", type=int, default=5)
    parser.add_argument("--max-test-views", type=int, default=24)
    parser.add_argument("--image-scale", type=float, default=0.5)
    parser.add_argument("--fx", type=float, default=280.0)
    parser.add_argument("--fy", type=float, default=280.0)
    parser.add_argument("--cx", type=float, default=255.5)
    parser.add_argument("--cy", type=float, default=255.5)
    parser.add_argument("--depth-scale", type=float, default=6553.5)
    parser.add_argument("--max-depth", type=float, default=5.0)
    parser.add_argument("--point-sample-step", type=int, default=8)
    parser.add_argument("--max-init-points", type=int, default=120000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_selected_frames(run_dir: Path, scene: Path) -> dict[str, list[FrameRef]]:
    selected: dict[str, dict[str, list[int]]] = {}
    with (run_dir / "selected_views.csv").open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            selected.setdefault(row["method"], {}).setdefault(row["agent"], []).append(int(row["frame_id"]))

    result: dict[str, list[FrameRef]] = {}
    for method, by_agent in selected.items():
        frames: list[FrameRef] = []
        for agent, ids in by_agent.items():
            frames.extend(load_frame_ids(scene, agent, ids))
        frames.sort(key=lambda x: (x.agent, x.frame_id))
        result[method] = frames
    return result


def frame_key(frame: FrameRef) -> tuple[str, int]:
    return frame.agent, frame.frame_id


def exported_name(frame: FrameRef) -> str:
    agent = frame.agent.replace("agent_", "A").replace(".", "self")
    return f"{agent}_{frame.frame_id:06d}"


def copy_or_resize_image(src: Path, dst: Path, image_scale: float) -> tuple[int, int]:
    image = Image.open(src).convert("RGB")
    if image_scale != 1.0:
        width = max(1, int(round(image.width * image_scale)))
        height = max(1, int(round(image.height * image_scale)))
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    image.save(dst, quality=95)
    return image.width, image.height


def copy_depth(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def camera_dict(args: argparse.Namespace, width: int, height: int) -> dict[str, Any]:
    scale = args.image_scale
    return {
        "camera_model": "pinhole",
        "w": int(width),
        "h": int(height),
        "fl_x": float(args.fx * scale),
        "fl_y": float(args.fy * scale),
        "cx": float(args.cx * scale),
        "cy": float(args.cy * scale),
        "depth_scale": float(args.depth_scale),
        "max_depth": float(args.max_depth),
    }


def write_transforms(
    path: Path,
    frames: list[FrameRef],
    split_dir: Path,
    args: argparse.Namespace,
) -> None:
    exported_frames = []
    width = height = None
    for frame in frames:
        name = exported_name(frame)
        image_rel = Path("images") / f"{name}.jpg"
        depth_rel = Path("depths") / f"{name}.png"
        w, h = copy_or_resize_image(frame.rgb_path, split_dir / image_rel, args.image_scale)
        copy_depth(frame.depth_path, split_dir / depth_rel)
        width, height = w, h
        exported_frames.append(
            {
                "agent": frame.agent,
                "frame_id": int(frame.frame_id),
                "file_path": image_rel.as_posix(),
                "depth_path": depth_rel.as_posix(),
                "transform_matrix": frame.pose.tolist(),
            }
        )

    if width is None or height is None:
        raise ValueError(f"No frames to export for {path}")

    data = camera_dict(args, width, height)
    data["frames"] = exported_frames
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def collect_init_points(frames: list[FrameRef], args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    points = []
    colors = []
    for frame in frames:
        rgb = np.asarray(Image.open(frame.rgb_path).convert("RGB"))
        depth_raw = np.asarray(Image.open(frame.depth_path))
        depth = depth_raw.astype(np.float64) / float(args.depth_scale)
        h, w = depth.shape
        ys = np.arange(0, h, args.point_sample_step)
        xs = np.arange(0, w, args.point_sample_step)
        grid_x, grid_y = np.meshgrid(xs, ys)
        z = depth[grid_y, grid_x]
        valid = (z > 0.0) & (z < args.max_depth)
        if not np.any(valid):
            continue
        u = grid_x[valid].astype(np.float64)
        v = grid_y[valid].astype(np.float64)
        z_valid = z[valid]
        x = (u - args.cx) * z_valid / args.fx
        y = (v - args.cy) * z_valid / args.fy
        pts_cam = np.stack([x, y, z_valid, np.ones_like(z_valid)], axis=0)
        pts_world = (frame.pose @ pts_cam)[:3].T
        points.append(pts_world.astype(np.float32))
        colors.append(rgb[grid_y[valid], grid_x[valid]].astype(np.uint8))

    if not points:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

    pts = np.concatenate(points, axis=0)
    rgb = np.concatenate(colors, axis=0)
    if len(pts) > args.max_init_points:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(pts), size=args.max_init_points, replace=False)
        pts = pts[idx]
        rgb = rgb[idx]
    return pts, rgb


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for point, color in zip(points, colors):
            f.write(
                f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def make_heldout_frames(
    scene: Path,
    candidate_agents: list[str],
    stride: int,
    offset: int,
    excluded: set[tuple[str, int]],
    max_views: int,
    seed: int,
) -> list[FrameRef]:
    frames: list[FrameRef] = []
    for agent in candidate_agents:
        frames.extend(
            frame
            for frame in load_frames_offset(scene, agent, stride, offset)
            if frame_key(frame) not in excluded
        )
    frames.sort(key=lambda x: (x.agent, x.frame_id))
    if len(frames) > max_views:
        rng = random.Random(seed)
        frames = sorted(rng.sample(frames, max_views), key=lambda x: (x.agent, x.frame_id))
    return frames


def export_split(
    split_name: str,
    train_frames: list[FrameRef],
    test_frames: list[FrameRef],
    split_dir: Path,
    args: argparse.Namespace,
) -> None:
    if split_dir.exists() and args.overwrite:
        shutil.rmtree(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    write_transforms(split_dir / "transforms_train.json", train_frames, split_dir, args)
    write_transforms(split_dir / "transforms_test.json", test_frames, split_dir, args)
    points, colors = collect_init_points(train_frames, args)
    write_ply(split_dir / "init_points.ply", points, colors)

    manifest = {
        "split": split_name,
        "train_frames": [{"agent": f.agent, "frame_id": f.frame_id} for f in train_frames],
        "test_frames": [{"agent": f.agent, "frame_id": f.frame_id} for f in test_frames],
        "train_count": len(train_frames),
        "test_count": len(test_frames),
        "init_points": int(len(points)),
        "image_scale": float(args.image_scale),
        "point_sample_step": int(args.point_sample_step),
    }
    (split_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    scene = args.data_root / args.scene_name
    args.output_root.mkdir(parents=True, exist_ok=True)

    initial_frames = load_frames(scene, args.initial_agent, args.initial_stride)
    selected = load_selected_frames(args.run_dir, scene)
    selected_all = {frame_key(f) for frames in selected.values() for f in frames}
    excluded_for_test = {frame_key(f) for f in initial_frames} | selected_all
    test_frames = make_heldout_frames(
        scene,
        args.candidate_agents,
        args.heldout_stride,
        args.heldout_offset,
        excluded_for_test,
        args.max_test_views,
        args.seed,
    )

    summary = {}
    for split_name in args.methods:
        method = METHOD_ALIASES.get(split_name, split_name)
        train_frames = list(initial_frames)
        if method is not None:
            if method not in selected:
                raise KeyError(f"Method {method} not found in {args.run_dir / 'selected_views.csv'}")
            train_frames.extend(selected[method])
        train_frames = sorted(train_frames, key=lambda x: (x.agent, x.frame_id))
        split_dir = args.output_root / split_name
        export_split(split_name, train_frames, test_frames, split_dir, args)
        summary[split_name] = {
            "train_count": len(train_frames),
            "test_count": len(test_frames),
            "path": str(split_dir),
        }
        print(f"Exported {split_name}: {len(train_frames)} train, {len(test_frames)} test -> {split_dir}")

    (args.output_root / "export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
