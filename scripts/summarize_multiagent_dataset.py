"""Summarize a multi-agent RGB-D dataset layout.

Expected agent layout:
  scene/
    agent_0/
      results/
        frame000000.jpg
        depth000000.png
      traj.txt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def image_info(path: Path) -> dict:
    with Image.open(path) as img:
        return {
            "path": str(path),
            "width": img.width,
            "height": img.height,
            "mode": img.mode,
        }


def count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        return sum(1 for line in f if line.strip())


def summarize_agent(agent_dir: Path) -> dict:
    results_dir = agent_dir / "results"
    rgb_files = sorted(results_dir.glob("frame*.jpg")) if results_dir.exists() else []
    depth_files = sorted(results_dir.glob("depth*.png")) if results_dir.exists() else []
    traj_path = agent_dir / "traj.txt"

    agent = {
        "agent": agent_dir.name,
        "path": str(agent_dir),
        "rgb_frames": len(rgb_files),
        "depth_frames": len(depth_files),
        "trajectory_rows": count_lines(traj_path) if traj_path.exists() else 0,
        "has_results_dir": results_dir.exists(),
        "has_traj": traj_path.exists(),
    }

    if rgb_files:
        agent["first_rgb"] = image_info(rgb_files[0])
    if depth_files:
        agent["first_depth"] = image_info(depth_files[0])

    agent["frame_count_consistent"] = (
        agent["rgb_frames"] == agent["depth_frames"] == agent["trajectory_rows"]
    )
    return agent


def summarize_scene(scene_dir: Path) -> dict:
    agent_dirs = sorted(
        p for p in scene_dir.iterdir() if p.is_dir() and p.name.startswith("agent_")
    )
    return {
        "scene": scene_dir.name,
        "path": str(scene_dir),
        "agents": [summarize_agent(p) for p in agent_dirs],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--json", action="store_true", help="Emit JSON only.")
    args = parser.parse_args()

    dataset_root = args.dataset_root
    if not dataset_root.exists():
        raise FileNotFoundError(dataset_root)

    scenes = sorted(
        p
        for p in dataset_root.iterdir()
        if p.is_dir() and any(c.is_dir() and c.name.startswith("agent_") for c in p.iterdir())
    )
    summary = {
        "dataset_root": str(dataset_root),
        "scene_count": len(scenes),
        "scenes": [summarize_scene(p) for p in scenes],
    }

    if args.json:
        print(json.dumps(summary, indent=2))
        return

    print(f"Dataset: {dataset_root}")
    print(f"Scenes: {len(scenes)}")
    for scene in summary["scenes"]:
        print(f"- {scene['scene']}: {len(scene['agents'])} agents")
        for agent in scene["agents"]:
            ok = "OK" if agent["frame_count_consistent"] else "MISMATCH"
            print(
                "  "
                f"{agent['agent']}: rgb={agent['rgb_frames']} "
                f"depth={agent['depth_frames']} traj={agent['trajectory_rows']} [{ok}]"
            )


if __name__ == "__main__":
    main()

