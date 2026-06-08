"""Create the qualitative A-GQF repair-target figure for the PG2026 paper."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from PIL import Image

from run_gqf_view_selection import build_stats, load_frames, quality_map


ROOT = Path(__file__).resolve().parents[1]
SCENE_DIR = ROOT / "data" / "AriaMultiagent" / "room0"
RUN_DIR_CANDIDATES = [
    ROOT / "outputs" / "gqf" / "full_budget_sweep_with_nbv" / "room0_K16_full_s16",
    ROOT / "results" / "gqf" / "full_budget_sweep_with_nbv" / "room0_K16_full_s16",
]
FIG_DIR_CANDIDATES = [
    ROOT / "paper" / "pg2026_agqf" / "figures",
    ROOT / "paper" / "figures",
]

METHODS = {
    "coverage": {"label": "Coverage-only", "color": "#2670B8"},
    "nbv_info_gain": {"label": "NBV-IG", "color": "#6B7280"},
    "adaptive_quality_field": {"label": "A-GQF", "color": "#C23B65"},
}
BAR_METHODS = {
    "coverage": {"label": "coverage", "color": "#2670B8"},
    "nbv_info_gain": {"label": "NBV-IG", "color": "#6B7280"},
    "quality_field": {"label": "static GQF", "color": "#2C9C69"},
    "adaptive_quality_field": {"label": "A-GQF", "color": "#C23B65"},
}


def first_existing(candidates: list[Path], default: Path | None = None) -> Path:
    for path in candidates:
        if path.exists():
            return path
    return default if default is not None else candidates[0]


def make_args(metrics: dict[str, object]) -> argparse.Namespace:
    params = metrics["parameters"]
    weights = metrics["quality_field_weights"]
    nbv = metrics["nbv_info_gain_weights"]
    adaptive = metrics["adaptive_parameters"]
    return argparse.Namespace(
        fx=float(params["fx"]),
        fy=float(params["fy"]),
        cx=float(params["cx"]),
        cy=float(params["cy"]),
        depth_scale=float(params["depth_scale"]),
        voxel_size=float(params["voxel_size"]),
        max_depth=float(params["max_depth"]),
        sample_step=int(params["sample_step"]),
        tau_view=float(params["tau_view"]),
        sigma_depth=float(params["sigma_depth"]),
        sigma_color=float(params["sigma_color"]),
        quality_view_weight=float(params.get("quality_view_weight", 0.25)),
        quality_angle_weight=float(params.get("quality_angle_weight", 0.25)),
        quality_depth_weight=float(params.get("quality_depth_weight", 0.20)),
        quality_color_weight=float(params.get("quality_color_weight", 0.15)),
        quality_boundary_weight=float(params.get("quality_boundary_weight", 0.15)),
        qf_unseen_weight=float(weights["unseen"]),
        qf_low_quality_weight=float(weights["low_quality"]),
        qf_boundary_weight=float(weights["boundary"]),
        qf_angle_weight=float(weights["angle"]),
        qf_redundancy_weight=float(weights["redundancy"]),
        nbv_unseen_weight=float(nbv["unseen"]),
        nbv_known_uncertainty_weight=float(nbv["known_uncertainty"]),
        nbv_redundancy_weight=float(nbv["redundancy"]),
        adaptive_coverage_gain=float(adaptive["coverage_gain"]),
        adaptive_repair_gain=float(adaptive["repair_gain"]),
        adaptive_redundancy_gain=float(adaptive["redundancy_gain"]),
    )


def load_poses(agent: str) -> list[np.ndarray]:
    poses: list[np.ndarray] = []
    with (SCENE_DIR / agent / "traj.txt").open("r", encoding="utf-8") as f:
        for line in f:
            values = [float(x) for x in line.split()]
            if len(values) == 16:
                poses.append(np.array(values, dtype=np.float64).reshape(4, 4))
    return poses


def load_selected_views() -> dict[str, list[dict[str, object]]]:
    run_dir = first_existing(RUN_DIR_CANDIDATES)
    grouped: dict[str, list[dict[str, object]]] = {
        method: [] for method in set(METHODS) | set(BAR_METHODS)
    }
    with (run_dir / "selected_views.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            method = row["method"]
            if method in grouped:
                grouped[method].append(
                    {
                        "rank": int(row["rank"]),
                        "agent": row["agent"],
                        "frame_id": int(row["frame_id"]),
                    }
                )
    return grouped


def build_quality_and_footprints(
    metrics: dict[str, object],
) -> tuple[
    dict[tuple[int, int, int], dict[str, float]],
    dict[tuple[str, int], object],
    argparse.Namespace,
]:
    args = make_args(metrics)
    initial_frames = load_frames(SCENE_DIR, str(metrics["initial_agent"]), 50)
    candidate_frames = []
    for agent in metrics["candidate_agents"]:
        candidate_frames.extend(load_frames(SCENE_DIR, str(agent), 10))
    initial_ids = {(frame.agent, frame.frame_id) for frame in initial_frames}
    candidate_frames = [
        frame
        for frame in candidate_frames
        if (frame.agent, frame.frame_id) not in initial_ids
    ]
    initial_stats, _ = build_stats(initial_frames, args)
    initial_qmap = quality_map(initial_stats, args)
    _, candidate_footprints = build_stats(candidate_frames, args)
    footprint_by_id = {
        (footprint.frame.agent, footprint.frame.frame_id): footprint
        for footprint in candidate_footprints
    }
    return initial_qmap, footprint_by_id, args


def key_points(
    keys: set[tuple[int, int, int]],
    voxel_size: float,
) -> np.ndarray:
    if not keys:
        return np.zeros((0, 3), dtype=np.float64)
    arr = np.asarray(list(keys), dtype=np.float64)
    return (arr + 0.5) * voxel_size


def qmap_points(
    qmap: dict[tuple[int, int, int], dict[str, float]],
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    keys = set(qmap)
    pts = key_points(keys, voxel_size)
    q = np.asarray([qmap[key]["quality"] for key in keys], dtype=np.float64)
    return pts, q


def frame_image(agent: str, frame_id: int, size: tuple[int, int] = (220, 150)) -> Image.Image:
    image_path = SCENE_DIR / agent / "results" / f"frame{frame_id:06d}.jpg"
    image = Image.open(image_path).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (248, 248, 248))
    offset = ((size[0] - image.width) // 2, (size[1] - image.height) // 2)
    canvas.paste(image, offset)
    return canvas


def set_map_style(ax: plt.Axes, pts: np.ndarray) -> None:
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(float(pts[:, 0].min()) - 0.25, float(pts[:, 0].max()) + 0.25)
    ax.set_ylim(float(pts[:, 2].min()) - 0.25, float(pts[:, 2].max()) + 0.25)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#D8DEE8")
        spine.set_linewidth(0.8)


def plot_trajectories(ax: plt.Axes, poses_by_agent: dict[str, list[np.ndarray]]) -> None:
    for agent, poses in poses_by_agent.items():
        centers = np.array([pose[:3, 3] for pose in poses])
        if agent == "agent_0":
            ax.plot(centers[:, 0], centers[:, 2], color="#343A40", linewidth=1.0, alpha=0.9)
        else:
            ax.plot(centers[:, 0], centers[:, 2], color="#A0A7B2", linewidth=0.7, alpha=0.55)


def plot_selected_cameras(
    ax: plt.Axes,
    selected: list[dict[str, object]],
    poses_by_agent: dict[str, list[np.ndarray]],
    color: str,
) -> None:
    for item in selected:
        pose = poses_by_agent[str(item["agent"])][int(item["frame_id"])]
        center = pose[:3, 3]
        forward = pose[:3, 2]
        direction = np.array([forward[0], forward[2]], dtype=np.float64)
        norm = np.linalg.norm(direction)
        if norm > 1e-6:
            direction = direction / norm * 0.14
        ax.scatter(
            center[0],
            center[2],
            s=28,
            color=color,
            edgecolors="white",
            linewidths=0.5,
            zorder=7,
        )
        ax.arrow(
            center[0],
            center[2],
            direction[0],
            direction[1],
            color=color,
            width=0.005,
            head_width=0.055,
            length_includes_head=True,
            alpha=0.9,
            zorder=8,
        )


def hotspot_centers(
    pts: np.ndarray,
    q: np.ndarray,
    count: int = 4,
) -> list[tuple[float, float, float]]:
    low = q < 0.5
    weights = np.maximum(0.0, 0.5 - q[low])
    xy = pts[low][:, [0, 2]]
    hist, xedges, yedges = np.histogram2d(xy[:, 0], xy[:, 1], bins=(24, 20), weights=weights)
    centers: list[tuple[float, float, float]] = []
    work = hist.copy()
    for _ in range(count):
        idx = np.unravel_index(np.argmax(work), work.shape)
        if work[idx] <= 0:
            break
        cx = 0.5 * (xedges[idx[0]] + xedges[idx[0] + 1])
        cy = 0.5 * (yedges[idx[1]] + yedges[idx[1] + 1])
        mass = float(work[idx])
        centers.append((cx, cy, mass))
        x0, x1 = max(0, idx[0] - 2), min(work.shape[0], idx[0] + 3)
        y0, y1 = max(0, idx[1] - 2), min(work.shape[1], idx[1] + 3)
        work[x0:x1, y0:y1] = 0.0
    return centers


def plot_initial_quality(
    ax: plt.Axes,
    pts: np.ndarray,
    q: np.ndarray,
    poses_by_agent: dict[str, list[np.ndarray]],
) -> None:
    ax.scatter(
        pts[:, 0],
        pts[:, 2],
        c=q,
        s=4.0,
        cmap="RdYlGn",
        vmin=0.15,
        vmax=0.75,
        linewidths=0,
        alpha=0.72,
        rasterized=True,
    )
    plot_trajectories(ax, poses_by_agent)
    for i, (x, y, _) in enumerate(hotspot_centers(pts, q), start=1):
        ax.add_patch(
            Circle(
                (x, y),
                radius=0.38,
                fill=False,
                edgecolor="#C23B65",
                linewidth=1.35,
                linestyle=(0, (4, 2)),
                zorder=9,
            )
        )
        ax.text(
            x,
            y + 0.42,
            f"T{i}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#C23B65",
            fontweight="bold",
            zorder=10,
        )
    ax.set_title("(a) Initial quality field\nred = recapture targets", fontsize=8.7, fontweight="bold")
    set_map_style(ax, pts)


def selected_union(
    selected: list[dict[str, object]],
    footprint_by_id: dict[tuple[str, int], object],
) -> set[tuple[int, int, int]]:
    union: set[tuple[int, int, int]] = set()
    for item in selected:
        footprint = footprint_by_id[(str(item["agent"]), int(item["frame_id"]))]
        union |= footprint.keys
    return union


def plot_method_panel(
    ax: plt.Axes,
    method: str,
    pts: np.ndarray,
    q: np.ndarray,
    qmap: dict[tuple[int, int, int], dict[str, float]],
    selected: list[dict[str, object]],
    footprint_by_id: dict[tuple[str, int], object],
    poses_by_agent: dict[str, list[np.ndarray]],
    metrics: dict[str, object],
    voxel_size: float,
) -> None:
    initial_keys = set(qmap)
    low_quality_keys = {key for key, value in qmap.items() if value["quality"] < 0.5}
    union = selected_union(selected, footprint_by_id)
    new_keys = union - initial_keys
    hit_lowq = union & low_quality_keys
    missed_lowq = low_quality_keys - hit_lowq

    missed_pts = key_points(missed_lowq, voxel_size)
    new_pts = key_points(new_keys, voxel_size)
    hit_pts = key_points(hit_lowq, voxel_size)

    ax.scatter(pts[:, 0], pts[:, 2], color="#D6DAE2", s=2.0, linewidths=0, alpha=0.42, rasterized=True)
    if len(missed_pts):
        ax.scatter(
            missed_pts[:, 0],
            missed_pts[:, 2],
            color="#F4B4A8",
            s=3.0,
            linewidths=0,
            alpha=0.28,
            rasterized=True,
            label="unrepaired low-Q",
        )
    if len(new_pts):
        ax.scatter(
            new_pts[:, 0],
            new_pts[:, 2],
            color="#79BDE8",
            s=3.0,
            linewidths=0,
            alpha=0.42,
            rasterized=True,
            label="new support",
        )
    if len(hit_pts):
        ax.scatter(
            hit_pts[:, 0],
            hit_pts[:, 2],
            color=METHODS[method]["color"],
            s=8.0,
            linewidths=0,
            alpha=0.82,
            rasterized=True,
            label="revisited low-Q",
        )
    plot_trajectories(ax, poses_by_agent)
    plot_selected_cameras(ax, selected, poses_by_agent, METHODS[method]["color"])
    values = metrics["methods"][method]
    ax.text(
        0.02,
        0.03,
        f"low-Q hits {values['low_quality_revisited_voxels']:.0f}\n"
        f"repair gain +{values['revisited_low_quality_region_quality_gain']:.3f}\n"
        f"new voxels {values['new_voxels']:.0f}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.2,
        color="#20242A",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": "#D8DEE8", "alpha": 0.9},
    )
    panel_letter = {
        "coverage": "b",
        "nbv_info_gain": "c",
        "adaptive_quality_field": "d",
    }[method]
    title_tail = {
        "coverage": "coverage-biased",
        "nbv_info_gain": "information-gain",
        "adaptive_quality_field": "quality repair",
    }[method]
    ax.set_title(
        f"({panel_letter}) {METHODS[method]['label']}\n{title_tail}",
        fontsize=8.7,
        fontweight="bold",
    )
    set_map_style(ax, pts)


def plot_metric_bars(ax: plt.Axes, metrics: dict[str, object]) -> None:
    labels = [BAR_METHODS[m]["label"] for m in BAR_METHODS]
    colors = [BAR_METHODS[m]["color"] for m in BAR_METHODS]
    lowq_hits = [metrics["methods"][m]["low_quality_revisited_voxels"] for m in BAR_METHODS]
    gains = [metrics["methods"][m]["revisited_low_quality_region_quality_gain"] for m in BAR_METHODS]
    x = np.arange(len(labels))
    ax.bar(x, lowq_hits, color=colors, alpha=0.88, width=0.58)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=7.5)
    ax.set_ylabel("revisited low-Q voxels", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    ax.set_axisbelow(True)
    ax2 = ax.twinx()
    ax2.plot(x, gains, color="#111827", marker="o", linewidth=1.4, markersize=4.5)
    ax2.set_yticks([])
    ax2.set_ylabel("")
    for i, gain in enumerate(gains):
        ax2.text(i, gain + 0.0012, f"+{gain:.3f}", ha="center", fontsize=6.8, color="#111827")
    ax.set_title("(e) Low-quality repair trade-off", fontsize=8.9, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_color("#D8DEE8")
    for spine in ax2.spines.values():
        spine.set_visible(False)


def plot_thumbnail_strip(
    ax: plt.Axes,
    selected: list[dict[str, object]],
    ranks: tuple[int, ...] = (1, 4, 8, 16),
) -> None:
    ax.set_axis_off()
    ax.set_title("(f) A-GQF recapture evidence", fontsize=8.9, fontweight="bold", loc="left", pad=5)
    by_rank = {int(item["rank"]): item for item in selected}
    for i, rank in enumerate(ranks):
        item = by_rank[rank]
        sub = ax.inset_axes([0.012 + i * 0.247, 0.18, 0.232, 0.70])
        sub.imshow(frame_image(str(item["agent"]), int(item["frame_id"])))
        sub.set_xticks([])
        sub.set_yticks([])
        for spine in sub.spines.values():
            spine.set_color("#C23B65")
            spine.set_linewidth(1.35)
        agent_short = str(item["agent"]).replace("agent_", "A")
        ax.text(
            0.012 + i * 0.247 + 0.116,
            0.06,
            f"r{rank}  {agent_short}:{int(item['frame_id'])}",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7,
            color="#333333",
        )


def main() -> None:
    fig_dir = first_existing(FIG_DIR_CANDIDATES, FIG_DIR_CANDIDATES[0])
    run_dir = first_existing(RUN_DIR_CANDIDATES)
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    selected = load_selected_views()
    qmap, footprint_by_id, args = build_quality_and_footprints(metrics)
    pts, q = qmap_points(qmap, args.voxel_size)
    poses_by_agent = {agent: load_poses(agent) for agent in ("agent_0", "agent_1", "agent_2")}

    fig = plt.figure(figsize=(13.9, 6.35))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.05, 0.62], hspace=0.28, wspace=0.13)

    plot_initial_quality(fig.add_subplot(grid[0, 0]), pts, q, poses_by_agent)
    for col, method in enumerate(METHODS, start=1):
        plot_method_panel(
            fig.add_subplot(grid[0, col]),
            method,
            pts,
            q,
            qmap,
            selected[method],
            footprint_by_id,
            poses_by_agent,
            metrics,
            args.voxel_size,
        )
    plot_metric_bars(fig.add_subplot(grid[1, 0:2]), metrics)
    plot_thumbnail_strip(fig.add_subplot(grid[1, 2:4]), selected["adaptive_quality_field"])

    fig.savefig(fig_dir / "agqf_qualitative_view_selection.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "agqf_qualitative_view_selection.png", dpi=220, bbox_inches="tight")
    print(fig_dir / "agqf_qualitative_view_selection.pdf")
    print(fig_dir / "agqf_qualitative_view_selection.png")


if __name__ == "__main__":
    main()
