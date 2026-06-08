"""Training-free Gaussian Quality Field view selection.

This script is intentionally lightweight: it uses RGB-D frames and poses to
build a voxelized Gaussian proxy field, then ranks candidate views by expected
quality improvement. It is a fast smoke experiment for the PG2026 paper idea.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class FrameRef:
    agent: str
    frame_id: int
    rgb_path: Path
    depth_path: Path
    pose: np.ndarray


@dataclass
class FrameFootprint:
    frame: FrameRef
    keys: set[tuple[int, int, int]]
    boundary_mass: float
    camera_center: np.ndarray
    view_dirs: dict[tuple[int, int, int], np.ndarray]
    observations: dict[tuple[int, int, int], list[tuple[np.ndarray, float, np.ndarray, float]]]


class VoxelStats:
    def __init__(self) -> None:
        self.count = 0
        self.color_sum = np.zeros(3, dtype=np.float64)
        self.color_sq_sum = np.zeros(3, dtype=np.float64)
        self.depth_sum = 0.0
        self.depth_sq_sum = 0.0
        self.dir_sum = np.zeros(3, dtype=np.float64)
        self.dir_outer_sum = np.zeros((3, 3), dtype=np.float64)
        self.boundary_sum = 0.0

    def clone(self) -> "VoxelStats":
        other = VoxelStats()
        other.count = self.count
        other.color_sum = self.color_sum.copy()
        other.color_sq_sum = self.color_sq_sum.copy()
        other.depth_sum = self.depth_sum
        other.depth_sq_sum = self.depth_sq_sum
        other.dir_sum = self.dir_sum.copy()
        other.dir_outer_sum = self.dir_outer_sum.copy()
        other.boundary_sum = self.boundary_sum
        return other

    def add(self, color: np.ndarray, depth: float, view_dir: np.ndarray, boundary: float) -> None:
        self.count += 1
        c = color.astype(np.float64) / 255.0
        self.color_sum += c
        self.color_sq_sum += c * c
        self.depth_sum += float(depth)
        self.depth_sq_sum += float(depth) * float(depth)
        self.dir_sum += view_dir
        self.dir_outer_sum += np.outer(view_dir, view_dir)
        self.boundary_sum += float(boundary)

    def quality(
        self,
        tau_view: float,
        sigma_depth: float,
        sigma_color: float,
        weights: dict[str, float],
    ) -> dict[str, float]:
        if self.count <= 0:
            return {"quality": 0.0}

        q_view = min(1.0, self.count / tau_view)

        mean_depth = self.depth_sum / self.count
        var_depth = max(0.0, self.depth_sq_sum / self.count - mean_depth * mean_depth)
        q_depth = math.exp(-var_depth / max(sigma_depth, 1e-8))

        mean_color = self.color_sum / self.count
        var_color = np.maximum(0.0, self.color_sq_sum / self.count - mean_color * mean_color)
        q_color = math.exp(-float(np.mean(var_color)) / max(sigma_color, 1e-8))

        dirs = self.dir_outer_sum / self.count
        eigvals = np.linalg.eigvalsh(dirs)
        eigvals = np.maximum(eigvals, 1e-8)
        eigvals = eigvals / eigvals.sum()
        entropy = -float(np.sum(eigvals * np.log(eigvals))) / math.log(3.0)
        q_angle = max(0.0, min(1.0, entropy))

        boundary = self.boundary_sum / self.count
        q_boundary = 1.0 - max(0.0, min(1.0, boundary))

        weight_sum = sum(max(0.0, float(value)) for value in weights.values())
        if weight_sum <= 0.0:
            raise ValueError("Quality component weights must have positive sum.")
        quality = (
            max(0.0, weights["view"]) * q_view
            + max(0.0, weights["angle"]) * q_angle
            + max(0.0, weights["depth"]) * q_depth
            + max(0.0, weights["color"]) * q_color
            + max(0.0, weights["boundary"]) * q_boundary
        ) / weight_sum
        return {
            "quality": float(quality),
            "q_view": float(q_view),
            "q_angle": float(q_angle),
            "q_depth": float(q_depth),
            "q_color": float(q_color),
            "q_boundary": float(q_boundary),
            "boundary": float(boundary),
        }


def load_poses(path: Path) -> list[np.ndarray]:
    poses: list[np.ndarray] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            values = [float(x) for x in line.split()]
            if len(values) == 16:
                poses.append(np.array(values, dtype=np.float64).reshape(4, 4))
    return poses


def load_frames(scene: Path, agent: str, stride: int, limit: int | None = None) -> list[FrameRef]:
    agent_dir = scene if agent in {".", "self", ""} else scene / agent
    results = agent_dir / "results"
    poses = load_poses(agent_dir / "traj.txt")
    rgb_paths = sorted(results.glob("frame*.jpg"))
    depth_paths = sorted(results.glob("depth*.png"))
    rgb_by_id = {_frame_id_from_path(path): path for path in rgb_paths}
    depth_by_id = {_frame_id_from_path(path): path for path in depth_paths}
    if rgb_by_id and depth_by_id:
        n = len(poses)
    else:
        n = min(len(poses), len(rgb_paths), len(depth_paths))
    ids = list(range(0, n, stride))
    if limit is not None:
        ids = ids[:limit]
    frames: list[FrameRef] = []
    for i in ids:
        rgb_path = rgb_by_id.get(i) if rgb_by_id else (rgb_paths[i] if i < len(rgb_paths) else None)
        depth_path = depth_by_id.get(i) if depth_by_id else (depth_paths[i] if i < len(depth_paths) else None)
        if rgb_path is None or depth_path is None:
            continue
        frames.append(FrameRef(agent, i, rgb_path, depth_path, poses[i]))
    return frames


def _frame_id_from_path(path: Path) -> int:
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    return int(digits) if digits else -1


def depth_boundary(depth: np.ndarray, max_depth: float) -> np.ndarray:
    valid = (depth > 0.0) & (depth < max_depth)
    filled = np.where(valid, depth, 0.0)
    gy, gx = np.gradient(filled)
    mag = np.sqrt(gx * gx + gy * gy)
    if np.any(valid):
        scale = np.percentile(mag[valid], 95)
    else:
        scale = 1.0
    return np.clip(mag / max(scale, 1e-6), 0.0, 1.0)


def frame_samples(
    frame: FrameRef,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_scale: float,
    voxel_size: float,
    max_depth: float,
    sample_step: int,
) -> tuple[list[tuple[tuple[int, int, int], np.ndarray, float, np.ndarray, float]], FrameFootprint]:
    rgb = np.asarray(Image.open(frame.rgb_path).convert("RGB"))
    depth_raw = np.asarray(Image.open(frame.depth_path))
    depth = depth_raw.astype(np.float64) / depth_scale
    boundary = depth_boundary(depth, max_depth)

    h, w = depth.shape
    ys = np.arange(0, h, sample_step)
    xs = np.arange(0, w, sample_step)
    grid_x, grid_y = np.meshgrid(xs, ys)
    z = depth[grid_y, grid_x]
    valid = (z > 0.0) & (z < max_depth)
    if not np.any(valid):
        return [], FrameFootprint(frame, set(), 0.0, frame.pose[:3, 3], {}, {})

    u = grid_x[valid].astype(np.float64)
    v = grid_y[valid].astype(np.float64)
    z_valid = z[valid]
    x = (u - cx) * z_valid / fx
    y = (v - cy) * z_valid / fy
    pts_cam = np.stack([x, y, z_valid, np.ones_like(z_valid)], axis=0)
    pts_world = (frame.pose @ pts_cam)[:3].T
    colors = rgb[grid_y[valid], grid_x[valid]]
    boundaries = boundary[grid_y[valid], grid_x[valid]]

    camera_center = frame.pose[:3, 3]
    samples = []
    keys: set[tuple[int, int, int]] = set()
    dirs: dict[tuple[int, int, int], np.ndarray] = {}
    observations: dict[tuple[int, int, int], list[tuple[np.ndarray, float, np.ndarray, float]]] = {}
    boundary_mass = 0.0
    for point, color, d, b in zip(pts_world, colors, z_valid, boundaries):
        key = tuple(np.floor(point / voxel_size).astype(np.int64).tolist())
        view_dir = camera_center - point
        norm = np.linalg.norm(view_dir)
        if norm < 1e-8:
            continue
        view_dir = view_dir / norm
        samples.append((key, color, float(d), view_dir, float(b)))
        keys.add(key)
        dirs[key] = view_dir
        observations.setdefault(key, []).append((color, float(d), view_dir, float(b)))
        boundary_mass += float(b)

    return samples, FrameFootprint(frame, keys, boundary_mass, camera_center, dirs, observations)


def build_stats(
    frames: Iterable[FrameRef],
    args: argparse.Namespace,
) -> tuple[dict[tuple[int, int, int], VoxelStats], list[FrameFootprint]]:
    stats: dict[tuple[int, int, int], VoxelStats] = {}
    footprints: list[FrameFootprint] = []
    for frame in frames:
        samples, footprint = frame_samples(
            frame,
            args.fx,
            args.fy,
            args.cx,
            args.cy,
            args.depth_scale,
            args.voxel_size,
            args.max_depth,
            args.sample_step,
        )
        footprints.append(footprint)
        for key, color, depth, view_dir, boundary in samples:
            if key not in stats:
                stats[key] = VoxelStats()
            stats[key].add(color, depth, view_dir, boundary)
    return stats, footprints


def quality_component_weights(args: argparse.Namespace) -> dict[str, float]:
    return {
        "view": float(args.quality_view_weight),
        "angle": float(args.quality_angle_weight),
        "depth": float(args.quality_depth_weight),
        "color": float(args.quality_color_weight),
        "boundary": float(args.quality_boundary_weight),
    }


def quality_map(stats: dict[tuple[int, int, int], VoxelStats], args: argparse.Namespace) -> dict[tuple[int, int, int], dict[str, float]]:
    weights = quality_component_weights(args)
    return {
        key: value.quality(args.tau_view, args.sigma_depth, args.sigma_color, weights)
        for key, value in stats.items()
    }


def repairability_gate(q: dict[str, float], args: argparse.Namespace) -> float:
    support_deficit = max(
        1.0 - q.get("q_view", 0.0),
        1.0 - q.get("q_angle", 0.0),
    )
    stability = (
        max(0.0, q.get("q_depth", 0.0))
        * max(0.0, q.get("q_color", 0.0))
        * max(0.0, q.get("q_boundary", 0.0))
    ) ** (1.0 / 3.0)
    gate = support_deficit * (stability ** args.repairability_stability_power)
    return max(args.repairability_min_gate, min(1.0, gate))


def predicted_quality_delta(
    stat: VoxelStats,
    observations: list[tuple[np.ndarray, float, np.ndarray, float]],
    before_quality: float,
    args: argparse.Namespace,
) -> float:
    updated = stat.clone()
    for color, depth, view_dir, boundary in observations:
        updated.add(color, depth, view_dir, boundary)
    after = updated.quality(
        args.tau_view,
        args.sigma_depth,
        args.sigma_color,
        quality_component_weights(args),
    )["quality"]
    return float(after - before_quality)


def mean_quality(qmap: dict[tuple[int, int, int], dict[str, float]]) -> float:
    if not qmap:
        return 0.0
    return float(np.mean([v["quality"] for v in qmap.values()]))


def mean_quality_for_keys(
    qmap: dict[tuple[int, int, int], dict[str, float]],
    keys: Iterable[tuple[int, int, int]],
) -> float:
    values = [qmap[key]["quality"] for key in keys if key in qmap]
    if not values:
        return 0.0
    return float(np.mean(values))


def footprint_overlap(a: set[tuple[int, int, int]], b: set[tuple[int, int, int]]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / max(union, 1)


def evenly_spaced(items: list[FrameFootprint], count: int) -> list[FrameFootprint]:
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]

    indices = np.linspace(0, len(items) - 1, count)
    selected: list[FrameFootprint] = []
    used: set[int] = set()
    for value in indices:
        idx = int(round(float(value)))
        if idx not in used:
            selected.append(items[idx])
            used.add(idx)

    if len(selected) < count:
        for idx, item in enumerate(items):
            if idx not in used:
                selected.append(item)
                used.add(idx)
                if len(selected) == count:
                    break
    return selected[:count]


def uniform_trajectory_select(candidates: list[FrameFootprint], budget: int) -> list[FrameFootprint]:
    """Select evenly spaced candidate frames, balanced across agent trajectories."""
    if budget <= 0:
        return []
    ordered = sorted(candidates, key=lambda item: (item.frame.agent, item.frame.frame_id))
    if budget >= len(ordered):
        return ordered

    by_agent: dict[str, list[FrameFootprint]] = {}
    for candidate in ordered:
        by_agent.setdefault(candidate.frame.agent, []).append(candidate)

    total = len(ordered)
    allocations: dict[str, int] = {}
    fractions: list[tuple[float, str]] = []
    for agent, items in sorted(by_agent.items()):
        raw = budget * len(items) / total
        base = int(math.floor(raw))
        allocations[agent] = base
        fractions.append((raw - base, agent))

    remaining = budget - sum(allocations.values())
    for _fraction, agent in sorted(fractions, key=lambda x: (-x[0], x[1]))[:remaining]:
        allocations[agent] += 1

    selected: list[FrameFootprint] = []
    for agent, items in sorted(by_agent.items()):
        selected.extend(evenly_spaced(items, allocations[agent]))
    return selected[:budget]


def greedy_select(
    method: str,
    candidates: list[FrameFootprint],
    initial_keys: set[tuple[int, int, int]],
    initial_stats: dict[tuple[int, int, int], VoxelStats],
    qmap: dict[tuple[int, int, int], dict[str, float]],
    args: argparse.Namespace,
    budget: int,
    seed: int,
) -> list[FrameFootprint]:
    rng = random.Random(seed)
    if method == "random":
        shuffled = list(candidates)
        rng.shuffle(shuffled)
        return shuffled[:budget]
    if method == "uniform_trajectory":
        return uniform_trajectory_select(candidates, budget)

    selected: list[FrameFootprint] = []
    covered = set(initial_keys)
    pop_info = {
        key: value.dir_outer_sum.copy()
        for key, value in initial_stats.items()
    }

    for _ in range(min(budget, len(candidates))):
        best = None
        best_score = -1e18
        for cand in candidates:
            if cand in selected:
                continue
            unseen = cand.keys - covered
            known = cand.keys & initial_keys
            redundancy = max((footprint_overlap(cand.keys, s.keys) for s in selected), default=0.0)

            if method == "coverage":
                score = len(unseen) - 0.25 * len(cand.keys & covered)
            elif method == "nbv_info_gain":
                known_uncertainty = sum(
                    1.0 - qmap[k]["quality"]
                    for k in known
                    if k in qmap
                )
                score = (
                    args.nbv_unseen_weight * len(unseen)
                    + args.nbv_known_uncertainty_weight * known_uncertainty
                    - args.nbv_redundancy_weight * redundancy
                )
            elif method == "pop_gs_proxy":
                # POp-GS quantifies information through optimal experimental
                # design on 3D-GS parameters. Here we use the local Gaussian /
                # voxel support available in this lightweight pipeline and
                # score how much a candidate improves each support's view
                # direction Fisher block. This baseline deliberately avoids
                # using the proposed quality-field score as its uncertainty.
                oed_gain = 0.0
                regularizer = max(args.pop_regularizer, 1e-6)
                base_eye = np.eye(3, dtype=np.float64) * regularizer
                for key, view_dir in cand.view_dirs.items():
                    if key not in initial_keys:
                        continue
                    count = max(initial_stats.get(key, VoxelStats()).count, 1)
                    support_weight = count ** (-args.pop_count_decay)
                    hessian = pop_info.get(key, np.zeros((3, 3), dtype=np.float64)) + base_eye
                    try:
                        cov = np.linalg.inv(hessian)
                    except np.linalg.LinAlgError:
                        cov = np.linalg.pinv(hessian)
                    v = view_dir.reshape(3, 1)
                    cov_v = cov @ v
                    denom = 1.0 + float((v.T @ cov_v).item())
                    if denom <= 1e-8:
                        continue
                    d_gain = math.log(denom)
                    t_gain = float((cov_v.T @ cov_v).item()) / denom
                    oed_gain += support_weight * (
                        args.pop_d_weight * d_gain
                        + args.pop_t_weight * t_gain
                    )
                score = (
                    args.pop_unseen_weight * len(unseen)
                    + args.pop_known_weight * oed_gain
                    + args.pop_boundary_weight * cand.boundary_mass
                    - args.pop_redundancy_weight * redundancy
                )
            elif method == "agqf_oed":
                # Quality-weighted optimal design: keep the POp-GS-style
                # Fisher gain, but let the proposed quality field decide which
                # local supports deserve recapture priority.
                weighted_oed_gain = 0.0
                low_quality = 0.0
                angle_gain = 0.0
                appearance_gain = 0.0
                regularizer = max(args.pop_regularizer, 1e-6)
                base_eye = np.eye(3, dtype=np.float64) * regularizer
                for key, view_dir in cand.view_dirs.items():
                    if key not in initial_keys or key not in qmap:
                        continue
                    quality = qmap[key]["quality"]
                    uncertainty = max(0.0, 1.0 - quality) ** args.agqf_oed_quality_power
                    if uncertainty <= 0.0:
                        continue
                    count = max(initial_stats.get(key, VoxelStats()).count, 1)
                    support_weight = uncertainty * (count ** (-args.pop_count_decay))
                    hessian = pop_info.get(key, np.zeros((3, 3), dtype=np.float64)) + base_eye
                    try:
                        cov = np.linalg.inv(hessian)
                    except np.linalg.LinAlgError:
                        cov = np.linalg.pinv(hessian)
                    v = view_dir.reshape(3, 1)
                    cov_v = cov @ v
                    denom = 1.0 + float((v.T @ cov_v).item())
                    if denom <= 1e-8:
                        continue
                    d_gain = math.log(denom)
                    t_gain = float((cov_v.T @ cov_v).item()) / denom
                    weighted_oed_gain += support_weight * (
                        args.pop_d_weight * d_gain
                        + args.pop_t_weight * t_gain
                    )
                    low_quality += uncertainty
                    angle_gain += uncertainty * (1.0 - qmap[key].get("q_angle", 0.0))
                    appearance_gain += uncertainty * 0.5 * (
                        (1.0 - qmap[key].get("q_depth", 0.0))
                        + (1.0 - qmap[key].get("q_color", 0.0))
                    )

                coverage_pressure = len(unseen) / max(len(cand.keys), 1)
                repair_pressure = low_quality / max(len(known), 1)
                schedule_pressure = len(selected) / max(budget, 1)
                unseen_weight = args.agqf_oed_unseen_weight * (
                    1.0 + args.adaptive_coverage_gain * coverage_pressure
                )
                oed_weight = args.agqf_oed_oed_weight * (
                    1.0 + args.adaptive_repair_gain * repair_pressure
                )
                redundancy_weight = args.agqf_oed_redundancy_weight * (
                    1.0 + args.adaptive_redundancy_gain * schedule_pressure
                )
                score = (
                    unseen_weight * len(unseen)
                    + oed_weight * weighted_oed_gain
                    + args.agqf_oed_low_quality_weight * low_quality
                    + args.agqf_oed_angle_weight * angle_gain
                    + args.agqf_oed_appearance_weight * appearance_gain
                    + args.agqf_oed_boundary_weight * cand.boundary_mass
                    - redundancy_weight * redundancy
                )
            elif method == "distance_spread":
                if not selected:
                    score = np.linalg.norm(cand.camera_center)
                else:
                    score = min(
                        float(np.linalg.norm(cand.camera_center - s.camera_center))
                        for s in selected
                    )
            elif method == "boundary":
                score = cand.boundary_mass - 50.0 * redundancy
            elif method in {
                "quality_field",
                "adaptive_quality_field",
                "repairable_adaptive_quality_field",
                "soft_repairable_adaptive_quality_field",
                "cause_aware_adaptive_quality_field",
            }:
                low_quality = 0.0
                repairable_low_quality = 0.0
                unrepairable_low_quality = 0.0
                boundary = cand.boundary_mass
                angle_gain = 0.0
                for key in known:
                    if key not in qmap or key not in cand.view_dirs:
                        continue
                    uncertainty = 1.0 - qmap[key]["quality"]
                    if method in {
                        "repairable_adaptive_quality_field",
                        "soft_repairable_adaptive_quality_field",
                        "cause_aware_adaptive_quality_field",
                    }:
                        gate = repairability_gate(qmap[key], args)
                        if qmap[key]["quality"] < args.repairability_quality_threshold:
                            delta = predicted_quality_delta(
                                initial_stats[key],
                                cand.observations.get(key, []),
                                qmap[key]["quality"],
                                args,
                            )
                            repairable_low_quality += (
                                args.repairability_support_scale * uncertainty * gate
                                + args.repairability_delta_scale * uncertainty * max(0.0, delta)
                            )
                            unrepairable_low_quality += (
                                uncertainty * (1.0 - gate)
                                + args.repairability_delta_scale * uncertainty * max(0.0, -delta)
                            )
                        else:
                            unrepairable_low_quality += uncertainty * (1.0 - gate)
                        angle_gain += gate * (1.0 - qmap[key].get("q_angle", 0.0))
                    else:
                        repairable_low_quality += uncertainty
                        angle_gain += 1.0 - qmap[key].get("q_angle", 0.0)
                    low_quality += uncertainty
                    # Approximate novelty by favoring observations of low angular quality regions.
                if method == "repairable_adaptive_quality_field":
                    low_quality_for_score = repairable_low_quality
                elif method == "soft_repairable_adaptive_quality_field":
                    low_quality_for_score = (
                        args.soft_repairability_mix * low_quality
                        + (1.0 - args.soft_repairability_mix) * repairable_low_quality
                    )
                elif method == "cause_aware_adaptive_quality_field":
                    low_quality_for_score = repairable_low_quality
                else:
                    low_quality_for_score = low_quality

                unseen_weight = args.qf_unseen_weight
                low_quality_weight = args.qf_low_quality_weight
                redundancy_weight = args.qf_redundancy_weight
                boundary_weight = args.qf_boundary_weight
                unrepairable_penalty = 0.0
                if method in {
                    "adaptive_quality_field",
                    "repairable_adaptive_quality_field",
                    "soft_repairable_adaptive_quality_field",
                    "cause_aware_adaptive_quality_field",
                }:
                    coverage_pressure = len(unseen) / max(len(cand.keys), 1)
                    repair_pressure = low_quality_for_score / max(len(known), 1)
                    schedule_pressure = len(selected) / max(budget, 1)
                    unseen_weight *= 1.0 + args.adaptive_coverage_gain * coverage_pressure
                    low_quality_weight *= 1.0 + args.adaptive_repair_gain * repair_pressure
                    redundancy_weight *= 1.0 + args.adaptive_redundancy_gain * schedule_pressure
                if method == "repairable_adaptive_quality_field":
                    boundary_weight *= args.repairability_boundary_scale
                    unrepairable_penalty = args.repairability_penalty_weight * unrepairable_low_quality
                elif method == "soft_repairable_adaptive_quality_field":
                    boundary_weight *= args.soft_repairability_boundary_scale
                    unrepairable_penalty = (
                        args.soft_repairability_penalty_weight * unrepairable_low_quality
                    )
                elif method == "cause_aware_adaptive_quality_field":
                    repairability_ratio = repairable_low_quality / max(low_quality, 1e-8)
                    repairability_ratio = max(0.0, min(1.0, repairability_ratio))
                    low_quality_weight *= (
                        args.cause_aware_repair_floor
                        + (1.0 - args.cause_aware_repair_floor) * repairability_ratio
                    )
                    unseen_weight *= 1.0 + args.cause_aware_coverage_gain * (1.0 - repairability_ratio)
                    boundary_weight *= args.cause_aware_boundary_scale
                    unrepairable_penalty = args.cause_aware_penalty_weight * unrepairable_low_quality

                score = (
                    unseen_weight * len(unseen)
                    + low_quality_weight * low_quality_for_score
                    + boundary_weight * boundary
                    + args.qf_angle_weight * angle_gain
                    - unrepairable_penalty
                    - redundancy_weight * redundancy
                )
            else:
                raise ValueError(method)

            if score > best_score:
                best_score = score
                best = cand

        if best is None:
            break
        selected.append(best)
        covered |= best.keys
        if method in {"pop_gs_proxy", "agqf_oed"}:
            for key, view_dir in best.view_dirs.items():
                if key not in pop_info:
                    pop_info[key] = np.zeros((3, 3), dtype=np.float64)
                pop_info[key] += np.outer(view_dir, view_dir)

    return selected


def evaluate_selection(
    selected: list[FrameFootprint],
    initial_frames: list[FrameRef],
    initial_keys: set[tuple[int, int, int]],
    initial_qmap: dict[tuple[int, int, int], dict[str, float]],
    args: argparse.Namespace,
) -> dict[str, float]:
    selected_frames = [x.frame for x in selected]
    stats, _ = build_stats(initial_frames + selected_frames, args)
    qmap = quality_map(stats, args)
    selected_keys = [x.keys for x in selected]
    selected_union: set[tuple[int, int, int]] = set()
    selected_boundary_mass = 0.0
    for footprint in selected:
        selected_union |= footprint.keys
        selected_boundary_mass += footprint.boundary_mass

    newly_covered = selected_union - initial_keys
    known_revisited = selected_union & initial_keys
    low_quality_initial = {
        key
        for key in initial_keys
        if key in initial_qmap and initial_qmap[key]["quality"] < 0.5
    }
    low_quality_revisited = {
        key
        for key in known_revisited
        if key in initial_qmap and initial_qmap[key]["quality"] < 0.5
    }
    low_quality_mass = sum(
        1.0 - initial_qmap[key]["quality"]
        for key in known_revisited
        if key in initial_qmap
    )
    pair_overlaps = []
    for i in range(len(selected_keys)):
        for j in range(i + 1, len(selected_keys)):
            pair_overlaps.append(footprint_overlap(selected_keys[i], selected_keys[j]))

    low_quality_fraction = 0.0
    boundary_mean = 0.0
    if qmap:
        qualities = np.array([v["quality"] for v in qmap.values()])
        boundaries = np.array([v["boundary"] for v in qmap.values()])
        low_quality_fraction = float(np.mean(qualities < 0.5))
        boundary_mean = float(np.mean(boundaries))

    initial_region_before = mean_quality_for_keys(initial_qmap, initial_keys)
    initial_region_after = mean_quality_for_keys(qmap, initial_keys)
    low_quality_region_before = mean_quality_for_keys(initial_qmap, low_quality_initial)
    low_quality_region_after = mean_quality_for_keys(qmap, low_quality_initial)
    revisited_low_quality_region_before = mean_quality_for_keys(initial_qmap, low_quality_revisited)
    revisited_low_quality_region_after = mean_quality_for_keys(qmap, low_quality_revisited)
    new_region_quality = mean_quality_for_keys(qmap, newly_covered)
    low_quality_revisited_fraction = (
        len(low_quality_revisited) / len(low_quality_initial)
        if low_quality_initial
        else 0.0
    )

    return {
        "selected_count": len(selected),
        "total_voxels": len(stats),
        "mean_quality": mean_quality(qmap),
        "initial_region_mean_quality_before": initial_region_before,
        "initial_region_mean_quality_after": initial_region_after,
        "initial_region_quality_gain": initial_region_after - initial_region_before,
        "low_quality_initial_voxels": len(low_quality_initial),
        "low_quality_region_mean_quality_before": low_quality_region_before,
        "low_quality_region_mean_quality_after": low_quality_region_after,
        "low_quality_region_quality_gain": low_quality_region_after - low_quality_region_before,
        "revisited_low_quality_region_mean_quality_before": revisited_low_quality_region_before,
        "revisited_low_quality_region_mean_quality_after": revisited_low_quality_region_after,
        "revisited_low_quality_region_quality_gain": (
            revisited_low_quality_region_after - revisited_low_quality_region_before
        ),
        "new_region_mean_quality": new_region_quality,
        "low_quality_fraction": low_quality_fraction,
        "mean_boundary_score": boundary_mean,
        "mean_pairwise_redundancy": float(np.mean(pair_overlaps)) if pair_overlaps else 0.0,
        "selected_visible_voxels": len(selected_union),
        "newly_covered_voxels": len(newly_covered),
        "revisited_initial_voxels": len(known_revisited),
        "low_quality_revisited_voxels": len(low_quality_revisited),
        "low_quality_revisited_fraction": float(low_quality_revisited_fraction),
        "low_quality_revisited_mass": float(low_quality_mass),
        "selected_boundary_mass": float(selected_boundary_mass),
        "planning_utility_proxy": float(
            len(newly_covered)
            + 1.5 * low_quality_mass
            + 0.02 * selected_boundary_mass
            - 500.0 * (float(np.mean(pair_overlaps)) if pair_overlaps else 0.0)
        ),
    }


def write_quality_ply(path: Path, qmap: dict[tuple[int, int, int], dict[str, float]], voxel_size: float) -> None:
    points = []
    for key, q in qmap.items():
        p = (np.array(key, dtype=np.float64) + 0.5) * voxel_size
        quality = q["quality"]
        r = int(255 * (1.0 - quality))
        g = int(255 * quality)
        b = 32
        points.append((p[0], p[1], p[2], r, g, b))

    with path.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for x, y, z, r, g, b in points:
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--initial-agent", default="agent_0")
    parser.add_argument("--candidate-agents", nargs="+", default=["agent_1", "agent_2"])
    parser.add_argument("--initial-stride", type=int, default=50)
    parser.add_argument("--candidate-stride", type=int, default=10)
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--voxel-size", type=float, default=0.08)
    parser.add_argument("--max-depth", type=float, default=5.0)
    parser.add_argument("--sample-step", type=int, default=8)
    parser.add_argument("--depth-scale", type=float, default=6553.5)
    parser.add_argument("--fx", type=float, default=280.0)
    parser.add_argument("--fy", type=float, default=280.0)
    parser.add_argument("--cx", type=float, default=255.5)
    parser.add_argument("--cy", type=float, default=255.5)
    parser.add_argument("--tau-view", type=float, default=8.0)
    parser.add_argument("--sigma-depth", type=float, default=0.01)
    parser.add_argument("--sigma-color", type=float, default=0.02)
    parser.add_argument("--quality-view-weight", type=float, default=0.25)
    parser.add_argument("--quality-angle-weight", type=float, default=0.25)
    parser.add_argument("--quality-depth-weight", type=float, default=0.20)
    parser.add_argument("--quality-color-weight", type=float, default=0.15)
    parser.add_argument("--quality-boundary-weight", type=float, default=0.15)
    parser.add_argument("--qf-unseen-weight", type=float, default=1.5)
    parser.add_argument("--qf-low-quality-weight", type=float, default=1.5)
    parser.add_argument("--qf-boundary-weight", type=float, default=0.15)
    parser.add_argument("--qf-angle-weight", type=float, default=0.75)
    parser.add_argument("--qf-redundancy-weight", type=float, default=500.0)
    parser.add_argument("--nbv-unseen-weight", type=float, default=1.0)
    parser.add_argument("--nbv-known-uncertainty-weight", type=float, default=1.0)
    parser.add_argument("--nbv-redundancy-weight", type=float, default=500.0)
    parser.add_argument("--pop-unseen-weight", type=float, default=0.75)
    parser.add_argument("--pop-known-weight", type=float, default=1.0)
    parser.add_argument("--pop-d-weight", type=float, default=1.0)
    parser.add_argument("--pop-t-weight", type=float, default=0.05)
    parser.add_argument("--pop-boundary-weight", type=float, default=0.0)
    parser.add_argument("--pop-redundancy-weight", type=float, default=500.0)
    parser.add_argument("--pop-regularizer", type=float, default=0.05)
    parser.add_argument("--pop-count-decay", type=float, default=0.0)
    parser.add_argument("--agqf-oed-unseen-weight", type=float, default=0.65)
    parser.add_argument("--agqf-oed-oed-weight", type=float, default=2.0)
    parser.add_argument("--agqf-oed-low-quality-weight", type=float, default=0.35)
    parser.add_argument("--agqf-oed-angle-weight", type=float, default=0.25)
    parser.add_argument("--agqf-oed-appearance-weight", type=float, default=0.25)
    parser.add_argument("--agqf-oed-boundary-weight", type=float, default=0.05)
    parser.add_argument("--agqf-oed-redundancy-weight", type=float, default=500.0)
    parser.add_argument("--agqf-oed-quality-power", type=float, default=1.0)
    parser.add_argument("--adaptive-coverage-gain", type=float, default=0.5)
    parser.add_argument("--adaptive-repair-gain", type=float, default=0.5)
    parser.add_argument("--adaptive-redundancy-gain", type=float, default=0.25)
    parser.add_argument("--repairability-stability-power", type=float, default=1.0)
    parser.add_argument("--repairability-min-gate", type=float, default=0.0)
    parser.add_argument("--repairability-penalty-weight", type=float, default=0.5)
    parser.add_argument("--repairability-boundary-scale", type=float, default=0.25)
    parser.add_argument("--repairability-quality-threshold", type=float, default=0.5)
    parser.add_argument("--repairability-support-scale", type=float, default=0.25)
    parser.add_argument("--repairability-delta-scale", type=float, default=250.0)
    parser.add_argument("--soft-repairability-mix", type=float, default=0.45)
    parser.add_argument("--soft-repairability-penalty-weight", type=float, default=0.15)
    parser.add_argument("--soft-repairability-boundary-scale", type=float, default=0.5)
    parser.add_argument("--cause-aware-repair-floor", type=float, default=0.20)
    parser.add_argument("--cause-aware-coverage-gain", type=float, default=1.0)
    parser.add_argument("--cause-aware-penalty-weight", type=float, default=0.20)
    parser.add_argument("--cause-aware-boundary-scale", type=float, default=0.5)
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
            "soft_repairable_adaptive_quality_field",
            "cause_aware_adaptive_quality_field",
        ],
        choices=[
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
            "soft_repairable_adaptive_quality_field",
            "cause_aware_adaptive_quality_field",
        ],
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    start_time = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)

    initial_frames = load_frames(args.scene, args.initial_agent, args.initial_stride)
    candidate_frames = []
    for agent in args.candidate_agents:
        candidate_frames.extend(load_frames(args.scene, agent, args.candidate_stride))
    initial_ids = {(frame.agent, frame.frame_id) for frame in initial_frames}
    candidate_frames = [
        frame
        for frame in candidate_frames
        if (frame.agent, frame.frame_id) not in initial_ids
    ]

    initial_stats, _ = build_stats(initial_frames, args)
    initial_qmap = quality_map(initial_stats, args)
    initial_keys = set(initial_stats.keys())

    _, candidate_footprints = build_stats(candidate_frames, args)

    results = {
        "scene": str(args.scene),
        "initial_agent": args.initial_agent,
        "candidate_agents": args.candidate_agents,
        "initial_frames": len(initial_frames),
        "candidate_frames": len(candidate_frames),
        "budget": args.budget,
        "requested_methods": args.methods,
        "parameters": {
            "voxel_size": args.voxel_size,
            "max_depth": args.max_depth,
            "sample_step": args.sample_step,
            "depth_scale": args.depth_scale,
            "fx": args.fx,
            "fy": args.fy,
            "cx": args.cx,
            "cy": args.cy,
            "tau_view": args.tau_view,
            "sigma_depth": args.sigma_depth,
            "sigma_color": args.sigma_color,
            "quality_view_weight": args.quality_view_weight,
            "quality_angle_weight": args.quality_angle_weight,
            "quality_depth_weight": args.quality_depth_weight,
            "quality_color_weight": args.quality_color_weight,
            "quality_boundary_weight": args.quality_boundary_weight,
            "seed": args.seed,
        },
        "quality_component_weights": quality_component_weights(args),
        "quality_field_weights": {
            "unseen": args.qf_unseen_weight,
            "low_quality": args.qf_low_quality_weight,
            "boundary": args.qf_boundary_weight,
            "angle": args.qf_angle_weight,
            "redundancy": args.qf_redundancy_weight,
        },
        "nbv_info_gain_weights": {
            "unseen": args.nbv_unseen_weight,
            "known_uncertainty": args.nbv_known_uncertainty_weight,
            "redundancy": args.nbv_redundancy_weight,
        },
        "pop_gs_proxy_weights": {
            "unseen": args.pop_unseen_weight,
            "known": args.pop_known_weight,
            "d_opt": args.pop_d_weight,
            "t_opt": args.pop_t_weight,
            "boundary": args.pop_boundary_weight,
            "redundancy": args.pop_redundancy_weight,
            "regularizer": args.pop_regularizer,
            "count_decay": args.pop_count_decay,
        },
        "agqf_oed_weights": {
            "unseen": args.agqf_oed_unseen_weight,
            "oed": args.agqf_oed_oed_weight,
            "low_quality": args.agqf_oed_low_quality_weight,
            "angle": args.agqf_oed_angle_weight,
            "appearance": args.agqf_oed_appearance_weight,
            "boundary": args.agqf_oed_boundary_weight,
            "redundancy": args.agqf_oed_redundancy_weight,
            "quality_power": args.agqf_oed_quality_power,
        },
        "adaptive_parameters": {
            "coverage_gain": args.adaptive_coverage_gain,
            "repair_gain": args.adaptive_repair_gain,
            "redundancy_gain": args.adaptive_redundancy_gain,
        },
        "repairability_parameters": {
            "stability_power": args.repairability_stability_power,
            "min_gate": args.repairability_min_gate,
            "penalty_weight": args.repairability_penalty_weight,
            "boundary_scale": args.repairability_boundary_scale,
            "quality_threshold": args.repairability_quality_threshold,
            "support_scale": args.repairability_support_scale,
            "delta_scale": args.repairability_delta_scale,
            "soft_mix": args.soft_repairability_mix,
            "soft_penalty": args.soft_repairability_penalty_weight,
            "soft_boundary_scale": args.soft_repairability_boundary_scale,
            "cause_repair_floor": args.cause_aware_repair_floor,
            "cause_coverage_gain": args.cause_aware_coverage_gain,
            "cause_penalty": args.cause_aware_penalty_weight,
            "cause_boundary_scale": args.cause_aware_boundary_scale,
        },
        "initial_voxels": len(initial_stats),
        "initial_mean_quality": mean_quality(initial_qmap),
        "methods": {},
    }

    selected_rows = []
    for method in args.methods:
        selected = greedy_select(
            method,
            candidate_footprints,
            initial_keys,
            initial_stats,
            initial_qmap,
            args,
            args.budget,
            args.seed,
        )
        metrics = evaluate_selection(selected, initial_frames, initial_keys, initial_qmap, args)
        metrics["new_voxels"] = metrics["total_voxels"] - len(initial_stats)
        metrics["quality_gain"] = metrics["mean_quality"] - mean_quality(initial_qmap)
        results["methods"][method] = metrics
        for rank, footprint in enumerate(selected, start=1):
            selected_rows.append({
                "method": method,
                "rank": rank,
                "agent": footprint.frame.agent,
                "frame_id": footprint.frame.frame_id,
                "visible_voxels": len(footprint.keys),
                "boundary_mass": footprint.boundary_mass,
            })

    results["runtime_seconds"] = time.perf_counter() - start_time

    with (args.output / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    with (args.output / "selected_views.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(selected_rows[0].keys()))
        writer.writeheader()
        writer.writerows(selected_rows)

    write_quality_ply(args.output / "quality_voxels_initial.ply", initial_qmap, args.voxel_size)

    best = max(
        results["methods"].items(),
        key=lambda kv: (kv[1]["planning_utility_proxy"], kv[1]["new_voxels"]),
    )
    with (args.output / "summary.md").open("w", encoding="utf-8") as f:
        f.write("# GQF View Selection Summary\n\n")
        f.write(f"Scene: `{args.scene}`\n\n")
        f.write(f"Initial frames: {len(initial_frames)}\n\n")
        f.write(f"Candidate frames: {len(candidate_frames)}\n\n")
        f.write(f"Initial voxels: {len(initial_stats)}\n\n")
        f.write(f"Initial mean quality: {mean_quality(initial_qmap):.4f}\n\n")
        f.write(f"Runtime: {results['runtime_seconds']:.1f} seconds\n\n")
        f.write(
            "Quality component weights: "
            f"view={args.quality_view_weight}, "
            f"angle={args.quality_angle_weight}, "
            f"depth={args.quality_depth_weight}, "
            f"color={args.quality_color_weight}, "
            f"boundary={args.quality_boundary_weight}\n\n"
        )
        f.write(
            "GQF weights: "
            f"unseen={args.qf_unseen_weight}, "
            f"low_quality={args.qf_low_quality_weight}, "
            f"boundary={args.qf_boundary_weight}, "
            f"angle={args.qf_angle_weight}, "
            f"redundancy={args.qf_redundancy_weight}\n\n"
        )
        f.write("| Method | New Voxels | Low-Q Revisited | Revisited Low-Q Gain | Boundary Mass | Utility | Redundancy |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for method, metrics in results["methods"].items():
            f.write(
                f"| {method} | {metrics['new_voxels']} | "
                f"{metrics['low_quality_revisited_voxels']} | "
                f"{metrics['revisited_low_quality_region_quality_gain']:.4f} | "
                f"{metrics['selected_boundary_mass']:.1f} | "
                f"{metrics['planning_utility_proxy']:.1f} | "
                f"{metrics['mean_pairwise_redundancy']:.4f} |\n"
            )
        f.write(f"\nBest by planning utility proxy: **{best[0]}**.\n")

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
