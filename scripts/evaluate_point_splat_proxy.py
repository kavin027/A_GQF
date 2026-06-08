"""Evaluate selected-view support with a lightweight point-splat proxy.

This is a fast diagnostic for exported closed-loop splits. It projects the
unoptimized RGB-D support points into held-out cameras with a z-buffer and
reports photometric support metrics. It is not a replacement for trained 3DGS,
but it is useful when gsplat training is unavailable.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--save-renders", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_transforms(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header_end = lines.index("end_header")
    points = []
    colors = []
    for line in lines[header_end + 1 :]:
        vals = line.split()
        if len(vals) < 6:
            continue
        points.append([float(vals[0]), float(vals[1]), float(vals[2])])
        colors.append([int(vals[3]), int(vals[4]), int(vals[5])])
    return np.asarray(points, dtype=np.float32), np.asarray(colors, dtype=np.float32) / 255.0


def depth_mask(path: Path, width: int, height: int, depth_scale: float, max_depth: float) -> np.ndarray:
    arr = np.asarray(Image.open(path), dtype=np.float32) / float(depth_scale)
    mask = (arr > 0.0) & (arr < float(max_depth))
    if mask.shape != (height, width):
        mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
        mask_img = mask_img.resize((width, height), Image.Resampling.NEAREST)
        mask = np.asarray(mask_img) > 0
    return mask


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def psnr_from_mse(mse: float) -> float:
    return -10.0 * math.log10(max(mse, 1.0e-12))


def render_points(
    points: np.ndarray,
    colors: np.ndarray,
    c2w: np.ndarray,
    meta: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    width = int(meta["w"])
    height = int(meta["h"])
    fx = float(meta["fl_x"])
    fy = float(meta["fl_y"])
    cx = float(meta["cx"])
    cy = float(meta["cy"])
    max_depth = float(meta.get("max_depth", 5.0))

    ones = np.ones((len(points), 1), dtype=np.float32)
    homo = np.concatenate([points, ones], axis=1)
    w2c = np.linalg.inv(c2w.astype(np.float32))
    cam = (w2c @ homo.T).T[:, :3]
    z = cam[:, 2]
    valid = (z > 1.0e-4) & (z < max_depth)
    if not np.any(valid):
        return np.zeros((height, width, 3), dtype=np.float32), np.zeros((height, width), dtype=bool)

    cam = cam[valid]
    z = z[valid]
    rgb = colors[valid]
    x = np.rint(fx * cam[:, 0] / z + cx).astype(np.int32)
    y = np.rint(fy * cam[:, 1] / z + cy).astype(np.int32)
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    if not np.any(inside):
        return np.zeros((height, width, 3), dtype=np.float32), np.zeros((height, width), dtype=bool)

    x = x[inside]
    y = y[inside]
    z = z[inside]
    rgb = rgb[inside]
    pix = y * width + x
    order = np.argsort(z, kind="mergesort")
    pix_sorted = pix[order]
    _, first = np.unique(pix_sorted, return_index=True)
    chosen = order[first]

    image = np.zeros((height, width, 3), dtype=np.float32)
    mask = np.zeros((height, width), dtype=bool)
    image[y[chosen], x[chosen]] = rgb[chosen]
    mask[y[chosen], x[chosen]] = True
    return image, mask


def lpips_model(device: str):
    try:
        import torch
        import lpips  # type: ignore

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        return torch, lpips.LPIPS(net="alex").to(device).eval(), device
    except Exception:
        return None, None, "cpu"


def lpips_score(torch, model, device: str, render: np.ndarray, target: np.ndarray) -> float:
    if torch is None or model is None:
        return float("nan")
    with torch.no_grad():
        r = torch.from_numpy(render).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
        t = torch.from_numpy(target).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
        return float(model(r, t).mean().detach().cpu())


def save_comparison(render: np.ndarray, target: np.ndarray, path: Path) -> None:
    err = np.mean(np.abs(render - target), axis=2)
    err_rgb = np.stack([err, np.zeros_like(err), 1.0 - err], axis=2).clip(0.0, 1.0)
    canvas = np.concatenate([target, render, err_rgb], axis=1)
    Image.fromarray((canvas.clip(0.0, 1.0) * 255.0).astype(np.uint8)).save(path)


def evaluate_method(root: Path, method: str, torch, lpips_net, device: str, save_renders: int) -> dict[str, Any]:
    split_dir = root / method
    meta = load_transforms(split_dir / "transforms_test.json")
    points, colors = read_ply(split_dir / "init_points.ply")
    rows = []
    render_dir = split_dir / "point_splat_proxy"
    render_dir.mkdir(parents=True, exist_ok=True)

    for idx, frame in enumerate(meta["frames"]):
        target = load_rgb(split_dir / frame["file_path"])
        gt_mask = depth_mask(
            split_dir / frame["depth_path"],
            int(meta["w"]),
            int(meta["h"]),
            float(meta.get("depth_scale", 6553.5)),
            float(meta.get("max_depth", 5.0)),
        )
        render, render_mask = render_points(points, colors, np.asarray(frame["transform_matrix"]), meta)
        eval_mask = gt_mask
        observed_mask = gt_mask & render_mask

        full_diff = (render - target)[eval_mask]
        obs_diff = (render - target)[observed_mask]
        full_mse = float(np.mean(full_diff * full_diff)) if full_diff.size else float("nan")
        obs_mse = float(np.mean(obs_diff * obs_diff)) if obs_diff.size else float("nan")
        full_l1 = float(np.mean(np.abs(full_diff))) if full_diff.size else float("nan")
        obs_l1 = float(np.mean(np.abs(obs_diff))) if obs_diff.size else float("nan")
        coverage = float(np.count_nonzero(observed_mask) / max(1, np.count_nonzero(gt_mask)))
        rows.append(
            {
                "method": method,
                "idx": idx,
                "agent": frame.get("agent", ""),
                "frame_id": frame.get("frame_id", -1),
                "coverage": coverage,
                "masked_psnr": psnr_from_mse(full_mse) if math.isfinite(full_mse) else float("nan"),
                "observed_psnr": psnr_from_mse(obs_mse) if math.isfinite(obs_mse) else float("nan"),
                "masked_l1": full_l1,
                "observed_l1": obs_l1,
                "lpips": lpips_score(torch, lpips_net, device, render, target),
            }
        )
        if idx < save_renders:
            save_comparison(render, target, render_dir / f"test_{idx:03d}_comparison.png")

    summary: dict[str, Any] = {"method": method, "test_views": len(rows), "points": len(points)}
    for key in ["coverage", "masked_psnr", "observed_psnr", "masked_l1", "observed_l1", "lpips"]:
        vals = [float(row[key]) for row in rows if math.isfinite(float(row[key]))]
        summary[key] = float(np.mean(vals)) if vals else float("nan")

    with (render_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["method"])
        writer.writeheader()
        writer.writerows(rows)
    (render_dir / "metrics.json").write_text(json.dumps({"summary": summary, "frames": rows}, indent=2), encoding="utf-8")
    return summary


def write_summary(root: Path, summaries: list[dict[str, Any]]) -> None:
    csv_path = root / "point_splat_proxy_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    headers = list(summaries[0].keys())
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in summaries:
        values = []
        for h in headers:
            value = row[h]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    md_path = root / "point_splat_proxy_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


def main() -> None:
    args = parse_args()
    torch, lpips_net, device = lpips_model(args.device)
    summaries = [
        evaluate_method(args.output_root, method, torch, lpips_net, device, args.save_renders)
        for method in args.methods
    ]
    write_summary(args.output_root, summaries)


if __name__ == "__main__":
    main()
