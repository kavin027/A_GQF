"""Train and evaluate a small gsplat model for one exported closed-loop split."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--save-renders", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init-scale", type=float, default=0.025)
    parser.add_argument("--init-opacity", type=float, default=0.4)
    parser.add_argument("--lr-means", type=float, default=1.0e-3)
    parser.add_argument("--lr-scales", type=float, default=5.0e-3)
    parser.add_argument("--lr-quats", type=float, default=1.0e-3)
    parser.add_argument("--lr-opacities", type=float, default=5.0e-2)
    parser.add_argument("--lr-colors", type=float, default=1.0e-2)
    parser.add_argument("--ssim-weight", type=float, default=0.15)
    parser.add_argument("--background", choices=["black"], default="black")
    parser.add_argument("--radius-clip", type=float, default=0.0)
    parser.add_argument("--checkpoint-name", default="model.pt")
    parser.add_argument("--max-train-views", type=int, default=0)
    parser.add_argument("--max-test-views", type=int, default=0)
    return parser.parse_args()


def require_torch_and_gsplat():
    try:
        import torch
        import torch.nn.functional as F
        from gsplat import rasterization
    except Exception as exc:  # pragma: no cover - depends on server env
        raise SystemExit(
            "This script requires PyTorch and gsplat. Install them in the experiment "
            "environment before running closed-loop training."
        ) from exc
    return torch, F, rasterization


def load_transforms(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_image(path: Path, torch, device: str):
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).to(device)


def load_depth_mask(path: Path, depth_scale: float, max_depth: float, width: int, height: int, torch, device: str):
    if not path.exists():
        return None
    arr = np.asarray(Image.open(path), dtype=np.float32) / float(depth_scale)
    mask = (arr > 0.0) & (arr < float(max_depth))
    if mask.shape != (height, width):
        mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
        mask_img = mask_img.resize((width, height), Image.Resampling.NEAREST)
        mask = np.asarray(mask_img) > 0
    return torch.from_numpy(mask).to(device)


def camera_matrix(data: dict[str, Any], torch, device: str):
    return torch.tensor(
        [
            [float(data["fl_x"]), 0.0, float(data["cx"])],
            [0.0, float(data["fl_y"]), float(data["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    )


def load_dataset(scene_dir: Path, split_name: str, torch, device: str, max_views: int = 0):
    data = load_transforms(scene_dir / f"transforms_{split_name}.json")
    frames = data["frames"]
    if max_views and len(frames) > max_views:
        frames = frames[:max_views]
    images = []
    masks = []
    viewmats = []
    for frame in frames:
        images.append(load_image(scene_dir / frame["file_path"], torch, device))
        depth_path = scene_dir / frame.get("depth_path", "")
        masks.append(
            load_depth_mask(
                depth_path,
                data.get("depth_scale", 6553.5),
                data.get("max_depth", 5.0),
                int(data["w"]),
                int(data["h"]),
                torch,
                device,
            )
        )
        c2w = torch.tensor(frame["transform_matrix"], dtype=torch.float32, device=device)
        viewmats.append(torch.linalg.inv(c2w))
    return {
        "meta": data,
        "frames": frames,
        "images": images,
        "masks": masks,
        "viewmats": viewmats,
        "K": camera_matrix(data, torch, device),
        "width": int(data["w"]),
        "height": int(data["h"]),
    }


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


def logit_np(x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    x = np.clip(x, eps, 1.0 - eps)
    return np.log(x / (1.0 - x))


def logit_scalar(x: float, eps: float = 1e-4) -> float:
    x = max(eps, min(1.0 - eps, x))
    return math.log(x / (1.0 - x))


def make_model(scene_dir: Path, args: argparse.Namespace, torch, device: str):
    points, colors = read_ply(scene_dir / "init_points.ply")
    if len(points) == 0:
        raise ValueError(f"No points found in {scene_dir / 'init_points.ply'}")

    means = torch.nn.Parameter(torch.from_numpy(points).to(device))
    color_logits = torch.nn.Parameter(torch.from_numpy(logit_np(colors)).to(device))
    log_scales = torch.nn.Parameter(
        torch.full((len(points), 3), math.log(args.init_scale), dtype=torch.float32, device=device)
    )
    quat_init = torch.zeros((len(points), 4), dtype=torch.float32, device=device)
    quat_init[:, 0] = 1.0
    quat_raw = torch.nn.Parameter(quat_init)
    opacity_logits = torch.nn.Parameter(
        torch.full((len(points),), logit_scalar(args.init_opacity), dtype=torch.float32, device=device)
    )
    return {
        "means": means,
        "color_logits": color_logits,
        "log_scales": log_scales,
        "quat_raw": quat_raw,
        "opacity_logits": opacity_logits,
    }


def optimizer_for(model: dict[str, Any], args: argparse.Namespace, torch):
    return torch.optim.Adam(
        [
            {"params": [model["means"]], "lr": args.lr_means},
            {"params": [model["log_scales"]], "lr": args.lr_scales},
            {"params": [model["quat_raw"]], "lr": args.lr_quats},
            {"params": [model["opacity_logits"]], "lr": args.lr_opacities},
            {"params": [model["color_logits"]], "lr": args.lr_colors},
        ],
        eps=1e-15,
    )


def render_view(model: dict[str, Any], dataset: dict[str, Any], idx: int, args: argparse.Namespace, torch, F, rasterization):
    viewmat = dataset["viewmats"][idx].unsqueeze(0)
    K = dataset["K"].unsqueeze(0)
    quats = F.normalize(model["quat_raw"], dim=-1)
    scales = torch.exp(model["log_scales"])
    opacities = torch.sigmoid(model["opacity_logits"])
    colors = torch.sigmoid(model["color_logits"])
    if args.background != "black":
        raise ValueError("gsplat closed-loop training currently supports --background black only.")
    kwargs = {
        "means": model["means"],
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "colors": colors,
        "viewmats": viewmat,
        "Ks": K,
        "width": dataset["width"],
        "height": dataset["height"],
        "render_mode": "RGB",
        "radius_clip": args.radius_clip,
        "packed": True,
    }
    try:
        rendered, alphas, _meta = rasterization(**kwargs)
    except TypeError:
        kwargs.pop("radius_clip", None)
        try:
            rendered, alphas, _meta = rasterization(**kwargs)
        except TypeError:
            kwargs.pop("packed", None)
            rendered, alphas, _meta = rasterization(**kwargs)
    return rendered[0, ..., :3].clamp(0.0, 1.0), alphas[0, ..., 0].clamp(0.0, 1.0)


def gaussian_window(window_size: int, sigma: float, channels: int, torch, device: str):
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g = g / g.sum()
    window_2d = (g[:, None] @ g[None, :]).expand(channels, 1, window_size, window_size)
    return window_2d


def ssim_torch(img1, img2, torch, F) -> Any:
    x = img1.permute(2, 0, 1).unsqueeze(0)
    y = img2.permute(2, 0, 1).unsqueeze(0)
    channels = x.shape[1]
    window = gaussian_window(11, 1.5, channels, torch, x.device)
    pad = 5
    mu_x = F.conv2d(x, window, padding=pad, groups=channels)
    mu_y = F.conv2d(y, window, padding=pad, groups=channels)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = F.conv2d(x * x, window, padding=pad, groups=channels) - mu_x2
    sigma_y2 = F.conv2d(y * y, window, padding=pad, groups=channels) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=channels) - mu_xy
    c1 = 0.01**2
    c2 = 0.03**2
    value = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2))
    return value.mean()


def psnr_from_mse(mse: float) -> float:
    return -10.0 * math.log10(max(mse, 1e-12))


def masked_mse(render, target, mask, torch) -> float:
    if mask is None:
        return float(torch.mean((render - target) ** 2).detach().cpu())
    if mask.sum() == 0:
        return float("nan")
    diff = (render - target)[mask]
    return float(torch.mean(diff * diff).detach().cpu())


def save_image(tensor, path: Path) -> None:
    arr = (tensor.detach().cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(arr).save(path)


def save_comparison(render, target, path: Path) -> None:
    render_np = render.detach().cpu().numpy().clip(0.0, 1.0)
    target_np = target.detach().cpu().numpy().clip(0.0, 1.0)
    err = np.mean(np.abs(render_np - target_np), axis=2)
    err_rgb = np.stack([err, np.zeros_like(err), 1.0 - err], axis=2).clip(0.0, 1.0)
    canvas = np.concatenate([target_np, render_np, err_rgb], axis=1)
    Image.fromarray((canvas * 255.0).astype(np.uint8)).save(path)


def maybe_lpips(device: str):
    try:
        import lpips  # type: ignore

        return lpips.LPIPS(net="alex").to(device).eval()
    except Exception:
        return None


def lpips_score(model, render, target, torch) -> float:
    if model is None:
        return float("nan")
    with torch.no_grad():
        r = render.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        t = target.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        return float(model(r, t).mean().detach().cpu())


def evaluate(model: dict[str, Any], dataset: dict[str, Any], args: argparse.Namespace, torch, F, rasterization, output_dir: Path):
    lpips_model = maybe_lpips(args.device)
    rows = []
    render_dir = output_dir / "renders"
    render_dir.mkdir(parents=True, exist_ok=True)
    for idx, frame in enumerate(dataset["frames"]):
        with torch.no_grad():
            render, alpha = render_view(model, dataset, idx, args, torch, F, rasterization)
            target = dataset["images"][idx]
            mask = dataset["masks"][idx]
            mse = float(torch.mean((render - target) ** 2).detach().cpu())
            m_mse = masked_mse(render, target, mask, torch)
            ssim = float(ssim_torch(render, target, torch, F).detach().cpu())
            row = {
                "idx": idx,
                "agent": frame.get("agent", ""),
                "frame_id": frame.get("frame_id", -1),
                "psnr": psnr_from_mse(mse),
                "ssim": ssim,
                "lpips": lpips_score(lpips_model, render, target, torch),
                "masked_psnr": psnr_from_mse(m_mse) if math.isfinite(m_mse) else float("nan"),
                "alpha_mean": float(alpha.mean().detach().cpu()),
            }
            rows.append(row)
            if idx < args.save_renders:
                save_comparison(render, target, render_dir / f"test_{idx:03d}_comparison.png")
                save_image(render, render_dir / f"test_{idx:03d}_render.png")

    summary: dict[str, float] = {}
    for key in ["psnr", "ssim", "lpips", "masked_psnr", "alpha_mean"]:
        vals = [row[key] for row in rows if math.isfinite(float(row[key]))]
        summary[key] = float(np.mean(vals)) if vals else float("nan")
    summary["test_views"] = float(len(rows))
    return summary, rows


def save_checkpoint(model: dict[str, Any], path: Path, torch) -> None:
    payload = {key: value.detach().cpu() for key, value in model.items()}
    torch.save(payload, path)


def write_metrics(output_dir: Path, summary: dict[str, float], rows: list[dict[str, Any]]) -> None:
    (output_dir / "metrics.json").write_text(json.dumps({"summary": summary, "frames": rows}, indent=2), encoding="utf-8")
    with (output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["idx"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    torch, F, rasterization = require_torch_and_gsplat()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Use --device cpu only for debugging small renders.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    output_dir = args.output_dir or (args.scene_dir / "gsplat_run")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_data = load_dataset(args.scene_dir, "train", torch, args.device, args.max_train_views)
    test_data = load_dataset(args.scene_dir, "test", torch, args.device, args.max_test_views)
    model = make_model(args.scene_dir, args, torch, args.device)
    optim = optimizer_for(model, args, torch)

    losses = []
    for step in range(1, args.iterations + 1):
        idx = random.randrange(len(train_data["images"]))
        render, _alpha = render_view(model, train_data, idx, args, torch, F, rasterization)
        target = train_data["images"][idx]
        l1 = torch.mean(torch.abs(render - target))
        ssim_loss = 1.0 - ssim_torch(render, target, torch, F)
        loss = (1.0 - args.ssim_weight) * l1 + args.ssim_weight * ssim_loss
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        losses.append(float(loss.detach().cpu()))
        if step == 1 or step % 100 == 0 or step == args.iterations:
            print(f"[{args.scene_dir.name}] iter {step:05d}/{args.iterations} loss={losses[-1]:.6f}")

    save_checkpoint(model, output_dir / args.checkpoint_name, torch)
    summary, rows = evaluate(model, test_data, args, torch, F, rasterization, output_dir)
    summary["iterations"] = float(args.iterations)
    summary["train_views"] = float(len(train_data["images"]))
    summary["gaussians"] = float(model["means"].shape[0])
    summary["final_loss"] = float(losses[-1]) if losses else float("nan")
    write_metrics(output_dir, summary, rows)
    (output_dir / "losses.json").write_text(json.dumps(losses), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
