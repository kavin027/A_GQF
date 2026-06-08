from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("outputs/gs_closed_loop/room0_K16"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("paper/pg2026_agqf/figures/closed_loop_3dgs_qualitative.png"),
    )
    parser.add_argument("--views", nargs="+", type=int, default=[0, 1])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["initial", "coverage", "nbv_info_gain", "pop_gs_proxy", "agqf"],
    )
    parser.add_argument(
        "--method-root",
        action="append",
        default=[],
        help="Optional METHOD=DIR override for methods stored outside --input-root.",
    )
    parser.add_argument("--panel-size", type=int, default=192)
    return parser.parse_args()


def load_triptych(path: Path, panel_size: int) -> list[Image.Image]:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    panel_width = width // 3
    panels = []
    for idx in range(3):
        crop = image.crop((idx * panel_width, 0, (idx + 1) * panel_width, height))
        panels.append(crop.resize((panel_size, panel_size), Image.Resampling.LANCZOS))
    return panels


def draw_label(draw, xy: tuple[int, int], text: str, fill=(20, 20, 20)) -> None:
    draw.text(xy, text, fill=fill)


def main() -> None:
    args = parse_args()
    from PIL import ImageDraw, ImageFont

    method_names = {
        "initial": "Initial",
        "coverage": "Coverage",
        "nbv_info_gain": "NBV-IG",
        "pop_gs_proxy": "POp-GS proxy",
        "agqf": "A-GQF-OED",
    }
    method_roots = {}
    for item in args.method_root:
        if "=" not in item:
            raise SystemExit(f"--method-root must be METHOD=DIR, got: {item}")
        method, root = item.split("=", 1)
        method_roots[method] = Path(root)

    sublabels = ["Target", "Render", "Error"]
    panel = args.panel_size
    gap = 10
    row_gap = 24
    label_w = 120
    top_h = 72
    sub_h = 24
    left = 18
    right = 18
    bottom = 18
    block_w = panel * 3 + gap * 2
    width = left + label_w + len(args.views) * block_w + (len(args.views) - 1) * 34 + right
    height = top_h + sub_h + len(args.methods) * panel + (len(args.methods) - 1) * row_gap + bottom

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 17)
        small = ImageFont.truetype("arial.ttf", 14)
        title_font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
        small = font
        title_font = font

    draw.text((left, 18), "Closed-loop 3DGS reconstruction on held-out views", fill=(10, 10, 10), font=title_font)

    x0 = left + label_w
    for view_idx, view in enumerate(args.views):
        block_x = x0 + view_idx * (block_w + 34)
        draw.text((block_x + block_w // 2 - 32, 47), f"View {view}", fill=(10, 10, 10), font=font)
        for col, label in enumerate(sublabels):
            x = block_x + col * (panel + gap) + panel // 2 - 24
            draw.text((x, top_h), label, fill=(40, 40, 40), font=small)

    for row_idx, method in enumerate(args.methods):
        y = top_h + sub_h + row_idx * (panel + row_gap)
        draw.text((left, y + panel // 2 - 10), method_names.get(method, method), fill=(10, 10, 10), font=font)
        for view_idx, view in enumerate(args.views):
            root = method_roots.get(method, args.input_root / method)
            path = root / "gsplat_run" / "renders" / f"test_{view:03d}_comparison.png"
            if not path.exists():
                raise FileNotFoundError(f"Missing render panel for {method}: {path}")
            panels = load_triptych(path, panel)
            block_x = x0 + view_idx * (block_w + 34)
            for col, crop in enumerate(panels):
                x = block_x + col * (panel + gap)
                canvas.paste(crop, (x, y))
                draw.rectangle((x, y, x + panel, y + panel), outline=(210, 210, 210), width=1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    pdf_path = args.output.with_suffix(".pdf")
    canvas.save(pdf_path, "PDF", resolution=150.0)
    print(f"Wrote {args.output}")
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
