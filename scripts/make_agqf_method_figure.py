"""Create the A-GQF method overview figure for the PG2026 paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "pg2026_agqf" / "figures"


COLORS = {
    "ink": "#1f2933",
    "muted": "#5b6778",
    "line": "#9aa6b2",
    "blue": "#2f80ed",
    "cyan": "#2ab7ca",
    "green": "#2f9e44",
    "yellow": "#f2c94c",
    "orange": "#f2994a",
    "red": "#d94841",
    "purple": "#7b61ff",
    "panel": "#f7f9fc",
    "panel_edge": "#d8dee8",
}


def add_panel(ax, x, y, w, h, title, subtitle=None):
    panel = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.018,rounding_size=0.035",
        linewidth=1.1,
        edgecolor=COLORS["panel_edge"],
        facecolor=COLORS["panel"],
    )
    ax.add_patch(panel)
    ax.text(x + 0.04 * w, y + h - 0.10 * h, title, fontsize=10.5, weight="bold", color=COLORS["ink"])
    if subtitle:
        ax.text(x + 0.04 * w, y + h - 0.19 * h, subtitle, fontsize=7.5, color=COLORS["muted"])


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.35,
            color=COLORS["line"],
            shrinkA=4,
            shrinkB=4,
        )
    )


def camera(ax, x, y, s=1.0, color="#2f80ed", label=None):
    body = Rectangle((x - 0.055 * s, y - 0.035 * s), 0.11 * s, 0.07 * s, facecolor=color, edgecolor="white", lw=0.8)
    lens = Circle((x + 0.065 * s, y), 0.025 * s, facecolor=color, edgecolor="white", lw=0.8)
    frustum = Polygon(
        [
            (x + 0.085 * s, y + 0.018 * s),
            (x + 0.145 * s, y + 0.065 * s),
            (x + 0.145 * s, y - 0.065 * s),
            (x + 0.085 * s, y - 0.018 * s),
        ],
        closed=True,
        facecolor=color,
        alpha=0.14,
        edgecolor=color,
        lw=0.8,
    )
    ax.add_patch(frustum)
    ax.add_patch(body)
    ax.add_patch(lens)
    if label:
        ax.text(x, y - 0.085 * s, label, ha="center", va="top", fontsize=7, color=COLORS["muted"])


def mini_frame(ax, x, y, w, h, color, label):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="white", lw=1.0))
    ax.text(x + w / 2, y - 0.018, label, ha="center", va="top", fontsize=7, color=COLORS["muted"])


def voxel_cloud(ax, x, y, w, h, seed=0, improved=False, cols=7, rows=4, radius_scale=0.017):
    rng = np.random.default_rng(seed)
    xs = np.linspace(x + 0.08 * w, x + 0.9 * w, cols)
    ys = np.linspace(y + 0.15 * h, y + 0.72 * h, rows)
    for j, yy in enumerate(ys):
        for i, xx in enumerate(xs):
            jitter_x = rng.normal(0, 0.007 * w)
            jitter_y = rng.normal(0, 0.007 * h)
            base = (i + j) / 11.0
            if improved:
                q = min(1.0, 0.28 + 0.68 * base + 0.2 * rng.random())
            else:
                q = min(1.0, max(0.0, 0.12 + 0.78 * base + 0.25 * rng.normal()))
            color = quality_color(q)
            ax.add_patch(Circle((xx + jitter_x, yy + jitter_y), radius_scale * h, facecolor=color, edgecolor="white", lw=0.45))


def quality_color(q):
    red = np.array([217, 72, 65]) / 255.0
    yellow = np.array([242, 201, 76]) / 255.0
    green = np.array([47, 158, 68]) / 255.0
    if q < 0.5:
        t = q / 0.5
        c = red * (1 - t) + yellow * t
    else:
        t = (q - 0.5) / 0.5
        c = yellow * (1 - t) + green * t
    return c


def term_chip(ax, x, y, w, text, color):
    chip = FancyBboxPatch(
        (x, y),
        w,
        0.055,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=color,
        edgecolor="white",
        lw=0.8,
        alpha=0.95,
    )
    ax.add_patch(chip)
    ax.text(x + w / 2, y + 0.0275, text, ha="center", va="center", fontsize=7.2, color="white", weight="bold")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16.0, 4.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    panels = [
        (0.020, 0.15, 0.170, 0.74, "Initial capture", None),
        (0.215, 0.15, 0.175, 0.74, "Quality field", None),
        (0.415, 0.15, 0.180, 0.74, "Candidate views", None),
        (0.620, 0.15, 0.180, 0.74, "Quality + OED", None),
        (0.825, 0.15, 0.155, 0.74, "Selected views", None),
    ]
    for p in panels:
        add_panel(ax, *p)

    for (x, y, w, h, *_), (nx, ny, nw, nh, *__) in zip(panels[:-1], panels[1:]):
        arrow(ax, x + w + 0.01, y + h / 2, nx - 0.01, ny + nh / 2)

    # Panel 1: observations.
    x, y, w, h, *_ = panels[0]
    mini_frame(ax, x + 0.035, y + 0.45, 0.045, 0.13, COLORS["blue"], "RGB")
    mini_frame(ax, x + 0.09, y + 0.45, 0.045, 0.13, COLORS["orange"], "D")
    camera(ax, x + 0.07, y + 0.31, 0.9, COLORS["blue"], "agent 0")
    camera(ax, x + 0.11, y + 0.27, 0.65, COLORS["cyan"], "agent 1/2")
    ax.text(x + 0.04, y + 0.60, r"$D_0=\{I,Z,T,K\}$", fontsize=9, color=COLORS["ink"])

    # Panel 2: quality field.
    x, y, w, h, *_ = panels[1]
    voxel_cloud(ax, x + 0.02, y + 0.15, w * 0.86, h * 0.46, seed=3, cols=7, rows=4)
    ax.text(x + 0.045, y + 0.59, r"$Q(g)\in[0,1]$", fontsize=10, weight="bold", color=COLORS["ink"])
    ax.text(x + 0.045, y + 0.51, "view, angle, depth,\ncolor, boundary", fontsize=7.5, color=COLORS["muted"])
    ax.add_patch(Rectangle((x + 0.055, y + 0.105), 0.075, 0.014, facecolor=COLORS["red"], edgecolor="none"))
    ax.add_patch(Rectangle((x + 0.130, y + 0.105), 0.075, 0.014, facecolor=COLORS["yellow"], edgecolor="none"))
    ax.add_patch(Rectangle((x + 0.205, y + 0.105), 0.075, 0.014, facecolor=COLORS["green"], edgecolor="none"))
    ax.text(x + 0.055, y + 0.075, "low", fontsize=6.5, color=COLORS["muted"])
    ax.text(x + 0.250, y + 0.075, "high", fontsize=6.5, color=COLORS["muted"])

    # Panel 3: candidate footprints.
    x, y, w, h, *_ = panels[2]
    voxel_cloud(ax, x + 0.020, y + 0.115, w * 0.86, h * 0.40, seed=8, cols=7, rows=4)
    camera(ax, x + 0.050, y + 0.565, 0.65, COLORS["purple"], r"$v_1$")
    camera(ax, x + 0.096, y + 0.455, 0.65, COLORS["cyan"], r"$v_2$")
    camera(ax, x + 0.065, y + 0.345, 0.65, COLORS["green"], r"$v_3$")
    ax.text(x + 0.04, y + 0.600, r"$F(v)\subset\Omega$", fontsize=9, color=COLORS["ink"])
    for xx, yy, ww, hh, cc in [
        (x + 0.075, y + 0.285, 0.062, 0.070, COLORS["purple"]),
        (x + 0.112, y + 0.235, 0.058, 0.065, COLORS["cyan"]),
        (x + 0.048, y + 0.190, 0.066, 0.070, COLORS["green"]),
    ]:
        ax.add_patch(FancyBboxPatch((xx, yy), ww, hh, boxstyle="round,pad=0.004,rounding_size=0.02", facecolor=cc, alpha=0.16, edgecolor=cc, lw=1.0))

    # Panel 4: utility.
    x, y, w, h, *_ = panels[3]
    ax.text(x + 0.025, y + 0.61, r"$U_{\mathrm{QOED}}(v\mid S)$", fontsize=11, weight="bold", color=COLORS["ink"])
    ax.text(x + 0.026, y + 0.555, r"$R_0(g)^\eta\,\Delta_{\mathrm{oed}}$", fontsize=8.3, color=COLORS["muted"])
    term_chip(ax, x + 0.030, y + 0.455, 0.120, "OED gain", COLORS["blue"])
    term_chip(ax, x + 0.030, y + 0.372, 0.120, "quality", COLORS["red"])
    term_chip(ax, x + 0.030, y + 0.289, 0.120, "coverage", COLORS["purple"])
    term_chip(ax, x + 0.030, y + 0.206, 0.120, "boundary", COLORS["orange"])
    term_chip(ax, x + 0.030, y + 0.123, 0.120, "- overlap", COLORS["muted"])
    ax.text(x + 0.028, y + 0.070, r"$\eta=0.5$ nudges OED to weak regions", fontsize=7.0, color=COLORS["muted"])

    # Panel 5: output.
    x, y, w, h, *_ = panels[4]
    camera(ax, x + 0.045, y + 0.545, 0.62, COLORS["green"], r"$S_K$")
    camera(ax, x + 0.088, y + 0.455, 0.52, COLORS["green"])
    ax.text(x + 0.022, y + 0.610, r"$S_K=\arg\max J(S)$", fontsize=8.0, color=COLORS["ink"])
    voxel_cloud(ax, x + 0.015, y + 0.135, w * 0.86, h * 0.34, seed=12, improved=True, cols=6, rows=4, radius_scale=0.015)
    ax.text(x + 0.030, y + 0.080, "higher quality,\nless redundancy", fontsize=7.1, color=COLORS["muted"])

    fig.text(
        0.5,
        0.040,
        "A-GQF diagnoses weak support; A-GQF-OED spends new views where quality-weighted information is most useful.",
        ha="center",
        fontsize=10,
        color=COLORS["ink"],
    )

    fig.savefig(OUT_DIR / "agqf_method_overview.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "agqf_method_overview.png", dpi=240, bbox_inches="tight")
    print(OUT_DIR / "agqf_method_overview.pdf")
    print(OUT_DIR / "agqf_method_overview.png")


if __name__ == "__main__":
    main()
