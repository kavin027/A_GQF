"""Plot GQF budget curves from an aggregate CSV."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


METHOD_LABELS = {
    "uniform_trajectory": "Uniform",
    "coverage": "Coverage",
    "nbv_info_gain": "NBV-IG",
    "pop_gs_proxy": "POp-GS proxy",
    "agqf_oed": "A-GQF-OED",
    "distance_spread": "Distance",
    "quality_field": "GQF-static",
    "adaptive_quality_field": "GQF-adaptive",
}

PAPER_METHODS = [
    "coverage",
    "nbv_info_gain",
    "quality_field",
    "adaptive_quality_field",
]

METHOD_STYLES = {
    "coverage": {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
    "nbv_info_gain": {"color": "#ff7f0e", "marker": "s", "linestyle": "--"},
    "quality_field": {"color": "#2ca02c", "marker": "^", "linestyle": "-."},
    "adaptive_quality_field": {"color": "#d62728", "marker": "D", "linestyle": ":"},
}

METHOD_X_OFFSETS = {
    "coverage": -0.24,
    "nbv_info_gain": -0.08,
    "quality_field": 0.08,
    "adaptive_quality_field": 0.24,
}

METRICS = [
    ("new_voxels", "New voxels", "Coverage"),
    ("planning_utility_proxy", "Planning utility", "Utility"),
    ("low_quality_region_quality_gain", "Low-quality region gain", "Repair"),
    ("mean_pairwise_redundancy", "Pairwise redundancy", "Redundancy"),
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def as_float(row: dict[str, str], field: str) -> float:
    value = row.get(field, "")
    if value == "":
        return 0.0
    return float(value)


def plot(input_csv: Path, output_png: Path) -> None:
    rows = [
        row
        for row in read_rows(input_csv)
        if row["method"] in PAPER_METHODS
    ]
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["scene"], row["method"])].append(row)

    scenes = sorted({row["scene"] for row in rows})
    fig, axes = plt.subplots(len(scenes), len(METRICS), figsize=(16, 4.3 * len(scenes)), squeeze=False)
    legend_handles = []
    legend_labels = []

    for r, scene in enumerate(scenes):
        for c, (field, ylabel, title) in enumerate(METRICS):
            ax = axes[r][c]
            for method in PAPER_METHODS:
                label = METHOD_LABELS[method]
                method_rows = sorted(grouped.get((scene, method), []), key=lambda row: int(float(row["budget"])))
                if not method_rows:
                    continue
                xs = [int(float(row["budget"])) for row in method_rows]
                ys = [as_float(row, field) for row in method_rows]
                x_offset = METHOD_X_OFFSETS[method]
                xs_visible = [x + x_offset for x in xs]
                line, = ax.plot(
                    xs_visible,
                    ys,
                    linewidth=2.3,
                    markersize=5.6,
                    label=label,
                    **METHOD_STYLES[method],
                )
                if r == 0 and c == 0:
                    legend_handles.append(line)
                    legend_labels.append(label)
            ax.set_title(f"{scene}: {title}")
            ax.set_xlabel("Budget K")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.25)
            ax.set_xticks([4, 8, 12, 16, 24, 32])
            ax.set_xlim(3.2, 32.8)

    fig.legend(
        legend_handles,
        legend_labels,
        ncol=len(PAPER_METHODS),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        frameon=False,
        fontsize=11,
        columnspacing=1.5,
        handlelength=2.4,
    )
    fig.text(
        0.5,
        0.015,
        "Curves: coverage-only, NBV-style information gain, static quality field, and adaptive A-GQF. "
        "Markers are slightly offset along K only to reveal coincident curves.",
        ha="center",
        fontsize=9,
        color="#333333",
    )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.045, 1, 0.94))
    fig.savefig(output_png, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True, type=Path)
    parser.add_argument("--output-png", required=True, type=Path)
    args = parser.parse_args()
    plot(args.input_csv, args.output_png)
    print(f"Wrote {args.output_png}")


if __name__ == "__main__":
    main()
