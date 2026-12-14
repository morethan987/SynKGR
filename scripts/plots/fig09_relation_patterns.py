"""Fig 8: FB15k-237N stratified MRR across 4 relation cardinalities and 5 logical patterns."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import (
    DEFAULT_OUT_DIR,
    build_common_parser,
    print_saved,
    save_figure,
    setup_pub_style,
    style_axes,
)

# Verified Tables 13 & 14 values (FB15k-237N, unified architecture)
CARD_LABELS = ["1-1", "1-N", "N-1", "N-N"]
CARD_DATA = {
    "纯结构骨干": [0.4586, 0.2857, 0.3683, 0.3062],
    "SynKGR（纯结构增强）": [0.4643, 0.2933, 0.3770, 0.3137],
    "离线语义骨干": [0.6472, 0.3175, 0.4702, 0.3527],
    "SynKGR（完整模型）": [0.6478, 0.3194, 0.4695, 0.3524],
}

PAT_LABELS = ["Sym", "Anti", "Inv", "Refl", "Comp"]
PAT_DATA = {
    "纯结构骨干": [0.9487, 0.3233, 0.3654, 0.7192, 0.4089],
    "SynKGR（纯结构增强）": [0.9536, 0.3313, 0.3791, 0.7172, 0.4191],
    "离线语义骨干": [1.0000, 0.3895, 0.4553, 0.8375, 0.4632],
    "SynKGR（完整模型）": [1.0000, 0.3893, 0.4568, 0.8354, 0.4646],
}

# Desaturated academic palette (calm gray / muted sage / muted steel blue / muted terracotta)
MODEL_COLORS = [
    ("纯结构骨干", "#BAC3CE"),
    ("SynKGR（纯结构增强）", "#72A494"),
    ("离线语义骨干", "#5E84AD"),
    ("SynKGR（完整模型）", "#C2665E"),
]


def _grouped_bars(ax: plt.Axes, labels: list[str], data: dict[str, list[float]]) -> None:
    x = np.arange(len(labels))
    n = len(MODEL_COLORS)
    w = 0.19
    offsets = (np.arange(n) - (n - 1) / 2.0) * w
    for offset, (name, color) in zip(offsets, MODEL_COLORS):
        ax.bar(
            x + offset,
            data[name],
            width=w,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            label=name,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("测试 MRR")
    style_axes(ax, grid_axis="y")
    ax.legend(loc="upper right", framealpha=0.92, fontsize=8.8)


def plot(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    setup_pub_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.85), dpi=dpi)

    _grouped_bars(ax1, CARD_LABELS, CARD_DATA)
    ax1.set_ylim(0, 0.78)
    ax1.set_title("(a) FB15k-237N 四类关系基数分层 MRR", pad=8)

    _grouped_bars(ax2, PAT_LABELS, PAT_DATA)
    ax2.set_ylim(0, 1.16)
    ax2.set_title("(b) FB15k-237N 五类复杂逻辑模式 MRR", pad=8)

    fig.tight_layout(w_pad=2.4)
    return save_figure(fig, out_dir, "relation_types_and_patterns", formats=formats, dpi=dpi)


def main() -> None:
    args = build_common_parser("Generate Fig 8: FB15k-237N relation cardinalities & logical patterns").parse_args()
    print_saved(plot(out_dir=args.out_dir, formats=args.formats, dpi=args.dpi))


if __name__ == "__main__":
    main()
