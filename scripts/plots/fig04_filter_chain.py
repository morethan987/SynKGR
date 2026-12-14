"""Fig 4: Stage-2 multi-view filter chain posterior density lift and two-stage attribution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import (
    DEFAULT_OUT_DIR,
    PALETTE,
    build_common_parser,
    print_saved,
    save_figure,
    setup_pub_style,
    style_axes,
)


@dataclass(frozen=True)
class LiftSeries:
    name: str
    values: tuple[float, ...]
    color: str
    marker: str
    d0: float
    chain: float
    rel_note: str


# Verified Table 8 values (valid-set unseen queries, depth D0 -> D4)
DEPTH_LABELS = ["D0\n(类型约束)", "D1", "D2", "D3", "D4\n(叶节点)"]
LIFT_SERIES: tuple[LiftSeries, ...] = (
    LiftSeries(
        name="CoDEx-S",
        values=(24.6, 29.9, 34.9, 41.3, 49.1),
        color=PALETTE["blue"],
        marker="o",
        d0=24.6,
        chain=2.00,
        rel_note="CoDEx-S\n(42 关系)",
    ),
    LiftSeries(
        name="FB15k-237N",
        values=(93.1, 115.4, 145.4, 179.2, 231.4),
        color=PALETTE["crimson"],
        marker="s",
        d0=93.1,
        chain=2.49,
        rel_note="FB15k-237N\n(93 关系)",
    ),
    LiftSeries(
        name="PrimeKG",
        values=(4.2, 11.2, 28.0, 57.6, 105.7),
        color=PALETTE["green"],
        marker="D",
        d0=4.2,
        chain=25.48,
        rel_note="PrimeKG\n(11 类关系)",
    ),
)


def plot(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    setup_pub_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8), dpi=dpi)

    # (a) Per-depth total posterior density lift (log scale)
    x = np.arange(len(DEPTH_LABELS))
    for spec in LIFT_SERIES:
        vals = spec.values
        ax1.plot(
            x,
            vals,
            marker=spec.marker,
            linewidth=2.0,
            markersize=6.0,
            color=spec.color,
            label=f"{spec.name}（总提升 {vals[-1]:.1f}×）",
        )
        d0_dy = -12 if spec.name == "PrimeKG" else 8
        ax1.annotate(
            f"{vals[0]:.1f}×",
            (float(x[0]), vals[0]),
            textcoords="offset points",
            xytext=(0, d0_dy),
            ha="center",
            fontsize=8.5,
            color=spec.color,
        )
        ax1.annotate(
            f"{vals[-1]:.1f}×",
            (float(x[-1]), vals[-1]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            color=spec.color,
        )

    ax1.set_yscale("log")
    ax1.set_ylim(2.5, 420)
    ax1.set_xticks(x)
    ax1.set_xticklabels(DEPTH_LABELS)
    ax1.set_ylabel("后验密度总提升 κ（对数尺度）")
    ax1.set_title("(a) 过滤链逐层后验密度总提升（D0–D4）", pad=8)
    style_axes(ax1, grid_axis="both")
    ax1.legend(loc="lower right", framealpha=0.92, fontsize=8.8)

    # (b) Two-stage attribution: D0 schema pruning vs D1-D4 filter-chain lift
    x2 = np.arange(len(LIFT_SERIES))
    w = 0.34
    d0_vals = [s.d0 for s in LIFT_SERIES]
    chain_vals = [s.chain for s in LIFT_SERIES]

    b1 = ax2.bar(
        x2 - w / 2,
        d0_vals,
        width=w,
        color="#6B8EB3",
        edgecolor="white",
        linewidth=0.6,
        label="D0 模式剪枝增益",
    )
    b2 = ax2.bar(
        x2 + w / 2,
        chain_vals,
        width=w,
        color="#CFA065",
        edgecolor="white",
        linewidth=0.6,
        label="D1–D4 过滤链提纯增益",
    )

    for bar, val in zip(b1, d0_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.12,
            f"{val:.1f}×",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#3E5D7A",
        )
    for bar, val in zip(b2, chain_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.12,
            f"{val:.2f}×",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#8C6234",
        )

    ax2.set_yscale("log")
    ax2.set_ylim(1.0, 220)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([s.rel_note for s in LIFT_SERIES])
    ax2.set_ylabel("密度提升倍数（对数尺度）")
    ax2.set_title("(b) 两阶段后验密度提升归因分解", pad=8)
    style_axes(ax2, grid_axis="y")
    ax2.legend(loc="upper right", framealpha=0.92, fontsize=8.8)

    fig.tight_layout(w_pad=2.4)
    return save_figure(fig, out_dir, "filter_chain_lift_3ds", formats=formats, dpi=dpi)


def main() -> None:
    args = build_common_parser("Generate Fig 4: Stage-2 filter chain lift across 3 datasets").parse_args()
    print_saved(plot(out_dir=args.out_dir, formats=args.formats, dpi=args.dpi))


if __name__ == "__main__":
    main()
