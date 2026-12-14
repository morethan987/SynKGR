"""Fig 7: Stage-3 adaptive neighborhood attention KL deviation and mixed-neighborhood edge weights."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import (
    DEFAULT_OUT_DIR,
    REPO_ROOT,
    build_common_parser,
    print_saved,
    save_figure,
    setup_pub_style,
    style_axes,
)

DEFAULT_STATS_PATH = (
    REPO_ROOT / "loss_restraint_KGE_model/output/final_dual/attention_analysis_3ds.json"
)

# Verified statistics extracted directly from the 3 converged unified Stage-3 checkpoints
FALLBACK_STATS: dict[str, dict] = {
    "CoDEx-S": {
        "global_max_ratio_mean": 2.1244,
        "region_kl_median": {
            "original_only": 0.0400,
            "High": 0.0529,
            "Mid": 0.0428,
            "Low": 0.0490,
        },
        "mixed_edge_norm_weight_mean": {
            "orig": 1.0191,
            "aux_gt": 0.7767,
            "aux_unconf": 0.7726,
            "aux_low": 0.6714,
        },
    },
    "FB15k-237N": {
        "global_max_ratio_mean": 1.4650,
        "region_kl_median": {
            "original_only": 0.0194,
            "High": 0.0431,
            "Mid": 0.0296,
            "Low": 0.0325,
        },
        "mixed_edge_norm_weight_mean": {
            "orig": 1.0052,
            "aux_gt": 1.0037,
            "aux_unconf": 0.9323,
            "aux_low": 0.9103,
        },
    },
    "PrimeKG": {
        "global_max_ratio_mean": 1.6779,
        "region_kl_median": {
            "original_only": 0.0311,
            "High": 0.0324,
            "Mid": 0.0513,
            "Low": 0.0675,
        },
        "mixed_edge_norm_weight_mean": {
            "orig": 0.9964,
            "aux_gt": 1.2206,
            "aux_unconf": 1.0768,
            "aux_low": 1.0555,
        },
    },
}

DATASETS = ("CoDEx-S", "FB15k-237N", "PrimeKG")

REGION_SPECS = (
    ("original_only", "仅原始边邻域", "#BAC3CE", "#5E6B78"),
    ("High", "高置信辅助邻域", "#72A494", "#3E6B5D"),
    ("Mid", "中置信辅助邻域", "#5E84AD", "#3A5778"),
    ("Low", "低置信辅助邻域", "#C2665E", "#8A3E37"),
)

EDGE_SPECS = (
    ("orig", "干净原始边", "#5E84AD", "#3A5778"),
    ("aux_gt", "辅助真值命中边", "#649B89", "#376657"),
    ("aux_unconf", "辅助未确认边", "#CFA065", "#8A612D"),
    ("aux_low", "低置信辅助边", "#C2665E", "#8A3E37"),
)


def _load_stats(stats_path: Path) -> dict[str, dict]:
    if stats_path.is_file():
        return json.loads(stats_path.read_text(encoding="utf-8"))
    return FALLBACK_STATS


def plot(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
    stats_path: Path = DEFAULT_STATS_PATH,
) -> list[Path]:
    setup_pub_style()
    stats = _load_stats(stats_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.05), dpi=dpi)
    x = np.arange(len(DATASETS))
    n = 4
    w = 0.19
    offsets = (np.arange(n) - (n - 1) / 2.0) * w

    # (a) Per-node neighborhood attention KL divergence from uniform (median; KL=0 is uniform baseline)
    for offset, (key, label, color, txt_color) in zip(offsets, REGION_SPECS):
        vals = [float(stats[ds]["region_kl_median"][key]) for ds in DATASETS]
        bars = ax1.bar(
            x + offset,
            vals,
            width=w,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            label=label,
        )
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.0016,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=txt_color,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(list(DATASETS))
    ax1.set_ylim(0.0, 0.082)
    ax1.set_ylabel("邻域注意力 KL 偏离度（中位数）")
    ax1.set_title("(a) 节点级邻域注意力偏离度（相对均匀分布）", pad=8)
    style_axes(ax1, grid_axis="y")
    ax1.legend(loc="upper left", ncol=2, framealpha=0.92, fontsize=8.3)

    # (b) Mixed-neighborhood edge-level relative weight shift: (alpha * deg - 1) * 100%
    ax2.axhline(0.0, color="#475569", linestyle="--", linewidth=1.0, zorder=1, label="均匀聚合基线 (0%)")
    for offset, (key, label, color, txt_color) in zip(offsets, EDGE_SPECS):
        vals = [(float(stats[ds]["mixed_edge_norm_weight_mean"][key]) - 1.0) * 100.0 for ds in DATASETS]
        bars = ax2.bar(
            x + offset,
            vals,
            width=w,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
            label=label,
        )
        for bar, v in zip(bars, vals):
            if v >= 0:
                y_txt, va = v + 1.4, "bottom"
            else:
                y_txt, va = v - 1.4, "top"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                y_txt,
                f"{v:+.1f}%",
                ha="center",
                va=va,
                fontsize=7.2,
                color=txt_color,
                zorder=5,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(list(DATASETS))
    ax2.set_ylim(-42.0, 34.0)
    ax2.set_ylabel("相对均匀聚合的边级权重增减幅 (%)")
    ax2.set_title("(b) 混合邻域内不同类型边的权重增强/抑制幅度", pad=8)
    style_axes(ax2, grid_axis="y")
    ax2.legend(loc="lower right", ncol=2, framealpha=0.92, fontsize=8.1)

    fig.tight_layout(w_pad=2.4)
    return save_figure(fig, out_dir, "attention_deviation_3ds", formats=formats, dpi=dpi)


def main() -> None:
    parser = build_common_parser(
        "Generate Fig 7: Stage-3 adaptive neighborhood attention deviation & edge weight allocation"
    )
    parser.add_argument("--stats-json", type=Path, default=DEFAULT_STATS_PATH)
    args = parser.parse_args()
    print_saved(plot(out_dir=args.out_dir, formats=args.formats, dpi=args.dpi, stats_path=args.stats_json))


if __name__ == "__main__":
    main()
