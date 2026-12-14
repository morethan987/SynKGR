"""Fig 7: Stratified entity-degree MRR (top) and scale-free relative MRR gain (bottom)."""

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

# Verified Table 12 values (unified 5 degree bins across all 3 benchmarks)
DEGREE_BINS = ["[0, 20)", "[20, 50)", "[50, 100)", "[100, 200)", "[200, ∞)"]

DATA = {
    "CoDEx-S": {
        "hake": [0.1232, 0.4119, 0.6416, 0.6940, 0.7487],
        "struct_base": [0.1295, 0.3606, 0.5521, 0.7087, 0.7838],
        "struct_syn": [0.1387, 0.3776, 0.5747, 0.7222, 0.7896],
        "sem_base": [0.1285, 0.3823, 0.6341, 0.7400, 0.8211],
        "full": [0.1477, 0.3961, 0.6092, 0.7305, 0.8293],
    },
    "FB15k-237N": {
        "hake": [0.1287, 0.2695, 0.4649, 0.6041, 0.7085],
        "struct_base": [0.1159, 0.2284, 0.4430, 0.6074, 0.7791],
        "struct_syn": [0.1237, 0.2390, 0.4430, 0.6161, 0.7872],
        "sem_base": [0.1868, 0.3014, 0.5337, 0.6594, 0.8305],
        "full": [0.1878, 0.3077, 0.5295, 0.6486, 0.8266],
    },
    "PrimeKG": {
        "hake": [0.2145, 0.5018, 0.6440, 0.6880, 0.7179],
        "struct_base": [0.2446, 0.5082, 0.6497, 0.7506, 0.8406],
        "struct_syn": [0.2694, 0.4999, 0.6501, 0.7423, 0.8374],
        "sem_base": [0.2976, 0.5209, 0.6698, 0.7607, 0.8442],
        "full": [0.3052, 0.5327, 0.6781, 0.7758, 0.8520],
    },
}

# Desaturated academic palette (Nature/Morandi style)
TOP_SERIES = [
    ("hake", "HAKE（外部强基线）", "#C99A63", "v", ":", 1.55),
    ("struct_base", "纯结构骨干", "#94A3B8", "o", "--", 1.50),
    ("struct_syn", "SynKGR（纯结构增强）", "#649B89", "s", "-.", 1.60),
    ("sem_base", "离线语义骨干", "#547BA5", "^", "--", 1.60),
    ("full", "SynKGR（完整模型）", "#BD5D55", "D", "-", 2.05),
]


def _load_hake_bins(ds_name: str, fallback: list[float]) -> list[float]:
    report = REPO_ROOT / "openke" / "output" / ds_name / "hake_degree_eval.json"
    if report.is_file():
        payload = json.loads(report.read_text(encoding="utf-8"))
        bins = payload.get("test", {}).get("degree_bin_list")
        if isinstance(bins, list) and len(bins) == len(DEGREE_BINS):
            return [float(v) for v in bins]
    return fallback


def plot(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    setup_pub_style()
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.4), dpi=dpi, sharex="col")
    x = np.arange(len(DEGREE_BINS))
    bar_w = 0.36
    sub_tags = ["(a)", "(b)", "(c)"]

    for col, (ds_name, raw_vals) in enumerate(DATA.items()):
        vals = dict(raw_vals)
        vals["hake"] = _load_hake_bins(ds_name, raw_vals["hake"])

        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        # Top row: absolute MRR across degree bins
        for key, label, color, marker, ls, lw in TOP_SERIES:
            ax_top.plot(
                x,
                vals[key],
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=lw,
                markersize=5.2,
                label=label,
            )
        ax_top.set_title(f"{sub_tags[col]} {ds_name}", pad=8)
        ax_top.set_ylim(0.05, 0.94)
        if col == 0:
            ax_top.set_ylabel("测试 MRR")
        style_axes(ax_top, grid_axis="both")

        # Bottom row: scale-free relative MRR gain (%) = (full - base) / base * 100
        full = np.asarray(vals["full"])
        hake = np.asarray(vals["hake"])
        struct = np.asarray(vals["struct_base"])
        rel_hake = (full - hake) / hake * 100.0
        rel_struct = (full - struct) / struct * 100.0

        b1 = ax_bot.bar(
            x - bar_w / 2,
            rel_hake,
            width=bar_w,
            color="#6F94B8",
            edgecolor="white",
            linewidth=0.6,
            label="相对 HAKE（外部强基线）",
        )
        b2 = ax_bot.bar(
            x + bar_w / 2,
            rel_struct,
            width=bar_w,
            color="#C46B62",
            edgecolor="white",
            linewidth=0.6,
            label="相对纯结构骨干",
        )

        ymax = max(float(rel_hake.max()), float(rel_struct.max()))
        ymin = min(0.0, float(rel_hake.min()), float(rel_struct.min()))
        y_pad_top = ymax * 0.24
        y_pad_bot = abs(ymin) * 0.55 if ymin < 0 else 0.0
        ax_bot.set_ylim(ymin - y_pad_bot, ymax + y_pad_top)
        if ymin < 0:
            ax_bot.axhline(0.0, color="#64748B", linewidth=0.9, zorder=2)

        span = (ymax + y_pad_top) - (ymin - y_pad_bot)
        for bar, v in zip(b1, rel_hake):
            y_txt = v + span * 0.02 if v >= 0 else v - span * 0.025
            va = "bottom" if v >= 0 else "top"
            ax_bot.text(
                bar.get_x() + bar.get_width() / 2 - 0.03,
                y_txt,
                f"{v:+.1f}%",
                ha="center",
                va=va,
                fontsize=7.3,
                color="#3E5D7A",
                fontweight="bold" if v == rel_hake.max() else "normal",
            )
        for bar, v in zip(b2, rel_struct):
            y_txt = v + span * 0.02 if v >= 0 else v - span * 0.025
            va = "bottom" if v >= 0 else "top"
            ax_bot.text(
                bar.get_x() + bar.get_width() / 2 + 0.03,
                y_txt,
                f"{v:+.1f}%",
                ha="center",
                va=va,
                fontsize=7.3,
                color="#8F3F38",
                fontweight="bold" if v == rel_struct.max() else "normal",
            )

        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(DEGREE_BINS, rotation=12)
        ax_bot.set_xlabel("实体训练度数区间")
        if col == 0:
            ax_bot.set_ylabel("相对 MRR 提升率 (%)")
        style_axes(ax_bot, grid_axis="y")

    # Shared top and bottom legends
    h_top, l_top = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        h_top,
        l_top,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=5,
        framealpha=0.95,
        fontsize=8.8,
    )
    h_bot, l_bot = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        h_bot,
        l_bot,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.045),
        ncol=2,
        framealpha=0.95,
        fontsize=9.0,
    )

    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.94), w_pad=2.0, h_pad=1.6)
    return save_figure(fig, out_dir, "degree_bins_3ds", formats=formats, dpi=dpi)


def main() -> None:
    args = build_common_parser("Generate Fig 7: Stratified entity-degree MRR & relative gain").parse_args()
    print_saved(plot(out_dir=args.out_dir, formats=args.formats, dpi=args.dpi))


if __name__ == "__main__":
    main()
