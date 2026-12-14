"""Fig 5: CoDEx-S equal-budget search strategy comparison (calls, discovery rate, entropy, MRR)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import (
    DEFAULT_OUT_DIR,
    PALETTE,
    REPO_ROOT,
    build_common_parser,
    print_saved,
    save_figure,
    setup_pub_style,
    style_axes,
)


@dataclass
class StrategyRow:
    label: str
    stats_path: str
    calls_k: float
    disc_rate: float
    entropy: float
    mrr: float
    color: str


# Verified Table 9 fallback data (CoDEx-S, unified KG-BERT 110M discriminator, N_max=200)
DEFAULT_STRATEGIES: tuple[StrategyRow, ...] = (
    StrategyRow(
        label="随机搜索",
        stats_path="MCTS/output/codex-s_rev/strategies/random/search_stats.json",
        calls_k=576.0,
        disc_rate=27.09,
        entropy=1.585,
        mrr=0.4507,
        color=PALETTE["steel"],
    ),
    StrategyRow(
        label="束搜索\n(W=3)",
        stats_path="MCTS/output/codex-s_rev/strategies/beam/search_stats.json",
        calls_k=575.7,
        disc_rate=27.43,
        entropy=1.360,
        mrr=0.4505,
        color=PALETTE["mint"],
    ),
    StrategyRow(
        label="贪心搜索",
        stats_path="MCTS/output/codex-s_rev/strategies/greedy/search_stats.json",
        calls_k=569.3,
        disc_rate=27.52,
        entropy=0.227,
        mrr=0.4473,
        color=PALETTE["coral"],
    ),
    StrategyRow(
        label="MCTS\n(本文)",
        stats_path="MCTS/output/codex-s_rev/mcts_kgbert_110m/search_stats.json",
        calls_k=303.7,
        disc_rate=38.43,
        entropy=1.585,
        mrr=0.4515,
        color=PALETTE["red"],
    ),
)


def _load_strategy_rows() -> list[StrategyRow]:
    """Read live search_stats.json when available, falling back cleanly to verified Table 9 values."""
    rows: list[StrategyRow] = []
    for item in DEFAULT_STRATEGIES:
        calls_k = item.calls_k
        disc_rate = item.disc_rate
        entropy = item.entropy
        p = REPO_ROOT / item.stats_path
        if p.is_file():
            with p.open(encoding="utf-8") as f:
                st = json.load(f)
            if "total_discriminator_calls" in st:
                calls_k = float(st["total_discriminator_calls"]) / 1000.0
            if "discovery_rate" in st:
                disc_rate = float(st["discovery_rate"]) * 100.0
            if "action_entropy" in st:
                entropy = float(st["action_entropy"])
        rows.append(
            StrategyRow(
                label=item.label,
                stats_path=item.stats_path,
                calls_k=calls_k,
                disc_rate=disc_rate,
                entropy=entropy,
                mrr=item.mrr,
                color=item.color,
            )
        )
    return rows


def plot(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    setup_pub_style()
    rows = _load_strategy_rows()

    labels = [r.label for r in rows]
    calls = [r.calls_k for r in rows]
    disc = [r.disc_rate for r in rows]
    entropy = [r.entropy for r in rows]
    mrr = [r.mrr for r in rows]
    colors = [r.color for r in rows]
    x = np.arange(len(rows))
    bar_w = 0.50

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8), dpi=dpi)

    # (a) Discriminator calls vs unique discovery rate
    bars1 = ax1.bar(
        x,
        calls,
        width=bar_w,
        color=colors,
        edgecolor="white",
        linewidth=0.6,
        label="判别器调用数 (×10³)",
    )
    for b, c in zip(bars1, calls):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            c + 12,
            f"{c:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#333333",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("判别器调用数 (×10³)")
    ax1.set_ylim(0, 740)
    style_axes(ax1, grid_axis="y", right_spine=True)
    ax1.set_title("(a) 判别调用成本与有效发现率", pad=8)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    line1 = ax1_r.plot(
        x,
        disc,
        color=PALETTE["navy"],
        linestyle="--",
        linewidth=2.0,
        marker="D",
        markersize=6.5,
        label="去重发现率 (%)",
    )
    for xi, d in zip(x, disc):
        dy = 10 if xi == len(x) - 1 else -16
        ax1_r.annotate(
            f"{d:.2f}%",
            (xi, d),
            textcoords="offset points",
            xytext=(0, dy),
            ha="center",
            fontsize=8.5,
            color=PALETTE["navy"],
            bbox={
                "boxstyle": "round,pad=0.15",
                "fc": "white",
                "ec": "none",
                "alpha": 0.85,
            },
        )
    ax1_r.set_ylabel("去重发现率 (%)", color=PALETTE["navy"])
    ax1_r.tick_params(axis="y", colors=PALETTE["navy"])
    ax1_r.set_ylim(20, 47)

    handles1 = [bars1, line1[0]]
    ax1.legend(
        handles1,
        ["判别器调用数 (×10³)", "去重发现率 (%)"],
        loc="upper left",
        framealpha=0.92,
        fontsize=8.5,
    )

    # (b) Action entropy vs downstream test MRR
    bars2 = ax2.bar(
        x,
        entropy,
        width=bar_w,
        color=colors,
        edgecolor="white",
        linewidth=0.6,
        label="动作熵 (bit)",
    )
    max_ent = float(np.log2(3))
    hline = ax2.axhline(
        max_ent,
        color="#475569",
        linestyle=":",
        linewidth=1.2,
        label="最大动作熵 log₂3 ≈ 1.585",
    )
    for b, h in zip(bars2, entropy):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h + 0.04,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#333333",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("动作熵 (bit)")
    ax2.set_ylim(0, 2.08)
    style_axes(ax2, grid_axis="y", right_spine=True)
    ax2.set_title("(b) 动作熵与下游测试 MRR", pad=8)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    line2 = ax2_r.plot(
        x,
        mrr,
        color=PALETTE["purple"],
        linewidth=2.0,
        marker="o",
        markersize=6.5,
        label="下游测试 MRR",
    )
    for xi, m in zip(x, mrr):
        dy = 13 if xi == 2 else -15
        ax2_r.annotate(
            f"{m:.4f}",
            (xi, m),
            textcoords="offset points",
            xytext=(0, dy),
            ha="center",
            fontsize=8.5,
            color=PALETTE["purple"],
            bbox={
                "boxstyle": "round,pad=0.15",
                "fc": "white",
                "ec": "none",
                "alpha": 0.85,
            },
        )
    ax2_r.set_ylabel("下游测试 MRR", color=PALETTE["purple"])
    ax2_r.tick_params(axis="y", colors=PALETTE["purple"])
    ax2_r.set_ylim(0.442, 0.4555)

    handles2 = [hline, bars2, line2[0]]
    ax2.legend(
        handles2,
        ["最大动作熵 log₂3 ≈ 1.585", "动作熵 (bit)", "下游测试 MRR"],
        loc="lower left",
        framealpha=0.92,
        fontsize=8.5,
    )

    fig.tight_layout(w_pad=2.4)
    return save_figure(
        fig, out_dir, "strategy_budget_entropy", formats=formats, dpi=dpi
    )


def main() -> None:
    args = build_common_parser(
        "Generate Fig 5: Equal-budget search strategy comparison"
    ).parse_args()
    print_saved(plot(out_dir=args.out_dir, formats=args.formats, dpi=args.dpi))


if __name__ == "__main__":
    main()
