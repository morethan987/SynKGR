"""Fig 9: Discriminator parameter scale vs 3-GPU search time (left) and latency-accuracy Pareto frontier (right)."""

from __future__ import annotations

import re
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


@dataclass(frozen=True)
class DiscriminatorPoint:
    label: str
    search_min_3gpu: float
    fallback_mean: float
    fallback_std: float
    color: str
    text_offset: tuple[float, float]
    ha: str
    log_paths: tuple[str, ...]


# Verified Table 16(a) (3-seed means & sample stds) + Table 17 (3x RTX 4090D parallel search times)
DISCRIMINATORS: tuple[DiscriminatorPoint, ...] = (
    DiscriminatorPoint(
        label="RotatE (2M)",
        search_min_3gpu=0.6,
        fallback_mean=0.4767,
        fallback_std=0.0025,
        color=PALETTE["slate"],
        text_offset=(12, 10),
        ha="left",
        log_paths=(
            "loss_restraint_KGE_model/output/final_dual/codex_rot2m_s41504/train.log",
            "loss_restraint_KGE_model/output/final_dual/codex_rot2m_s42/train.log",
            "loss_restraint_KGE_model/output/final_dual/codex_rot2m_s2025/train.log",
        ),
    ),
    DiscriminatorPoint(
        label="KG-BERT (110M)",
        search_min_3gpu=2.9,
        fallback_mean=0.4700,
        fallback_std=0.0016,
        color=PALETTE["orange"],
        text_offset=(10, -20),
        ha="left",
        log_paths=(
            "loss_restraint_KGE_model/output/final_dual/codex_kgbert_s41504/train.log",
            "loss_restraint_KGE_model/output/final_dual/codex_kgbert_s42/train.log",
            "loss_restraint_KGE_model/output/final_dual/codex_kgbert_s2025/train.log",
        ),
    ),
    DiscriminatorPoint(
        label="Qwen2.5 (1.5B)",
        search_min_3gpu=11.3,
        fallback_mean=0.4815,
        fallback_std=0.0031,
        color=PALETTE["blue"],
        text_offset=(-10, 26),
        ha="right",
        log_paths=(
            "loss_restraint_KGE_model/output/final_dual/codex_qwen_s41504/train.log",
            "loss_restraint_KGE_model/output/final_dual/codex_qwen_s42/train.log",
            "loss_restraint_KGE_model/output/final_dual/codex_qwen_s2025/train.log",
        ),
    ),
    DiscriminatorPoint(
        label="Alpaca (7B)",
        search_min_3gpu=26.4,
        fallback_mean=0.4820,
        fallback_std=0.0028,
        color=PALETTE["red"],
        text_offset=(-4, -36),
        ha="center",
        log_paths=(
            "loss_restraint_KGE_model/output/final_dual/codex_alpaca_s41504/train.log",
            "loss_restraint_KGE_model/output/final_dual/codex_alpaca_s42/train.log",
            "loss_restraint_KGE_model/output/final_dual/codex_alpaca_s2025/train.log",
        ),
    ),
)

SEM_BACKBONE_CODEX = 0.4719

# Verified Tables 5, 6, 17 online latency (ms/query, RTX 4090D) vs CoDEx-S MRR
PARETO_METHODS = [
    ("SynKGR (1.5B)", 0.0009, 0.4815, "*", 120, PALETTE["red"], (10, 8), "left"),
    ("离线语义骨干", 0.0009, 0.4719, "s", 42, PALETTE["blue"], (10, -14), "left"),
    ("CompGCN", 0.003, 0.395, "o", 38, PALETTE["slate"], (8, 5), "left"),
    ("SimKGC", 14.50, 0.364, "^", 44, PALETTE["orange"], (0, -16), "center"),
    ("HaSa", 48.0, 0.370, "v", 44, PALETTE["green"], (0, 10), "center"),
    ("SAT-Name", 440.0, 0.432, "P", 48, PALETTE["teal"], (-10, -14), "right"),
    ("SAT-Para", 576.0, 0.481, "X", 48, PALETTE["dark"], (0, 12), "center"),
    ("GPT-4", 1500.0, 0.232, "o", 40, "#94A3B8", (-8, 8), "right"),
]


def _resolve_stats(pt: DiscriminatorPoint) -> tuple[float, float]:
    paths = [REPO_ROOT / rel for rel in pt.log_paths]
    if all(p.is_file() for p in paths):
        vals = []
        for p in paths:
            m = re.findall(r"Final Test \| MRR:.*?Avg=([0-9.]+)", p.read_text(encoding="utf-8"))
            if m:
                vals.append(float(m[-1]))
        if len(vals) == len(paths):
            return float(np.mean(vals)), float(np.std(vals, ddof=1))
    return pt.fallback_mean, pt.fallback_std


def plot(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    setup_pub_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.85), dpi=dpi)

    # (a) Parameter scale vs 3-GPU parallel search wall time
    xs = [pt.search_min_3gpu for pt in DISCRIMINATORS]
    stats = [_resolve_stats(pt) for pt in DISCRIMINATORS]
    ys = [m for m, _ in stats]

    ax1.plot(xs, ys, color="#9CA3AF", linewidth=1.6, zorder=2)
    for pt, (mu, sd) in zip(DISCRIMINATORS, stats):
        ax1.errorbar(
            [pt.search_min_3gpu],
            [mu],
            yerr=[sd],
            fmt="o",
            color=pt.color,
            markersize=7.0,
            capsize=4,
            linewidth=1.5,
            zorder=4,
        )
        ax1.annotate(
            f"{pt.label}\n{mu:.4f}",
            xy=(pt.search_min_3gpu, mu),
            xytext=pt.text_offset,
            textcoords="offset points",
            ha=pt.ha,
            va="center",
            fontsize=8.6,
            color=pt.color,
        )

    ax1.axhline(
        SEM_BACKBONE_CODEX,
        color="#374151",
        linestyle="--",
        linewidth=1.3,
        label=f"离线语义骨干 ({SEM_BACKBONE_CODEX:.4f})",
    )
    ax1.set_xscale("log")
    ax1.set_xlim(0.35, 55)
    ax1.set_ylim(0.464, 0.491)
    ax1.set_xlabel("阶段二 3 卡并行搜索耗时 (min，对数尺度)")
    ax1.set_ylabel("CoDEx-S 测试 MRR（3 种子均值）")
    ax1.set_title("(a) 判别器参数规模与离线搜索开销", pad=8)
    style_axes(ax1, grid_axis="both")
    ax1.legend(loc="lower right", framealpha=0.92, fontsize=8.8)

    # (b) Online inference latency vs accuracy Pareto frontier
    ax2.plot(
        [0.0009, 576.0],
        [0.4815, 0.481],
        color=PALETTE["red"],
        linestyle="--",
        linewidth=1.5,
        alpha=0.85,
        label="帕累托前沿",
        zorder=2,
    )
    for name, lat, mrr, marker, size, color, offset, ha in PARETO_METHODS:
        ax2.scatter([lat], [mrr], marker=marker, s=size, color=color, zorder=4)
        ax2.annotate(
            name,
            xy=(lat, mrr),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.8,
            color=color,
        )

    ax2.set_xscale("log")
    ax2.set_xlim(3e-4, 4e3)
    ax2.set_ylim(0.20, 0.53)
    ax2.set_xlabel("单查询在线推理延迟 (ms，对数尺度)")
    ax2.set_ylabel("CoDEx-S 测试 MRR")
    ax2.set_title("(b) 在线推理延迟—精度帕累托前沿", pad=8)
    style_axes(ax2, grid_axis="both")
    ax2.legend(loc="lower left", framealpha=0.92, fontsize=8.8)

    fig.tight_layout(w_pad=2.5)
    return save_figure(fig, out_dir, "discriminator_scaling_pareto", formats=formats, dpi=dpi)


def main() -> None:
    args = build_common_parser("Generate Fig 9: Discriminator scale & latency-accuracy Pareto").parse_args()
    print_saved(plot(out_dir=args.out_dir, formats=args.formats, dpi=args.dpi))


if __name__ == "__main__":
    main()
