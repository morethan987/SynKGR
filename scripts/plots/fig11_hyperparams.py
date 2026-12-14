"""Fig 10: Stage-3 (lambda_aux, sigma) heatmap on CoDEx-S and cross-dataset 3-seed sigma robustness."""

from __future__ import annotations

import re
from collections.abc import Sequence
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

# Verified 3x3 grid on CoDEx-S (seed=41504, E_w=20, Qwen2.5-1.5B)
LAMBDAS = [0.125, 0.250, 0.500]
SIGMAS = [0.5, 1.0, 1.5]
HEATMAP_MRR = np.array(
    [
        [0.4752, 0.4767, 0.4778],
        [0.4775, 0.4782, 0.4844],
        [0.4816, 0.4797, 0.4776],
    ]
)

# Verified 3-seed means & sample stds (ddof=1) across seeds {41504, 42, 2025}
SIGMA_LOG_GROUPS = {
    "codex": {
        0.5: [
            "loss_restraint_KGE_model/output/final_dual/codex_sig05_s41504/train.log",
            "loss_restraint_KGE_model/output/final_dual/codex_sig05_s42/train.log",
            "loss_restraint_KGE_model/output/final_dual/codex_sig05_s2025/train.log",
        ],
        1.0: [
            "loss_restraint_KGE_model/output/final_dual/codex_qwen_s41504/train.log",
            "loss_restraint_KGE_model/output/final_dual/codex_qwen_s42/train.log",
            "loss_restraint_KGE_model/output/final_dual/codex_qwen_s2025/train.log",
        ],
        1.5: [
            "loss_restraint_KGE_model/output/final_dual/codex_sig15_g0_s41504/train.log",
            "loss_restraint_KGE_model/output/final_dual/codex_sig15_g0_s42/train.log",
            "loss_restraint_KGE_model/output/final_dual/codex_sig15_g0_s2025/train.log",
        ],
    },
    "fb": {
        0.5: [
            "loss_restraint_KGE_model/output/final_dual/fb_sig05_s41504/train.log",
            "loss_restraint_KGE_model/output/final_dual/fb_sig05_s42/train.log",
            "loss_restraint_KGE_model/output/final_dual/fb_sig05_s2025/train.log",
        ],
        1.0: [
            "loss_restraint_KGE_model/output/dual_diraware/fb_l2_cf5_ew20_both/train.log",
            "loss_restraint_KGE_model/output/final_dual/fb_s42_p45/train.log",
            "loss_restraint_KGE_model/output/final_dual/fb_s2025/train.log",
        ],
        1.5: [
            "loss_restraint_KGE_model/output/final_dual/fb_sig15_s41504/train.log",
            "loss_restraint_KGE_model/output/final_dual/fb_sig15_s42/train.log",
            "loss_restraint_KGE_model/output/final_dual/fb_sig15_s2025/train.log",
        ],
    },
}

FALLBACK_SIGMA = {
    "codex": {
        0.5: (0.4788, 0.0029),
        1.0: (0.4815, 0.0031),
        1.5: (0.4850, 0.0035),
    },
    "fb": {
        0.5: (0.3929, 0.0024),
        1.0: (0.3937, 0.0027),
        1.5: (0.3947, 0.0022),
    },
}

SEM_BACKBONE_CODEX = 0.4719
SEM_BACKBONE_FB = 0.3934


def _load_sigma_stats(ds_key: str) -> tuple[list[float], list[float]]:
    means: list[float] = []
    stds: list[float] = []
    for sig in SIGMAS:
        paths = [REPO_ROOT / rel for rel in SIGMA_LOG_GROUPS[ds_key][sig]]
        if all(p.is_file() for p in paths):
            vals = []
            for p in paths:
                m = re.findall(r"Final Test \| MRR:.*?Avg=([0-9.]+)", p.read_text(encoding="utf-8"))
                if m:
                    vals.append(float(m[-1]))
            if len(vals) == len(paths):
                means.append(float(np.mean(vals)))
                stds.append(float(np.std(vals, ddof=1)))
                continue
        mu, sd = FALLBACK_SIGMA[ds_key][sig]
        means.append(mu)
        stds.append(sd)
    return means, stds


def plot(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    setup_pub_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.85), dpi=dpi)

    # (a) 3x3 heatmap on CoDEx-S (soft GnBu palette with clean white cell separators)
    im = ax1.imshow(HEATMAP_MRR, cmap="GnBu", vmin=0.4725, vmax=0.4875, aspect="auto")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_visible(False)
    ax1.spines["bottom"].set_visible(False)
    ax1.set_xticks(range(len(SIGMAS)))
    ax1.set_xticklabels([f"{s:.1f}" for s in SIGMAS])
    ax1.set_yticks(range(len(LAMBDAS)))
    ax1.set_yticklabels([f"{lam:.3f}" for lam in LAMBDAS])
    ax1.set_xticks(np.arange(-0.5, len(SIGMAS), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(LAMBDAS), 1), minor=True)
    ax1.grid(which="minor", color="white", linestyle="-", linewidth=2.0)
    ax1.tick_params(which="minor", bottom=False, left=False)
    ax1.set_xlabel("自适应截断带宽 σ")
    ax1.set_ylabel("辅助损失权重 λ")
    ax1.set_title("(a) CoDEx-S 上 (λ, σ) 联合敏感性", pad=8)

    best_val = float(HEATMAP_MRR.max())
    for i in range(len(LAMBDAS)):
        for j in range(len(SIGMAS)):
            v = float(HEATMAP_MRR[i, j])
            is_best = abs(v - best_val) < 1e-6
            txt_color = "white" if v >= 0.4820 else "#2D3748"
            ax1.text(
                j,
                i,
                f"{v:.4f}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9.5,
                fontweight="bold" if is_best else "normal",
            )

    cbar = fig.colorbar(im, ax=ax1, fraction=0.048, pad=0.04)
    cbar.set_label("测试 MRR", fontsize=9.5)

    # (b) Dual-axis 3-seed sigma robustness across CoDEx-S & FB15k-237N
    codex_mu, codex_sd = _load_sigma_stats("codex")
    fb_mu, fb_sd = _load_sigma_stats("fb")
    x = np.arange(len(SIGMAS))

    l_codex = ax2.errorbar(
        x,
        codex_mu,
        yerr=codex_sd,
        color=PALETTE["blue"],
        marker="o",
        linewidth=2.0,
        markersize=6.2,
        capsize=4,
        label="CoDEx-S (3 种子均值±标准差)",
    )
    ref_codex = ax2.axhline(
        SEM_BACKBONE_CODEX,
        color=PALETTE["blue"],
        linestyle=":",
        linewidth=1.3,
        alpha=0.85,
        label=f"CoDEx-S 语义骨干 ({SEM_BACKBONE_CODEX:.4f})",
    )
    for xi, mu, sd in zip(x, codex_mu, codex_sd):
        ax2.text(xi, mu + sd + 0.0008, f"{mu:.4f}", ha="center", va="bottom", fontsize=8.3, color=PALETTE["blue"])

    ax2.set_xticks(x)
    ax2.set_xticklabels(["0.5", "1.0\n(默认)", "1.5"])
    ax2.set_xlim(-0.35, 2.35)
    ax2.set_ylim(0.463, 0.493)
    ax2.set_xlabel("自适应截断带宽 σ")
    ax2.set_ylabel("CoDEx-S 测试 MRR", color=PALETTE["blue"])
    ax2.tick_params(axis="y", colors=PALETTE["blue"])
    style_axes(ax2, grid_axis="both", right_spine=True)
    ax2.set_title("(b) 跨数据集截断带宽 σ 稳健性 (3 种子)", pad=8)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l_fb = ax2_r.errorbar(
        x,
        fb_mu,
        yerr=fb_sd,
        color=PALETTE["red"],
        marker="s",
        linewidth=2.0,
        markersize=6.0,
        capsize=4,
        label="FB15k-237N (3 种子均值±标准差)",
    )
    ref_fb = ax2_r.axhline(
        SEM_BACKBONE_FB,
        color=PALETTE["red"],
        linestyle=":",
        linewidth=1.3,
        alpha=0.85,
        label=f"FB15k-237N 语义骨干 ({SEM_BACKBONE_FB:.4f})",
    )
    for xi, mu, sd in zip(x, fb_mu, fb_sd):
        ax2_r.text(xi, mu - sd - 0.0011, f"{mu:.4f}", ha="center", va="top", fontsize=8.3, color=PALETTE["red"])

    ax2_r.set_ylim(0.376, 0.409)
    ax2_r.set_ylabel("FB15k-237N 测试 MRR", color=PALETTE["red"])
    ax2_r.tick_params(axis="y", colors=PALETTE["red"])

    handles = [ref_codex, l_codex, ref_fb, l_fb]
    labels = [h.get_label() for h in handles]
    ax2.legend(handles, labels, loc="lower left", framealpha=0.92, fontsize=8.2)

    fig.tight_layout(w_pad=2.6)
    return save_figure(fig, out_dir, "hyperparams_mrr_heatmap", formats=formats, dpi=dpi)


def main() -> None:
    args = build_common_parser("Generate Fig 10: Stage-3 hyperparameter sensitivity").parse_args()
    print_saved(plot(out_dir=args.out_dir, formats=args.formats, dpi=args.dpi))


if __name__ == "__main__":
    main()
