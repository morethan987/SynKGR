"""Focused plotting script for Stage-3 per-epoch CE NLL separation & truncation purity."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import load_cjk_font  # sets headless Agg backend before pyplot import

import matplotlib.pyplot as plt


def plot_epoch_dynamics_json(dynamics_json: str, out_path: str, dataset_label: str) -> None:
    """Plot real CE NLL separation and truncation purity lift across training epochs."""
    with open(dynamics_json, encoding="utf-8") as f:
        rows = json.load(f)
    if not rows:
        return

    epochs = [r["epoch"] for r in rows]
    fp = load_cjk_font(size=9.5)
    fp_title = load_cjk_font(size=10.5, weight="bold")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0), dpi=300)

    ax1.plot(epochs, [r["mu_pos"] for r in rows], lw=2.0, color="#059669", label="训练干净正样本均值 μ_pos")
    ax1.plot(epochs, [r["thresh"] for r in rows], lw=1.8, ls="--", color="#111827", label="自适应截断阈值 T(e)")
    ax1.plot(epochs, [r["nll_gt_hit"] for r in rows], lw=2.0, color="#2563EB", label="辅助真值命中 (GT-hit)")
    ax1.plot(epochs, [r["nll_unconf"] for r in rows], lw=2.0, color="#DC2626", label="辅助未确认样本")
    ax1.set_xlabel("训练轮次 (Epoch)", fontproperties=fp)
    ax1.set_ylabel("平均交叉熵损失 (CE NLL)", fontproperties=fp)
    ax1.set_title(f"(a) {dataset_label} 早期学习损失分离轨迹", fontproperties=fp_title)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(prop=load_cjk_font(size=8), framealpha=0.92)

    ax2.plot(epochs, [r["keep_gt_hit"] * 100 for r in rows], lw=2.0, color="#2563EB", label="辅助真值保留率 (%)")
    ax2.plot(epochs, [r["keep_unconf"] * 100 for r in rows], lw=2.0, color="#DC2626", label="未确认样本保留率 (%)")
    ax2.set_xlabel("训练轮次 (Epoch)", fontproperties=fp)
    ax2.set_ylabel("截断后保留比例 (%)", fontproperties=fp)
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.plot(epochs, [r["purity_lift"] for r in rows], lw=1.8, ls=":", color="#EA580C", label="保留集纯度提升倍数 (右轴)")
    ax2_r.set_ylabel("真值纯度提升倍数 (×)", fontproperties=fp)
    ax2.set_title(f"(b) {dataset_label} 自适应截断保留率与纯度提升", fontproperties=fp_title)

    lns = ax2.get_lines() + ax2_r.get_lines()
    ax2.legend(lns, [l.get_label() for l in lns], loc="lower right", prop=load_cjk_font(size=8), framealpha=0.92)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Stage-3 per-epoch training-dynamics plots")
    p.add_argument("--dynamics_json", required=True, help="Per-epoch CE dynamics JSON from Trainer")
    p.add_argument("--dataset", default="CoDEx-S")
    p.add_argument("--out_dir", default="jos_typst/asset")
    args = p.parse_args()
    plot_epoch_dynamics_json(
        args.dynamics_json,
        os.path.join(args.out_dir, f"stage3_dynamics_{args.dataset.lower()}.png"),
        args.dataset,
    )


if __name__ == "__main__":
    main()
