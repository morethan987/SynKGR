"""Fig 6: Stage-3 per-epoch CE NLL separation and dual-channel truncation purity across 3 datasets."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
from common import (
    DEFAULT_OUT_DIR,
    REPO_ROOT,
    build_common_parser,
    print_saved,
    save_figure,
    setup_pub_style,
    style_axes,
)
from matplotlib.patches import Patch

# Muted publication-grade academic colors
C_POS = "#4E79A7"     # muted steel blue
C_THRESH = "#3B4252"  # charcoal
C_GT = "#549682"      # muted sage teal
C_UNC = "#BF5B54"     # muted terracotta
C_LIFT = "#7B668C"    # muted dusty plum

DEFAULT_DYNAMICS = [
    (
        "(a) CoDEx-S",
        REPO_ROOT / "loss_restraint_KGE_model/output/final_dual/codex_qwen_s41504/dynamics.json",
        (40, 14),
        (0.8, 2.65),
    ),
    (
        "(b) FB15k-237N",
        REPO_ROOT / "loss_restraint_KGE_model/output/final_dual/fb_s42_p45/dynamics.json",
        (-54, 14),
        (0.8, 3.65),
    ),
    (
        "(c) PrimeKG",
        REPO_ROOT / "loss_restraint_KGE_model/output/final_dual/pk_s42/dynamics.json",
        (-46, 12),
        (0.5, 9.2),
    ),
]


def plot(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
    warmup_epochs: int = 20,
    codex_json: Path | None = None,
    fb_json: Path | None = None,
    primekg_json: Path | None = None,
) -> list[Path]:
    setup_pub_style()
    overrides = [codex_json, fb_json, primekg_json]
    specs = [
        (title, ov if ov is not None else default_path, offset, lift_ylim)
        for (title, default_path, offset, lift_ylim), ov in zip(DEFAULT_DYNAMICS, overrides)
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.2), dpi=dpi, sharex="col")

    for col, (title, json_path, ann_offset, lift_ylim) in enumerate(specs):
        if not json_path.is_file():
            raise FileNotFoundError(
                f"Missing Stage-3 dynamics JSON: {json_path}. "
                "Run Stage-3 training with --log_dynamics or pass explicit JSON paths."
            )
        with json_path.open(encoding="utf-8") as f:
            rows = json.load(f)

        epochs = [r["epoch"] for r in rows]
        mu_pos = [r["mu_pos"] for r in rows]
        thresh = [r["thresh"] for r in rows]
        nll_gt = [r["nll_gt_hit"] for r in rows]
        nll_unc = [r["nll_unconf"] for r in rows]
        keep_gt = [r["keep_gt_hit"] * 100.0 for r in rows]
        keep_unc = [r["keep_unconf"] * 100.0 for r in rows]
        lift = [r["purity_lift"] for r in rows]

        post = [r for r in rows if r["epoch"] >= warmup_epochs and r.get("purity_lift") is not None]

        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        # Top row: full-epoch NLL trajectories (0 .. end) with clean warmup shading
        ax_top.axvspan(0, warmup_epochs, color="#EEF2F6", alpha=0.90, zorder=0)
        ax_top.axvline(warmup_epochs, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)
        ax_top.plot(epochs, mu_pos, color=C_POS, linewidth=1.8, label="干净正样本均值")
        ax_top.plot(epochs, thresh, color=C_THRESH, linestyle="--", linewidth=1.55, label="方向感知截断阈值")
        ax_top.plot(epochs, nll_gt, color=C_GT, linewidth=1.8, label="辅助真值命中 NLL")
        ax_top.plot(epochs, nll_unc, color=C_UNC, linewidth=1.8, label="辅助未确认 NLL")
        ax_top.set_title(title, pad=8)
        if col == 0:
            ax_top.set_ylabel("负对数似然 (NLL)")
        style_axes(ax_top, grid_axis="both")

        # Bottom row: full-epoch retention rates (left y) + purity lift (right y)
        ax_bot.axvspan(0, warmup_epochs, color="#EEF2F6", alpha=0.90, zorder=0)
        ax_bot.axvline(warmup_epochs, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)
        l1 = ax_bot.plot(epochs, keep_gt, color=C_GT, linewidth=1.8, label="真值保留率 (%)")
        l2 = ax_bot.plot(epochs, keep_unc, color=C_UNC, linewidth=1.8, label="未确认保留率 (%)")
        ax_bot.set_ylim(0, 106)
        ax_bot.set_xlabel("训练轮次")
        if col == 0:
            ax_bot.set_ylabel("截断保留率 (%)")
        style_axes(ax_bot, grid_axis="both", right_spine=True)

        ax_r = ax_bot.twinx()
        ax_r.spines["top"].set_visible(False)
        l3 = ax_r.plot(
            epochs,
            lift,
            color=C_LIFT,
            linestyle="-.",
            linewidth=1.8,
            label="保留集纯度提升 (×)",
        )
        ax_r.tick_params(axis="y", colors=C_LIFT)
        ax_r.set_ylim(*lift_ylim)
        if col == 2:
            ax_r.set_ylabel("纯度提升倍数 (×)", color=C_LIFT)

        # Annotate post-warmup peak purity lift (matching Table 11 exactly)
        peak = max(post, key=lambda r: r["purity_lift"])
        ax_r.scatter([peak["epoch"]], [peak["purity_lift"]], color=C_LIFT, s=30, zorder=5)
        ax_r.annotate(
            f"峰值 {peak['purity_lift']:.2f}×\n（第 {peak['epoch']} 轮）",
            xy=(peak["epoch"], peak["purity_lift"]),
            xytext=ann_offset,
            textcoords="offset points",
            fontsize=8.3,
            color="#5B496B",
            ha="center",
            arrowprops={"arrowstyle": "->", "color": C_LIFT, "lw": 1.0},
        )

    # Unified top legend (row 0)
    top_handles, top_labels = axes[0, 0].get_legend_handles_labels()
    warmup_patch = Patch(facecolor="#EEF2F6", edgecolor="#CBD5E1", linewidth=0.6, label=f"干净预热期 (e < {warmup_epochs})")
    fig.legend(
        [warmup_patch] + top_handles,
        [f"干净预热期 (e < {warmup_epochs})"] + top_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=5,
        framealpha=0.95,
        fontsize=9.0,
    )

    # Unified bottom legend (row 1)
    bot_handles = l1 + l2 + l3
    bot_labels = [h.get_label() for h in bot_handles]
    fig.legend(
        bot_handles,
        bot_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=3,
        framealpha=0.95,
        fontsize=9.0,
    )

    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.94), w_pad=2.2, h_pad=1.6)
    return save_figure(fig, out_dir, "stage3_dynamics_3ds", formats=formats, dpi=dpi)


def main() -> None:
    parser = build_common_parser("Generate Fig 6: Stage-3 training dynamics across 3 datasets")
    parser.add_argument("--codex-json", type=Path, default=None)
    parser.add_argument("--fb-json", type=Path, default=None)
    parser.add_argument("--primekg-json", type=Path, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=20)
    args = parser.parse_args()
    print_saved(
        plot(
            out_dir=args.out_dir,
            formats=args.formats,
            dpi=args.dpi,
            warmup_epochs=args.warmup_epochs,
            codex_json=args.codex_json,
            fb_json=args.fb_json,
            primekg_json=args.primekg_json,
        )
    )


if __name__ == "__main__":
    main()
