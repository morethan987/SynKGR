"""Master CLI to regenerate all (or selected) Chapter 3 paper figures in PNG/PDF/SVG."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

# Ensure sibling plot modules resolve cleanly regardless of cwd
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fig04_filter_chain
import fig05_strategy_budget
import fig06_stage3_dynamics
import fig07_attention_deviation
import fig08_degree_bins
import fig09_relation_patterns
import fig10_discriminator_pareto
import fig11_hyperparams
import fig12_mcts_trace
from common import DEFAULT_OUT_DIR

FIGURE_REGISTRY: dict[int, tuple[str, Callable[..., list[Path]]]] = {
    4: ("filter_chain_lift_3ds", fig04_filter_chain.plot),
    5: ("strategy_budget_entropy", fig05_strategy_budget.plot),
    6: ("stage3_dynamics_3ds", fig06_stage3_dynamics.plot),
    7: ("attention_deviation_3ds", fig07_attention_deviation.plot),
    8: ("degree_bins_3ds", fig08_degree_bins.plot),
    9: ("relation_types_and_patterns", fig09_relation_patterns.plot),
    10: ("discriminator_scaling_pareto", fig10_discriminator_pareto.plot),
    11: ("hyperparams_mrr_heatmap", fig11_hyperparams.plot),
    12: ("mcts_trace_example", fig12_mcts_trace.plot),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate SynKGR Chapter 3 publication figures (Figs 4-12)."
    )
    parser.add_argument(
        "--figs",
        nargs="+",
        type=int,
        choices=sorted(FIGURE_REGISTRY),
        default=sorted(FIGURE_REGISTRY),
        help="Figure numbers to generate (default: all 4..12)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png"],
        choices=["png", "pdf", "svg"],
        help="Output formats to export (default: png)",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Raster DPI (default: 300)")
    args = parser.parse_args()

    total_saved: list[Path] = []
    for num in args.figs:
        stem, fn = FIGURE_REGISTRY[num]
        print(f"[Fig {num:2d}] Generating {stem} -> {args.out_dir} ({', '.join(args.formats)})")
        saved = fn(out_dir=args.out_dir, formats=args.formats, dpi=args.dpi)
        total_saved.extend(saved)

    print(f"Done: generated {len(total_saved)} file(s) for {len(args.figs)} figure(s).")


if __name__ == "__main__":
    main()
