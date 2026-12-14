"""Shared publication typography, palette, and multi-format export helpers for SynKGR figures."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "jos_typst" / "asset"

_FONT_FILES = (
    "assets/fonts/times.ttf",
    "assets/fonts/timesbd.ttf",
    "assets/fonts/timesi.ttf",
    "assets/fonts/timesbi.ttf",
    "assets/fonts/SourceHanSerifSC-Regular.otf",
)

# Unified low-saturation academic palette (Nature/Morandi style) across Chapter 3 figures
PALETTE = {
    "blue": "#547BA5",
    "deep_blue": "#4E79A7",
    "navy": "#3B5B78",
    "red": "#BD5D55",
    "crimson": "#B85A52",
    "green": "#5F9986",
    "teal": "#4E8B89",
    "mint": "#7BA89A",
    "orange": "#C6955A",
    "coral": "#D3A87C",
    "purple": "#7B668C",
    "slate": "#7E8B99",
    "steel": "#8E9EB8",
    "light_gray": "#BAC3CE",
    "dark": "#3B4252",
}

_STYLE_INITIALIZED = False


def setup_pub_style() -> None:
    """Configure Times New Roman (Latin/digits) + Source Han Serif SC (CJK) + STIX math."""
    global _STYLE_INITIALIZED
    if _STYLE_INITIALIZED:
        return

    for rel in _FONT_FILES:
        path = REPO_ROOT / rel
        if path.is_file():
            font_manager.fontManager.addfont(str(path))

    available = {f.name for f in font_manager.fontManager.ttflist}
    preferred = [
        "Times New Roman",
        "Source Han Serif SC",
        "Noto Serif CJK SC",
        "Noto Sans CJK SC",
        "FangSong",
        "DejaVu Serif",
    ]
    families = [name for name in preferred if name in available] or ["DejaVu Serif"]

    plt.rcParams.update(
        {
            "font.family": families,
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
            "grid.linewidth": 0.6,
        }
    )
    _STYLE_INITIALIZED = True


def style_axes(
    ax: plt.Axes,
    *,
    grid_axis: Literal["both", "x", "y"] | None = "y",
    right_spine: bool = False,
) -> None:
    """Apply uniform clean academic spine and grid styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(right_spine)
    if grid_axis is not None:
        ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.35, linewidth=0.6)
        ax.set_axisbelow(True)


def save_figure(
    fig: plt.Figure,
    out_dir: str | Path,
    stem: str,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> list[Path]:
    """Save figure in one or more formats (e.g., png, pdf, svg) and close it."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        ext = fmt.lstrip(".").lower()
        target = out_path / f"{stem}.{ext}"
        fig.savefig(target, dpi=dpi, bbox_inches="tight")
        saved.append(target)
    plt.close(fig)
    return saved


def build_common_parser(description: str) -> argparse.ArgumentParser:
    """Create a standard CLI parser shared by every individual figure script."""
    parser = argparse.ArgumentParser(description=description)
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
        help="Output file formats (default: png)",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Raster DPI (default: 300)")
    return parser


def print_saved(paths: Iterable[Path]) -> None:
    for p in paths:
        print(f"Saved: {p}")
