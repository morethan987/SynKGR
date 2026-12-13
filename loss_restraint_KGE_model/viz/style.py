"""Shared matplotlib CJK font loader for SynKGR publication figures."""

import os

import matplotlib
from matplotlib import font_manager

matplotlib.use("Agg")


def load_cjk_font(size: float | None = None, weight: str = "normal") -> font_manager.FontProperties:
    for cand in (
        "assets/fonts/SourceHanSerifSC-Regular.otf",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if os.path.exists(cand):
            kw = {"fname": cand, "weight": weight}
            if size is not None:
                kw["size"] = size
            return font_manager.FontProperties(**kw)
    return font_manager.FontProperties(size=size, weight=weight)
