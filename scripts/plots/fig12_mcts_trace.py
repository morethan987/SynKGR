"""Fig 11: Real MCTS cascade filtering & discriminator reward backpropagation trace diagram."""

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
)
from matplotlib.patches import FancyBboxPatch

DEFAULT_TRACE_PATH = REPO_ROOT / "MCTS/output/codex-s_rev/mcts_alpaca7b/sample_traces.json"
DEFAULT_ENTITY_NAMES = REPO_ROOT / "data/CoDEx-S/entity2name.txt"

# Verified fallback trace: CoDEx-S (Enrique Iglesias [Q47122], occupation (P106), ?)
FALLBACK_TRACE = {
    "sparse_entity": "Q47122",
    "sparse_entity_name": "Enrique Iglesias",
    "relation": "P106",
    "relation_name": "occupation",
    "initial_candidates": 118,
    "budget_limit": 200,
    "budget_used": 53,
    "num_discovered": 26,
    "elapsed_sec": 0.9321,
    "top5": [
        ("guitarist", 0.71),
        ("vocalist", 0.71),
        ("rapper", 0.71),
        ("songwriter", 0.68),
        ("television presenter", 0.62),
    ],
    "tree": {
        "action": "Root",
        "num_candidates": 118,
        "visits": 10,
        "avg_reward": 0.197582,
        "uct_value": None,
        "children": [
            {
                "action": "Graph",
                "num_candidates": 100,
                "visits": 3,
                "avg_reward": 0.133333,
                "uct_value": 1.00942,
                "children": [
                    {"action": "KGE", "num_candidates": 72, "visits": 1, "avg_reward": 0.0, "uct_value": 1.048147},
                    {"action": "LLM", "num_candidates": 72, "visits": 1, "avg_reward": 0.0, "uct_value": 1.048147},
                ],
            },
            {
                "action": "KGE",
                "num_candidates": 85,
                "visits": 3,
                "avg_reward": 0.133333,
                "uct_value": 1.00942,
                "children": [
                    {"action": "Graph", "num_candidates": 72, "visits": 1, "avg_reward": 0.0, "uct_value": 1.048147},
                    {"action": "KGE", "num_candidates": 61, "visits": 1, "avg_reward": 0.0, "uct_value": 1.048147},
                ],
            },
            {
                "action": "LLM",
                "num_candidates": 85,
                "visits": 3,
                "avg_reward": 0.238095,
                "uct_value": 1.114182,
                "children": [
                    {"action": "Graph", "num_candidates": 72, "visits": 1, "avg_reward": 0.0, "uct_value": 1.048147},
                    {"action": "LLM", "num_candidates": 61, "visits": 1, "avg_reward": 0.0, "uct_value": 1.048147},
                ],
            },
        ],
    },
}

ACTION_STYLE = {
    "Root": {"fc": "#F3F5F8", "ec": "#64748B", "title": "#2D3748"},
    "Graph": {"fc": "#EEF5F2", "ec": "#5E9482", "title": "#345E50"},
    "KGE": {"fc": "#EEF3F8", "ec": "#567CA3", "title": "#314E6E"},
    "LLM": {"fc": "#F9EFEF", "ec": "#BC645C", "title": "#7D3B35"},
}


def _load_entity_names(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not path.is_file():
        return mapping
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            mapping[parts[0].strip()] = parts[1].strip()
    return mapping


def _load_trace(trace_path: Path, entity_names_path: Path) -> dict:
    if not trace_path.is_file():
        return FALLBACK_TRACE
    traces = json.loads(trace_path.read_text(encoding="utf-8"))
    for t in traces:
        if t.get("sparse_entity") == "Q47122" and t.get("relation") == "P106":
            ent_names = _load_entity_names(entity_names_path)
            top5 = []
            for item in t.get("discovered_triples", [])[:5]:
                tid = item.get("tail", "")
                top5.append((ent_names.get(tid, tid), float(item.get("confidence", 0.0))))
            return {**t, "top5": top5}
    return FALLBACK_TRACE


def _draw_node(ax: plt.Axes, cx: float, cy: float, w: float, h: float, node: dict, is_root: bool = False) -> None:
    act = node["action"]
    st = ACTION_STYLE.get(act, ACTION_STYLE["Root"])
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=st["fc"],
        edgecolor=st["ec"],
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(box)

    header = f"{act} (|C|={node['num_candidates']})"
    stats = f"N={node['visits']}  V={node['avg_reward']:.2f}"
    footer = "根节点" if is_root else f"UCT={node['uct_value']:.2f}"

    ax.text(cx, cy + h * 0.25, header, ha="center", va="center", fontsize=10.0, color=st["title"], zorder=4)
    ax.text(cx, cy - h * 0.03, stats, ha="center", va="center", fontsize=9.2, color="#334155", zorder=4)
    ax.text(cx, cy - h * 0.30, footer, ha="center", va="center", fontsize=9.0, color="#475569", zorder=4)


def _draw_arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "-|>,head_length=0.55,head_width=0.35", "color": "#64748B", "lw": 1.20},
        zorder=2,
    )


def plot(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
    trace_path: Path = DEFAULT_TRACE_PATH,
    entity_names_path: Path = DEFAULT_ENTITY_NAMES,
) -> list[Path]:
    setup_pub_style()
    tr = _load_trace(trace_path, entity_names_path)
    root = tr["tree"]
    d1_nodes = root["children"][:3]

    fig, ax = plt.subplots(figsize=(11.8, 5.6), dpi=dpi)
    ax.set_xlim(-0.2, 12.2)
    ax.set_ylim(-0.35, 6.45)
    ax.axis("off")

    # Title & subtitle
    ax.text(
        6.1,
        6.20,
        f"MCTS 搜索轨迹示例：{tr['sparse_entity_name']} [{tr['sparse_entity']}], "
        f"{tr['relation_name']} ({tr['relation']}), ?",
        ha="center",
        va="center",
        fontsize=12.5,
        color="#111827",
    )
    ax.text(
        6.1,
        5.82,
        f"初始候选池 |C₀| = {tr['initial_candidates']}  |  迭代 {root['visits']} 轮  |  "
        f"实际消耗预算 {tr['budget_used']} / {tr['budget_limit']}  |  "
        f"发掘 {tr['num_discovered']} 条有效事实  |  耗时 {tr['elapsed_sec']:.2f} s",
        ha="center",
        va="center",
        fontsize=9.6,
        color="#4B5563",
    )

    # Row labels on left margin
    for y_row, lbl in [
        (4.85, "深度 0\n(根节点)"),
        (3.12, "深度 1\n(首次过滤)"),
        (1.38, "深度 2\n(级联过滤)"),
    ]:
        ax.text(0.50, y_row, lbl, ha="center", va="center", fontsize=9.6, color="#374151")

    # Level 0: Root
    root_x, root_y, root_w, root_h = 6.1, 4.85, 2.55, 1.02
    _draw_node(ax, root_x, root_y, root_w, root_h, root, is_root=True)

    # Level 1 & Level 2 positions
    d1_xs = [2.65, 6.10, 9.55]
    d1_y, d1_w, d1_h = 3.12, 2.35, 1.02
    d2_y, d2_w, d2_h = 1.38, 1.65, 1.02

    for i, node1 in enumerate(d1_nodes):
        x1 = d1_xs[i]
        _draw_node(ax, x1, d1_y, d1_w, d1_h, node1)
        _draw_arrow(ax, root_x, root_y - root_h / 2 - 0.02, x1, d1_y + d1_h / 2 + 0.04)

        children2 = node1.get("children", [])[:2]
        d2_offsets = [-0.88, 0.88] if len(children2) == 2 else [0.0]
        for dx, node2 in zip(d2_offsets, children2):
            x2 = x1 + dx
            _draw_node(ax, x2, d2_y, d2_w, d2_h, node2)
            _draw_arrow(ax, x1, d1_y - d1_h / 2 - 0.02, x2, d2_y + d2_h / 2 + 0.04)

    # Bottom banner: Top-5 discovered facts
    top5_str = ",  ".join(f"{name} ({conf:.2f})" for name, conf in tr["top5"])
    banner = FancyBboxPatch(
        (0.90, -0.08),
        10.40,
        0.58,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=1.1,
        zorder=2,
    )
    ax.add_patch(banner)
    ax.text(
        6.10,
        0.21,
        f"最高置信度 Top-5 发现：{top5_str}",
        ha="center",
        va="center",
        fontsize=9.4,
        color="#1F2937",
        zorder=3,
    )

    fig.tight_layout(pad=0.3)
    return save_figure(fig, out_dir, "mcts_trace_example", formats=formats, dpi=dpi)


def main() -> None:
    parser = build_common_parser("Generate Fig 11: Real MCTS cascade filtering trace")
    parser.add_argument("--trace-json", type=Path, default=DEFAULT_TRACE_PATH)
    parser.add_argument("--entity-names", type=Path, default=DEFAULT_ENTITY_NAMES)
    args = parser.parse_args()
    print_saved(
        plot(
            out_dir=args.out_dir,
            formats=args.formats,
            dpi=args.dpi,
            trace_path=args.trace_json,
            entity_names_path=args.entity_names,
        )
    )


if __name__ == "__main__":
    main()
