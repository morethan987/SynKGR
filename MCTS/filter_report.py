"""Cardinality breakdown computation and console report formatting for auxiliary triple filtering."""

from collections import defaultdict
from typing import Any

from train_stats import TrainGraphStats


def compute_cardinality_breakdown(
    stats: TrainGraphStats,
    aux_triples: list[tuple[str, str, str]],
) -> dict[str, Any]:
    comb_h2t = {r: {h: set(ts) for h, ts in d.items()} for r, d in stats.rel_h2t.items()}
    comb_t2h = {r: {t: set(hs) for t, hs in d.items()} for r, d in stats.rel_t2h.items()}

    cat_aux_counts = {"1-1": 0, "1-n": 0, "n-1": 0, "n-n": 0, "unseen_rel": 0}
    dr_ok = 0
    one2one_sat: dict[str, int] = defaultdict(int)
    rel_aux_counts: dict[str, int] = defaultdict(int)

    for h, r, t in aux_triples:
        cat = stats.rel_cardinality.get(r, "unseen_rel")
        cat_aux_counts[cat] += 1
        rel_aux_counts[r] += 1
        if h in stats.rel_domain.get(r, ()) and t in stats.rel_range.get(r, ()):
            dr_ok += 1
        if cat == "1-1" and r in stats.outgoing_rels.get(h, ()):
            one2one_sat[r] += 1
        comb_h2t.setdefault(r, {}).setdefault(h, set()).add(t)
        comb_t2h.setdefault(r, {}).setdefault(t, set()).add(h)

    by_category: dict[str, Any] = {}
    for cat in ("1-1", "1-n", "n-1", "n-n"):
        rels = [r for r, c in stats.rel_cardinality.items() if c == cat]
        if not rels:
            by_category[cat] = {
                "num_relations": 0,
                "aux_count": 0,
                "train_avg_tails_per_head": 0.0,
                "train_avg_heads_per_tail": 0.0,
                "combined_avg_tails_per_head": 0.0,
                "combined_avg_heads_per_tail": 0.0,
                "combined_max_tails_per_head": 0.0,
            }
            continue
        tr_t = [stats.rel_avg_tails[r] for r in rels]
        tr_h = [stats.rel_avg_heads[r] for r in rels]
        cb_t = [sum(len(ts) for ts in comb_h2t[r].values()) / max(1, len(comb_h2t[r])) for r in rels]
        cb_h = [sum(len(hs) for hs in comb_t2h[r].values()) / max(1, len(comb_t2h[r])) for r in rels]
        by_category[cat] = {
            "num_relations": len(rels),
            "aux_count": cat_aux_counts[cat],
            "train_avg_tails_per_head": round(sum(tr_t) / len(tr_t), 4),
            "train_avg_heads_per_tail": round(sum(tr_h) / len(tr_h), 4),
            "combined_avg_tails_per_head": round(sum(cb_t) / len(cb_t), 4),
            "combined_avg_heads_per_tail": round(sum(cb_h) / len(cb_h), 4),
            "combined_max_tails_per_head": round(max(cb_t), 4),
        }

    one2one_details = {}
    for r in sorted(r for r, c in stats.rel_cardinality.items() if c == "1-1"):
        cb_t = sum(len(ts) for ts in comb_h2t[r].values()) / max(1, len(comb_h2t[r]))
        cb_h = sum(len(hs) for hs in comb_t2h[r].values()) / max(1, len(comb_t2h[r]))
        one2one_details[r] = {
            "train_avg_tails": round(stats.rel_avg_tails[r], 4),
            "combined_avg_tails": round(cb_t, 4),
            "train_avg_heads": round(stats.rel_avg_heads[r], 4),
            "combined_avg_heads": round(cb_h, 4),
            "aux_count": rel_aux_counts.get(r, 0),
            "aux_on_existing_train_hr": one2one_sat.get(r, 0),
        }

    dr_rate = (dr_ok / len(aux_triples) * 100.0) if aux_triples else 100.0
    return {
        "total_aux": len(aux_triples),
        "dr_consistent_count": dr_ok,
        "dr_consistency_pct": round(dr_rate, 4),
        "by_category": by_category,
        "one_to_one_relations": one2one_details,
    }


def print_report(
    dataset_label: str,
    raw_count: int,
    stage_counts: dict[str, int],
    before_stats: dict[str, Any],
    after_stats: dict[str, Any],
) -> None:
    print(f"\n{'=' * 74}")
    print(f"Auxiliary Triples Train-Only Filter Report [{dataset_label}]")
    print(f"{'=' * 74}")
    print(f"Raw lines={raw_count} | Unique={stage_counts['input_unique']} | Dedup={stage_counts['after_train_dedup']}")
    print(
        f"After DR={stage_counts['after_domain_range']} | MinConf={stage_counts['after_min_conf']} | "
        f"CardGate={stage_counts['after_cardinality_gating']} | Cap={stage_counts['after_max_per_sr']}"
    )
    ret = stage_counts["after_max_per_sr"] / max(1, stage_counts["after_train_dedup"]) * 100.0
    print(f"Retention={ret:.2f}% | Strict DR: {before_stats['dr_consistency_pct']:.2f}% -> {after_stats['dr_consistency_pct']:.2f}%")
    print(f"\n{'Cat':<5} {'#Rel':>5} {'PreAux':>9} {'PostAux':>9} {'Trn t/h':>8} {'Pre t/h':>8} {'Post t/h':>9}")
    print("-" * 60)
    for cat in ("1-1", "1-n", "n-1", "n-n"):
        b, a = before_stats["by_category"][cat], after_stats["by_category"][cat]
        print(
            f"{cat:<5} {a['num_relations']:>5} {b['aux_count']:>9} {a['aux_count']:>9} "
            f"{a['train_avg_tails_per_head']:>8.3f} {b['combined_avg_tails_per_head']:>8.3f} "
            f"{a['combined_avg_tails_per_head']:>9.3f}"
        )
    print(f"{'=' * 74}\n")
