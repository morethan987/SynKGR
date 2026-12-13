"""Single source of truth for train-only Domain/Range, soft D/R, and relation cardinality stats.

Strictly reads train.txt ONLY (zero valid/test exposure).
"""

from collections import defaultdict
from dataclasses import dataclass


@dataclass
class TrainGraphStats:
    triples: set[tuple[str, str, str]]
    entity_degree: dict[str, int]
    entity_rels: dict[str, set[str]]
    outgoing_rels: dict[str, set[str]]
    incoming_rels: dict[str, set[str]]
    rel_domain: dict[str, set[str]]
    rel_range: dict[str, set[str]]
    soft_rel_domain: dict[str, set[str]]
    soft_rel_range: dict[str, set[str]]
    rel_count: dict[str, int]
    rel_avg_tails: dict[str, float]
    rel_avg_heads: dict[str, float]
    rel_cardinality: dict[str, str]
    rel_h2t: dict[str, dict[str, set[str]]]
    rel_t2h: dict[str, dict[str, set[str]]]


def classify_cardinality(avg_tails: float, avg_heads: float, threshold: float = 1.5) -> str:
    if avg_tails < threshold and avg_heads < threshold:
        return "1-1"
    if avg_tails >= threshold and avg_heads < threshold:
        return "1-n"
    if avg_tails < threshold and avg_heads >= threshold:
        return "n-1"
    return "n-n"


def _compute_soft_sets(
    rel_domain: dict[str, set[str]],
    rel_range: dict[str, set[str]],
    outgoing_rels: dict[str, set[str]],
    incoming_rels: dict[str, set[str]],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Co-occurring relation-signature soft Domain/Range expansion strictly from train.txt."""
    soft_dom: dict[str, set[str]] = {}
    soft_rng: dict[str, set[str]] = {}

    for rel, dom in rel_domain.items():
        rng = rel_range[rel]
        for target_map, base_set in ((soft_dom, dom), (soft_rng, rng)):
            out_cnt: dict[str, int] = defaultdict(int)
            in_cnt: dict[str, int] = defaultdict(int)
            for ent in base_set:
                for r2 in outgoing_rels.get(ent, ()):
                    if r2 != rel:
                        out_cnt[r2] += 1
                for r2 in incoming_rels.get(ent, ()):
                    if r2 != rel:
                        in_cnt[r2] += 1
            min_support = max(2, int(0.1 * len(base_set)))
            expanded = set(base_set)
            for r2, cnt in out_cnt.items():
                if cnt >= min_support:
                    expanded.update(rel_domain[r2])
            for r2, cnt in in_cnt.items():
                if cnt >= min_support:
                    expanded.update(rel_range[r2])
            target_map[rel] = expanded
    return soft_dom, soft_rng


def compute_train_stats(
    train_path: str | None = None,
    triples_iter=None,
    cardinality_threshold: float = 1.5,
) -> TrainGraphStats:
    """Compute all train-only schema and cardinality statistics."""
    triples: set[tuple[str, str, str]] = set()
    if triples_iter is not None:
        for h, r, t in triples_iter:
            triples.add((h, r, t))
    elif train_path is not None:
        with open(train_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 3:
                    triples.add((parts[0], parts[1], parts[2]))
    else:
        raise ValueError("Either train_path or triples_iter must be provided")

    entity_degree: dict[str, int] = defaultdict(int)
    entity_rels: dict[str, set[str]] = defaultdict(set)
    outgoing_rels: dict[str, set[str]] = defaultdict(set)
    incoming_rels: dict[str, set[str]] = defaultdict(set)
    rel_domain: dict[str, set[str]] = defaultdict(set)
    rel_range: dict[str, set[str]] = defaultdict(set)
    rel_count: dict[str, int] = defaultdict(int)
    rel_h2t: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    rel_t2h: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

    for h, r, t in triples:
        entity_degree[h] += 1
        entity_degree[t] += 1
        entity_rels[h].add(r)
        entity_rels[t].add(r)
        outgoing_rels[h].add(r)
        incoming_rels[t].add(r)
        rel_domain[r].add(h)
        rel_range[r].add(t)
        rel_count[r] += 1
        rel_h2t[r][h].add(t)
        rel_t2h[r][t].add(h)

    rel_avg_tails: dict[str, float] = {}
    rel_avg_heads: dict[str, float] = {}
    rel_cardinality: dict[str, str] = {}
    for r in rel_count:
        h2t, t2h = rel_h2t[r], rel_t2h[r]
        avg_t = sum(len(ts) for ts in h2t.values()) / max(1, len(h2t))
        avg_h = sum(len(hs) for hs in t2h.values()) / max(1, len(t2h))
        rel_avg_tails[r] = avg_t
        rel_avg_heads[r] = avg_h
        rel_cardinality[r] = classify_cardinality(avg_t, avg_h, cardinality_threshold)

    soft_dom, soft_rng = _compute_soft_sets(rel_domain, rel_range, outgoing_rels, incoming_rels)

    return TrainGraphStats(
        triples=triples,
        entity_degree=dict(entity_degree),
        entity_rels=dict(entity_rels),
        outgoing_rels=dict(outgoing_rels),
        incoming_rels=dict(incoming_rels),
        rel_domain=dict(rel_domain),
        rel_range=dict(rel_range),
        soft_rel_domain=soft_dom,
        soft_rel_range=soft_rng,
        rel_count=dict(rel_count),
        rel_avg_tails=rel_avg_tails,
        rel_avg_heads=rel_avg_heads,
        rel_cardinality=rel_cardinality,
        rel_h2t={r: dict(m) for r, m in rel_h2t.items()},
        rel_t2h={r: dict(m) for r, m in rel_t2h.items()},
    )
