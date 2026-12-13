#!/usr/bin/env python3
"""Pure-Python 4-stage train-only auxiliary triple filter (pure LLM confidence)."""

import argparse
from collections import defaultdict
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from filter_report import compute_cardinality_breakdown, print_report
from train_stats import TrainGraphStats, compute_train_stats


def load_aux_triples(input_path: str) -> tuple[int, list[tuple[str, str, str]]]:
    raw_count = 0
    seen: set[tuple[str, str, str]] = set()
    unique: list[tuple[str, str, str]] = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            raw_count += 1
            tri = (parts[0], parts[1], parts[2])
            if tri not in seen:
                seen.add(tri)
                unique.append(tri)
    return raw_count, unique


def load_confidence_map(conf_path: str | None) -> dict[tuple[str, str, str], float]:
    if not conf_path:
        return {}
    with open(conf_path, encoding="utf-8") as f:
        data = json.load(f)
    out: dict[tuple[str, str, str], float] = {}
    if isinstance(data, dict):
        for k, v in data.items():
            parts = k.split("\t")
            if len(parts) == 3:
                out[(parts[0], parts[1], parts[2])] = float(v)
    return out


def filter_triples(
    stats: TrainGraphStats,
    unique_aux: list[tuple[str, str, str]],
    conf_map: dict[tuple[str, str, str], float],
    enable_type_constraint: bool = True,
    enable_cardinality_gating: bool = False,
    cardinality_threshold: float = 1.5,
    min_conf: float = 0.0,
    max_per_sr: int = 0,
) -> tuple[list[tuple[str, str, str]], dict[str, int]]:
    stage_counts: dict[str, int] = {"input_unique": len(unique_aux)}

    current = [t for t in unique_aux if t not in stats.triples]
    stage_counts["after_train_dedup"] = len(current)

    if enable_type_constraint:
        dr_kept = []
        for h, r, t in current:
            is_func = stats.rel_avg_tails.get(r, float("inf")) < cardinality_threshold
            is_inj = stats.rel_avg_heads.get(r, float("inf")) < cardinality_threshold
            dom = stats.soft_rel_domain.get(r, ()) if (enable_cardinality_gating and is_func) else stats.rel_domain.get(r, ())
            rng = stats.soft_rel_range.get(r, ()) if (enable_cardinality_gating and is_inj) else stats.rel_range.get(r, ())
            if h in dom and t in rng:
                dr_kept.append((h, r, t))
        current = dr_kept
    stage_counts["after_domain_range"] = len(current)

    if min_conf > 0.0 and conf_map:
        current = [t for t in current if conf_map.get(t, 0.0) >= min_conf]
    stage_counts["after_min_conf"] = len(current)

    if conf_map:
        current.sort(key=lambda t: conf_map.get(t, 0.0), reverse=True)

    if enable_cardinality_gating:
        gated, used_hr, used_tr = [], set(), set()
        for h, r, t in current:
            is_func = stats.rel_avg_tails.get(r, float("inf")) < cardinality_threshold
            is_inj = stats.rel_avg_heads.get(r, float("inf")) < cardinality_threshold
            if (is_func and r in stats.outgoing_rels.get(h, ())) or (is_inj and r in stats.incoming_rels.get(t, ())):
                continue
            if (is_func and (h, r) in used_hr) or (is_inj and (t, r) in used_tr):
                continue
            gated.append((h, r, t))
            if is_func:
                used_hr.add((h, r))
            if is_inj:
                used_tr.add((t, r))
        current = gated
    stage_counts["after_cardinality_gating"] = len(current)

    if max_per_sr > 0:
        hr_cnt: dict[tuple[str, str], int] = defaultdict(int)
        tr_cnt: dict[tuple[str, str], int] = defaultdict(int)
        capped = []
        for h, r, t in current:
            if hr_cnt[(h, r)] >= max_per_sr or tr_cnt[(t, r)] >= max_per_sr:
                continue
            hr_cnt[(h, r)] += 1
            tr_cnt[(t, r)] += 1
            capped.append((h, r, t))
        current = capped
    stage_counts["after_max_per_sr"] = len(current)
    return current, stage_counts


def main() -> None:
    p = argparse.ArgumentParser(description="Train-only auxiliary triple filter (pure LLM confidence)")
    p.add_argument("--dataset", default="FB15k-237N")
    p.add_argument("--data_dir", default=None)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--confidence_in", default=None)
    p.add_argument("--confidence_out", default=None)
    p.add_argument("--min_conf", type=float, default=0.0)
    p.add_argument("--max_per_sr", type=int, default=0)
    p.add_argument("--enable_type_constraint", action="store_true", default=True)
    p.add_argument("--no_type_constraint", action="store_false", dest="enable_type_constraint")
    p.add_argument("--enable_cardinality_gating", action="store_true")
    p.add_argument("--cardinality_threshold", type=float, default=1.5)
    p.add_argument("--stats_out", default=None)
    args = p.parse_args()

    data_dir = args.data_dir or os.path.join("data", args.dataset)
    stats = compute_train_stats(
        train_path=os.path.join(data_dir, "train.txt"),
        cardinality_threshold=args.cardinality_threshold,
    )
    raw_count, unique_aux = load_aux_triples(args.input)
    conf_map = load_confidence_map(args.confidence_in)

    before = compute_cardinality_breakdown(stats, [t for t in unique_aux if t not in stats.triples])
    filtered, stage_counts = filter_triples(
        stats,
        unique_aux,
        conf_map,
        enable_type_constraint=args.enable_type_constraint,
        enable_cardinality_gating=args.enable_cardinality_gating,
        cardinality_threshold=args.cardinality_threshold,
        min_conf=args.min_conf,
        max_per_sr=args.max_per_sr,
    )
    after = compute_cardinality_breakdown(stats, filtered)
    print_report(args.dataset, raw_count, stage_counts, before, after)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.writelines(f"{h}\t{r}\t{t}\n" for h, r, t in filtered)
    if args.confidence_out and conf_map:
        os.makedirs(os.path.dirname(os.path.abspath(args.confidence_out)), exist_ok=True)
        out_conf = {f"{h}\t{r}\t{t}": round(float(conf_map.get((h, r, t), 1.0)), 6) for h, r, t in filtered}
        with open(args.confidence_out, "w", encoding="utf-8") as f:
            json.dump(out_conf, f, ensure_ascii=False)
    if args.stats_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.stats_out)), exist_ok=True)
        with open(args.stats_out, "w", encoding="utf-8") as f:
            json.dump({"stage_counts": stage_counts, "before": before, "after": after}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
