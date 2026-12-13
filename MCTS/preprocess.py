import os
import json
import math
import torch
import argparse
from collections import defaultdict, Counter

from train_stats import compute_train_stats


def preprocess(args):
    """
    遍历目标稀疏实体（支持多种稀疏模式与关系基数门控），抽取其待增强关系及位置，保存为 pth 文件:
    {
        entity_id: [(position1, relation1), (position2, relation2), ...],
        ...
    }
    所有统计严格仅基于 train.txt（零验证/测试泄露）。
    """
    train_path = os.path.join(args.data_folder, "train.txt")
    stats = compute_train_stats(
        train_path=train_path, cardinality_threshold=args.cardinality_threshold
    )
    triples = stats.triples
    entity_rels = stats.entity_rels
    outgoing_rels = stats.outgoing_rels
    incoming_rels = stats.incoming_rels
    rel_count = stats.rel_count
    rel_avg_tails = stats.rel_avg_tails
    rel_avg_heads = stats.rel_avg_heads

    # Step 1: 获取基于度数频率的稀疏实体（复用单次 train.txt 统计）
    total_deg = max(1, sum(stats.entity_degree.values()))
    sparse_entities = {
        e for e, deg in stats.entity_degree.items() if (deg / total_deg) < args.threshold
    }

    # Step 2: 收集稀疏实体已有 (position, relation) 对
    entity_relations = {entity: set() for entity in sparse_entities}
    for head, relation, tail in triples:
        if head in sparse_entities:
            entity_relations[head].add(("head", relation))
        if tail in sparse_entities:
            entity_relations[tail].add(("tail", relation))

    # Step 3: 多维稀疏扩展 — 高度数但低关系多样性实体 (degree_plus_reldiv)
    reldiv_entities_added = 0
    if args.sparsity_mode == "degree_plus_reldiv":
        # 严格基于训练集统计关系与 (position, relation) 共现频次
        entity_pos_rels = defaultdict(set)
        for head, relation, tail in triples:
            entity_pos_rels[head].add(("head", relation))
            entity_pos_rels[tail].add(("tail", relation))

        cooccur = defaultdict(Counter)
        for ent, pos_rel_set in entity_pos_rels.items():
            rels_of_ent = entity_rels.get(ent, set())
            for r_a in rels_of_ent:
                for pos_b, r_b in pos_rel_set:
                    if r_b != r_a:
                        cooccur[r_a][(pos_b, r_b)] += 1

        for ent, rset in entity_rels.items():
            if ent in sparse_entities:
                continue
            if len(rset) <= args.max_rel_diversity:
                # 合并既有关系对与训练集同类型实体高频共现候选关系
                cand_scores = Counter()
                for r_a in rset:
                    for pair_b, cnt in cooccur[r_a].items():
                        if pair_b[1] not in rset:
                            cand_scores[pair_b] += cnt
                selected = set(entity_pos_rels.get(ent, set()))
                added_new = 0
                for (pos_b, r_b), _ in cand_scores.most_common():
                    selected.add((pos_b, r_b))
                    added_new += 1
                    if added_new >= args.reldiv_top_k:
                        break
                if selected:
                    entity_relations[ent] = selected
                    reldiv_entities_added += 1

    # Step 4: 关系基数感知门控（仅依赖 train.txt 统计）
    gated_pairs = 0
    if args.enable_cardinality_gating:
        filtered_entity_relations = {}
        for ent, pairs in entity_relations.items():
            kept = set()
            ent_out = outgoing_rels.get(ent, set())
            ent_in = incoming_rels.get(ent, set())
            for pos, rel in pairs:
                if pos == "head" and rel_avg_tails.get(rel, float("inf")) < args.cardinality_threshold and rel in ent_out:
                    gated_pairs += 1
                    continue
                if pos == "tail" and rel_avg_heads.get(rel, float("inf")) < args.cardinality_threshold and rel in ent_in:
                    gated_pairs += 1
                    continue
                kept.add((pos, rel))
            if kept:
                filtered_entity_relations[ent] = kept
        entity_relations = filtered_entity_relations

    # Step 5: 转换为排序后的 list，确保确定性并保存为 pth
    entity_relations_out = {
        entity: sorted(entity_relations[entity])
        for entity in sorted(entity_relations)
        if entity_relations[entity]
    }

    out_dir = os.path.dirname(args.output_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(entity_relations_out, args.output_file)

    total_pairs = sum(len(v) for v in entity_relations_out.values())
    print(
        f"保存的稀疏实体关系数据已保存到 {args.output_file} "
        f"(mode={args.sparsity_mode}, entities={len(entity_relations_out)}, "
        f"pairs={total_pairs}, reldiv_added={reldiv_entities_added}, "
        f"cardinality_gated={gated_pairs})"
    )

    # Step 6: 长尾关系预算倾斜权重 sidecar (degree_plus_rare_rel)
    if args.sparsity_mode == "degree_plus_rare_rel":
        sorted_rels = sorted(rel_count.items(), key=lambda x: x[1])
        n_rare = max(1, int(math.ceil(len(sorted_rels) * 0.25)))
        rare_slice = sorted_rels[:n_rare]
        counts_sorted = [c for _, c in sorted_rels]
        median_count = counts_sorted[len(counts_sorted) // 2] if counts_sorted else 1
        ref_count = max(median_count, rare_slice[-1][1] + 1)

        budget_multipliers = {}
        for rel, cnt in rare_slice:
            mult = min(2.0, max(1.0, ref_count / max(1, cnt)))
            budget_multipliers[rel] = round(float(mult), 4)

        weights_path = f"{args.output_file}.budget_weights.json"
        payload = {
            "sparsity_mode": args.sparsity_mode,
            "total_relations": len(sorted_rels),
            "num_rare_relations": len(rare_slice),
            "median_rel_count": median_count,
            "rare_relations": [r for r, _ in rare_slice],
            "budget_multipliers": budget_multipliers,
        }
        with open(weights_path, "w", encoding="utf-8") as wf:
            json.dump(payload, wf, ensure_ascii=False, indent=2)
        print(f"长尾关系预算权重已保存到 {weights_path} (rare_relations={len(rare_slice)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_folder", type=str, required=True, help="Path to the data folder")
    parser.add_argument("--output_file", type=str, required=True, help="Output file path (e.g. MCTS/output/processed_data_codex-s.pth)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=9e-5,
        help="Threshold for filtering sparse entities",
    )
    parser.add_argument(
        "--sparsity_mode",
        type=str,
        default="degree",
        choices=["degree", "degree_plus_reldiv", "degree_plus_rare_rel"],
        help="Sparsity definition mode (default: degree)",
    )
    parser.add_argument(
        "--max_rel_diversity",
        type=int,
        default=2,
        help="Max distinct relation types for high-degree low-diversity entities (degree_plus_reldiv)",
    )
    parser.add_argument(
        "--reldiv_top_k",
        type=int,
        default=3,
        help="Number of co-occurring candidate relations added per low-diversity entity",
    )
    parser.add_argument(
        "--enable_cardinality_gating",
        action="store_true",
        help="Skip saturated functional/injective (entity, position, relation) pairs using train-only stats",
    )
    parser.add_argument(
        "--cardinality_threshold",
        type=float,
        default=1.5,
        help="Threshold on train avg tails/heads for cardinality gating (default: 1.5)",
    )
    args = parser.parse_args()

    preprocess(args)
