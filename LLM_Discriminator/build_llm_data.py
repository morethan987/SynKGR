"""
Build LLM Discriminator fine-tuning and evaluation JSON datasets from standard KG files.

Matches the exact schema of LLM_Discriminator/data/CoDeX-S-train.json and FB15K-237N-train.json:
[
  {
    "instruction": "...",
    "input": "\nThe input triple: \n( {head_name}, {rel_name}, {tail_name} )\n",
    "output": "True" | "False",
    "embedding_ids": [h_id, r_id, t_id]
  },
  ...
]
"""

import argparse
import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple


INSTRUCTION_TEXT = (
    "Given a triple from a knowledge graph. Each triple consists of a head entity, "
    "a relation, and a tail entity. Please determine the correctness of the triple "
    "and response True or False."
)


def load_id_map(path: str) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split("\t")
            if len(parts) < 2:
                if line_idx == 0 and stripped.isdigit():
                    continue
                parts = stripped.split()
                if len(parts) < 2:
                    continue
            mapping[parts[0]] = int(parts[1])
    return mapping


def load_name_map(path: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not os.path.isfile(path):
        return mapping
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split("\t", 1)
            if len(parts) == 2:
                mapping[parts[0]] = parts[1].strip()
    return mapping


def load_triples(
    path: str,
    entity2id: Dict[str, int],
    relation2id: Dict[str, int],
) -> List[Tuple[str, str, str]]:
    triples: List[Tuple[str, str, str]] = []
    if not os.path.isfile(path):
        return triples
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split("\t")
            if len(parts) < 3:
                continue
            h, r, t = parts[0], parts[1], parts[2]
            if h in entity2id and r in relation2id and t in entity2id:
                triples.append((h, r, t))
    return triples


def get_relation_name(rel_code: str, relation2name: Dict[str, str]) -> str:
    if rel_code in relation2name and relation2name[rel_code]:
        return relation2name[rel_code]
    return rel_code.replace("/", " ").strip()


def format_record(
    h: str,
    r: str,
    t: str,
    label: bool,
    entity2id: Dict[str, int],
    relation2id: Dict[str, int],
    entity2name: Dict[str, str],
    relation2name: Dict[str, str],
) -> Dict[str, object]:
    head_name = entity2name.get(h, h)
    rel_name = get_relation_name(r, relation2name)
    tail_name = entity2name.get(t, t)
    return {
        "instruction": INSTRUCTION_TEXT,
        "input": f"\nThe input triple: \n( {head_name}, {rel_name}, {tail_name} )\n",
        "output": "True" if label else "False",
        "embedding_ids": [entity2id[h], relation2id[r], entity2id[t]],
    }


def sample_negatives_for_triple(
    triple: Tuple[str, str, str],
    neg_ratio: int,
    known_pos: Set[Tuple[str, str, str]],
    all_entities: List[str],
    rel_domain: Dict[str, List[str]],
    rel_range: Dict[str, List[str]],
    rng: random.Random,
) -> List[Tuple[str, str, str]]:
    h, r, t = triple
    negatives: List[Tuple[str, str, str]] = []
    seen: Set[Tuple[str, str, str]] = {triple}
    n_type = neg_ratio // 2

    domain_pool = rel_domain.get(r, [])
    range_pool = rel_range.get(r, [])

    for k in range(neg_ratio):
        use_type = k < n_type
        corrupt_head = rng.random() < 0.5
        cand: Optional[Tuple[str, str, str]] = None

        for attempt in range(60):
            # Fallback to global entity pool if type-consistent pool is small/exhausted
            if use_type and attempt < 30:
                pool = domain_pool if corrupt_head else range_pool
                if len(pool) <= 1:
                    pool = all_entities
            else:
                pool = all_entities

            sampled = pool[rng.randrange(len(pool))]
            trial = (sampled, r, t) if corrupt_head else (h, r, sampled)
            if trial not in known_pos and trial not in seen:
                cand = trial
                break
            if attempt == 29:
                corrupt_head = not corrupt_head

        if cand is not None:
            seen.add(cand)
            negatives.append(cand)

    return negatives


def build_split_records(
    pos_triples: List[Tuple[str, str, str]],
    known_pos: Set[Tuple[str, str, str]],
    neg_ratio: int,
    all_entities: List[str],
    rel_domain: Dict[str, List[str]],
    rel_range: Dict[str, List[str]],
    entity2id: Dict[str, int],
    relation2id: Dict[str, int],
    entity2name: Dict[str, str],
    relation2name: Dict[str, str],
    rng: random.Random,
    max_pos: int = 0,
) -> List[Dict[str, object]]:
    selected = list(pos_triples)
    if max_pos > 0 and len(selected) > max_pos:
        selected = rng.sample(selected, max_pos)

    records: List[Dict[str, object]] = []
    for triple in selected:
        h, r, t = triple
        records.append(
            format_record(
                h, r, t, True, entity2id, relation2id, entity2name, relation2name
            )
        )
        negs = sample_negatives_for_triple(
            triple=triple,
            neg_ratio=neg_ratio,
            known_pos=known_pos,
            all_entities=all_entities,
            rel_domain=rel_domain,
            rel_range=rel_range,
            rng=rng,
        )
        for nh, nr, nt in negs:
            records.append(
                format_record(
                    nh, nr, nt, False, entity2id, relation2id, entity2name, relation2name
                )
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate LLM Discriminator train/valid/test JSON files from a KG dataset."
    )
    parser.add_argument(
        "--data_dir",
        required=True,
        help="Path to KG dataset directory (e.g. data/PrimeKG)",
    )
    parser.add_argument(
        "--output_prefix",
        required=True,
        help="Output file prefix (e.g. LLM_Discriminator/data/PrimeKG)",

    )
    parser.add_argument(
        "--neg_ratio",
        type=int,
        default=4,
        help="Number of negative triples per positive triple (default: 4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--max_train_pos",
        type=int,
        default=0,
        help="Cap number of positive triples for train split (0 = all)",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)

    entity2id = load_id_map(os.path.join(args.data_dir, "entity2id.txt"))
    relation2id = load_id_map(os.path.join(args.data_dir, "relation2id.txt"))
    entity2name = load_name_map(os.path.join(args.data_dir, "entity2name.txt"))
    relation2name = load_name_map(os.path.join(args.data_dir, "relation2name.txt"))

    train_triples = load_triples(os.path.join(args.data_dir, "train.txt"), entity2id, relation2id)
    valid_triples = load_triples(os.path.join(args.data_dir, "valid.txt"), entity2id, relation2id)
    test_triples = load_triples(os.path.join(args.data_dir, "test.txt"), entity2id, relation2id)

    # Strictly train-only Domain/Range sets (zero validation/test leakage)
    domain_sets: Dict[str, Set[str]] = defaultdict(set)
    range_sets: Dict[str, Set[str]] = defaultdict(set)
    for h, r, t in train_triples:
        domain_sets[r].add(h)
        range_sets[r].add(t)

    rel_domain = {r: sorted(ents) for r, ents in domain_sets.items()}
    rel_range = {r: sorted(ents) for r, ents in range_sets.items()}
    all_entities = sorted(entity2id.keys())

    train_set = set(train_triples)
    all_pos_set = train_set | set(valid_triples) | set(test_triples)

    out_dir = os.path.dirname(os.path.abspath(args.output_prefix))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    splits = [
        ("train", train_triples, train_set, args.max_train_pos),
        ("valid", valid_triples, all_pos_set, 0),
        ("test", test_triples, all_pos_set, 0),
    ]

    for split_name, triples, known_pos, max_pos in splits:
        records = build_split_records(
            pos_triples=triples,
            known_pos=known_pos,
            neg_ratio=args.neg_ratio,
            all_entities=all_entities,
            rel_domain=rel_domain,
            rel_range=rel_range,
            entity2id=entity2id,
            relation2id=relation2id,
            entity2name=entity2name,
            relation2name=relation2name,
            rng=rng,
            max_pos=max_pos,
        )
        out_path = f"{args.output_prefix}-{split_name}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False)
        n_pos = sum(1 for rec in records if rec["output"] == "True")
        n_neg = len(records) - n_pos
        print(f"[{split_name}] Wrote {len(records)} samples (pos={n_pos}, neg={n_neg}) -> {out_path}")


if __name__ == "__main__":
    main()
