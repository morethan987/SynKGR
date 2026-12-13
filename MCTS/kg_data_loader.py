"""Lean KGDataLoader with precomputed neighbor sets, relation counts, and single stacked embedding matrix."""

from collections import defaultdict
import os

import numpy as np
import torch

from setup_logger import setup_logger
from train_stats import compute_train_stats


def _load_tsv_map(path: str, value_cast=str) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                k, v = line.split("\t", 1)
                out[k] = value_cast(v)
    return out


class KGDataLoader:
    """Loads train-only KG graph, entity metadata, and pre-indexed filter structures."""

    def __init__(
        self,
        entity2name_path: str,
        entity2embedding_path: str,
        relation2id_path: str,
        entity2id_path: str,
        kg_path: str,
        relation2name_path: str | None = None,
    ):
        self.logger = setup_logger(self.__class__.__name__)
        self.entity2name: dict[str, str] = _load_tsv_map(entity2name_path)
        self.relation2id: dict[str, int] = _load_tsv_map(relation2id_path, int)
        self.entity2id: dict[str, int] = _load_tsv_map(entity2id_path, int)
        self.id2entity = {v: k for k, v in self.entity2id.items()}
        self.id2relation = {v: k for k, v in self.relation2id.items()}

        if relation2name_path is None and kg_path:
            cand = os.path.join(os.path.dirname(kg_path), "relation2name.txt")
            if os.path.isfile(cand):
                relation2name_path = cand
        self.relation2name: dict[str, str] = _load_tsv_map(relation2name_path) if relation2name_path else {}

        # Single stacked float32 matrix (no duplicate dict copy in RAM)
        raw_embs = torch.load(entity2embedding_path, map_location="cpu", weights_only=False)
        ent_keys = list(raw_embs.keys())
        self.ent_to_emb_row: dict[str, int] = {e: i for i, e in enumerate(ent_keys)}
        self.ent_emb_matrix: np.ndarray = (
            np.stack(
                [
                    (raw_embs[e].detach().float().cpu().numpy() if torch.is_tensor(raw_embs[e]) else np.asarray(raw_embs[e], dtype=np.float32))
                    for e in ent_keys
                ],
                axis=0,
            ).astype(np.float32)
            if ent_keys
            else np.zeros((0, 1), dtype=np.float32)
        )
        del raw_embs

        stats = compute_train_stats(train_path=kg_path, cardinality_threshold=1.5)
        self.kg_triplets = stats.triples
        self.outgoing_rel_set = stats.outgoing_rels
        self.incoming_rel_set = stats.incoming_rels
        self.rel_domain = stats.rel_domain
        self.rel_range = stats.rel_range
        self.soft_rel_domain = stats.soft_rel_domain
        self.soft_rel_range = stats.soft_rel_range
        self.rel_avg_tails = stats.rel_avg_tails
        self.rel_avg_heads = stats.rel_avg_heads

        self.outgoing_edges: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.incoming_edges: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.rel_head_deg: dict[tuple[str, str], int] = defaultdict(int)
        self.rel_tail_deg: dict[tuple[str, str], int] = defaultdict(int)
        one_hop: dict[str, set[str]] = defaultdict(set)

        for h, r, t in self.kg_triplets:
            self.outgoing_edges[h].append((r, t))
            self.incoming_edges[t].append((r, h))
            self.rel_head_deg[(h, r)] += 1
            self.rel_tail_deg[(t, r)] += 1
            one_hop[h].add(t)
            one_hop[t].add(h)

        self.one_hop_neighbors: dict[str, frozenset[str]] = {e: frozenset(ns) for e, ns in one_hop.items()}

    def has_relation_in_position(self, entity: str, relation: str, position: str) -> bool:
        if position == "head":
            return relation in self.outgoing_rel_set.get(entity, ())
        if position == "tail":
            return relation in self.incoming_rel_set.get(entity, ())
        raise ValueError(f"Invalid position '{position}'")

    def is_cardinality_gated(self, entity: str, relation: str, position: str, threshold: float = 1.5) -> bool:
        if position == "head":
            return self.rel_avg_tails.get(relation, float("inf")) < threshold and self.has_relation_in_position(
                entity, relation, "head"
            )
        if position == "tail":
            return self.rel_avg_heads.get(relation, float("inf")) < threshold and self.has_relation_in_position(
                entity, relation, "tail"
            )
        return False

    def get_type_constrained_candidates(
        self,
        entity: str,
        relation: str,
        position: str,
        enable_cardinality_gating: bool = False,
        cardinality_threshold: float = 1.5,
    ) -> set[str]:
        if position == "head":
            is_inj_tail = self.rel_avg_heads.get(relation, float("inf")) < cardinality_threshold
            if enable_cardinality_gating and is_inj_tail:
                base = set(self.soft_rel_range.get(relation, ())) - set(self.rel_range.get(relation, ()))
            else:
                base = set(self.rel_range.get(relation, ()))
        else:
            is_func_head = self.rel_avg_tails.get(relation, float("inf")) < cardinality_threshold
            if enable_cardinality_gating and is_func_head:
                base = set(self.soft_rel_domain.get(relation, ())) - set(self.rel_domain.get(relation, ()))
            else:
                base = set(self.rel_domain.get(relation, ()))
        base.discard(entity)
        return base

    def get_one_hop_neighbors(self, entity: str) -> frozenset[str]:
        return self.one_hop_neighbors.get(entity, frozenset())

    def get_neighbors_with_relation(self, entity: str, relation: str, position: str) -> set[str]:
        edges = self.outgoing_edges.get(entity, ()) if position == "head" else self.incoming_edges.get(entity, ())
        return {nbr for r, nbr in edges if r == relation}

    def get_entity_name(self, entity_id: str) -> str:
        return self.entity2name.get(entity_id, entity_id)

    def get_relation_name(self, rel_code: str) -> str:
        return self.relation2name.get(rel_code, rel_code.replace("/", " ").strip())

    def triplet_exists(self, head: str, relation: str, tail: str) -> bool:
        return (head, relation, tail) in self.kg_triplets
