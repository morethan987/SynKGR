"""Filter node implementations (KGENode, GraphNode, LLMNode) for MCTS search.

Fixes over legacy implementation:
- GraphNode checks the TRUE candidate-side edge direction (tail incoming / head outgoing)
  and applies log-normalized popularity so Jaccard similarity is never drowned.
- LLMNode uses pre-stacked matrix-vector dot products instead of per-call np.array stacking.
"""

import math

import numpy as np

from node import Context, SearchNode


def _apply_cached_rank_filter(
    unfiltered: set[str], rank_map: dict[str, int], effective_top_p: float
) -> set[str]:
    ranked = sorted(unfiltered, key=lambda e: rank_map.get(e, float("inf")))
    keep = max(1, int(len(ranked) * effective_top_p))
    if len(ranked) > 1 and keep >= len(ranked):
        keep = len(ranked) - 1
    return set(ranked[:keep])


class KGENode(SearchNode):
    """Embedding-geometry filter backed by Stage-1 OpenKE scores."""

    def __init__(self, context: Context):
        super().__init__(context)
        self.candidate_entities = self._filter()

    def _filter(self, top_p: float = 0.3) -> set[str]:
        if not self.unfiltered_entities:
            return set()
        root = self._get_root()
        if root._kge_rank_map is None:
            cand_list = list(root.unfiltered_entities)
            cand_ids = [self.data_loader.entity2id[e] for e in cand_list if e in self.data_loader.entity2id]
            sparse_id = self.data_loader.entity2id[self.sparse_entity]
            rel_id = self.data_loader.relation2id[self.relation]
            if self.position == "head":
                id2score = self.kge_model.get_tail2score(sparse_id, rel_id, cand_ids)
            else:
                id2score = self.kge_model.get_head2score(rel_id, sparse_id, cand_ids)
            ranked = sorted(id2score.items(), key=lambda kv: kv[1], reverse=True)
            root._kge_rank_map = {
                self.data_loader.id2entity[eid]: idx
                for idx, (eid, _) in enumerate(ranked)
                if eid in self.data_loader.id2entity
            }
        return _apply_cached_rank_filter(
            self.unfiltered_entities, root._kge_rank_map, self._get_effective_top_p(top_p)
        )


class GraphNode(SearchNode):
    """Local topological filter combining 1-hop Jaccard similarity and normalized directional popularity."""

    def __init__(self, context: Context):
        super().__init__(context)
        self.candidate_entities = self._filter()

    def _filter(self, top_p: float = 0.5) -> set[str]:
        if not self.unfiltered_entities:
            return set()
        root = self._get_root()
        if root._graph_rank_map is None:
            sparse_nbrs = self.data_loader.get_one_hop_neighbors(self.sparse_entity)
            # When sparse entity is head, candidate fills tail (check incoming rel_tail_deg), and vice versa
            deg_map = (
                self.data_loader.rel_tail_deg if self.position == "head" else self.data_loader.rel_head_deg
            )
            raw_pops = [deg_map.get((e, self.relation), 0) for e in root.unfiltered_entities]
            max_log_pop = math.log1p(max(raw_pops)) if raw_pops else 1.0
            max_log_pop = max(max_log_pop, 1e-6)

            # Inverted 2-hop counting avoids O(|C|) frozenset union/intersection allocations.
            inter_cnt: dict[str, int] = {}
            cands_set = root.unfiltered_entities
            for u in sparse_nbrs:
                for v in self.data_loader.get_one_hop_neighbors(u):
                    if v in cands_set:
                        inter_cnt[v] = inter_cnt.get(v, 0) + 1
            n_sparse = len(sparse_nbrs)
            scores: dict[str, float] = {}
            for ent in cands_set:
                n_cand = len(self.data_loader.get_one_hop_neighbors(ent))
                inter = inter_cnt.get(ent, 0)
                union_sz = n_sparse + n_cand - inter
                jaccard = (inter / union_sz) if union_sz else 0.0
                norm_pop = math.log1p(deg_map.get((ent, self.relation), 0)) / max_log_pop
                scores[ent] = 0.5 * jaccard + 0.5 * norm_pop

            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            root._graph_rank_map = {e: idx for idx, (e, _) in enumerate(ranked)}
        return _apply_cached_rank_filter(
            self.unfiltered_entities, root._graph_rank_map, self._get_effective_top_p(top_p)
        )


class LLMNode(SearchNode):
    """Semantic embedding filter using pre-stacked float32 matrix dot product."""

    def __init__(self, context: Context):
        super().__init__(context)
        self.candidate_entities = self._filter()

    def _target_embedding(self) -> np.ndarray:
        dl = self.data_loader
        targets = dl.get_neighbors_with_relation(self.sparse_entity, self.relation, self.position)
        rows = [dl.ent_to_emb_row[e] for e in targets if e in dl.ent_to_emb_row]
        if not rows:
            rows = [dl.ent_to_emb_row[e] for e in dl.get_one_hop_neighbors(self.sparse_entity) if e in dl.ent_to_emb_row]
        if not rows and self.sparse_entity in dl.ent_to_emb_row:
            rows = [dl.ent_to_emb_row[self.sparse_entity]]
        if not rows:
            return np.zeros(dl.ent_emb_matrix.shape[1], dtype=np.float32)
        return dl.ent_emb_matrix[rows].mean(axis=0)


    def _filter(self, top_p: float = 0.3) -> set[str]:
        if not self.unfiltered_entities:
            return set()
        root = self._get_root()
        if root._llm_rank_map is None:
            dl = self.data_loader
            cands = [e for e in root.unfiltered_entities if e in dl.ent_to_emb_row]
            if not cands:
                root._llm_rank_map = {}
            else:
                rows = np.fromiter((dl.ent_to_emb_row[e] for e in cands), dtype=np.int64, count=len(cands))
                query_vec = self._target_embedding()
                scores = dl.ent_emb_matrix[rows] @ query_vec
                order = np.argsort(-scores)
                root._llm_rank_map = {cands[int(i)]: rank for rank, i in enumerate(order)}
        return _apply_cached_rank_filter(
            self.unfiltered_entities, root._llm_rank_map, self._get_effective_top_p(top_p)
        )
