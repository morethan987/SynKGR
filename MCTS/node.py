"""MCTS search node base abstractions (Context, SearchNode, SearchRootNode)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


from base_discriminator import BaseDiscriminator
from kg_data_loader import KGDataLoader
from model_calls import OpenKEClient
from setup_logger import rank_logger, setup_logger

_NODE_LOGGER = setup_logger("SearchNode")


@dataclass
class Context:
    rank: int
    sparse_entity: str
    position: str
    relation: str
    unfiltered_entities: set[str]
    output_folder: str
    data_loader: KGDataLoader
    triplet_discriminator: BaseDiscriminator
    kge_model: OpenKEClient
    leaf_threshold: int
    parent: "SearchNode | None" = None


class SearchNode(ABC):
    """Abstract search state representing a candidate entity subset."""

    logger = _NODE_LOGGER

    def __init__(self, context: Context):
        self.rank = context.rank
        self.sparse_entity = context.sparse_entity
        self.position = context.position
        self.relation = context.relation
        self.unfiltered_entities = context.unfiltered_entities
        self.output_folder = context.output_folder
        self.candidate_entities: set[str] = set()
        self.data_loader = context.data_loader
        self.triplet_discriminator = context.triplet_discriminator
        self.kge_model = context.kge_model
        self.leaf_threshold = context.leaf_threshold
        self.parent = context.parent
        self.children: set[SearchNode] | None = None

    @abstractmethod
    def _filter(self) -> set[str]:
        raise NotImplementedError

    def find_children(self) -> set["SearchNode"]:
        return set() if self.children is None else self.children



    def expand(self) -> None:
        if self.children is not None:
            return
        from filters import GraphNode, KGENode, LLMNode

        ctx = self._make_child_context()
        self.children = {GraphNode(ctx), KGENode(ctx), LLMNode(ctx)}

    def is_terminal(self) -> bool:
        return (not self.candidate_entities) or (len(self.candidate_entities) <= self.leaf_threshold)

    def _get_root(self) -> "SearchRootNode":
        cur: SearchNode = self
        while cur.parent is not None:
            cur = cur.parent
        return cur  # type: ignore[return-value]

    def _get_effective_top_p(self, base_top_p: float) -> float:
        root = self._get_root()
        decay_ratio = getattr(root, "decay_ratio", None)
        if decay_ratio is None:
            return min(0.85, base_top_p)
        return min(0.85, decay_ratio * base_top_p / root.BASE_TOP_P)

    def _make_child_context(self) -> Context:
        return Context(
            rank=self.rank,
            sparse_entity=self.sparse_entity,
            position=self.position,
            relation=self.relation,
            unfiltered_entities=self.candidate_entities,
            output_folder=self.output_folder,
            data_loader=self.data_loader,
            triplet_discriminator=self.triplet_discriminator,
            kge_model=self.kge_model,
            leaf_threshold=self.leaf_threshold,
            parent=self,
        )

    def _preprocess_triplet(self, triplet: tuple[str, str, str]) -> dict:
        h_str, r_str, t_str = triplet
        dl = self.data_loader
        input_text = "\nThe input triple: \n( {head}, {rel}, {tail} )\n".format(
            head=dl.get_entity_name(h_str).replace("_", " "),
            rel=dl.get_relation_name(r_str),
            tail=dl.get_entity_name(t_str).replace("_", " "),
        )
        return {
            "input": input_text,
            "embedding_ids": [dl.entity2id[h_str], dl.relation2id[r_str], dl.entity2id[t_str]],
        }

    def evaluate_candidates(self) -> tuple[list[tuple[str, str, str]], int]:
        """Batch-evaluate unseen candidates via discriminator with cross-iteration deduplication."""
        root = self._get_root()
        to_eval: list[tuple[str, str, str]] = []

        for ent in self.candidate_entities:
            if ent in root._evaluated_entities:
                continue
            root._evaluated_entities.add(ent)
            tri = (self.sparse_entity, self.relation, ent) if self.position == "head" else (ent, self.relation, self.sparse_entity)
            if not self.data_loader.triplet_exists(*tri):
                to_eval.append(tri)

        correct: list[tuple[str, str, str]] = []
        if to_eval:
            inputs = [self._preprocess_triplet(t) for t in to_eval]
            results = self.triplet_discriminator.judge_batch(inputs)
            for tri, res in zip(to_eval, results):
                if res["is_correct"]:
                    correct.append(tri)
                    conf = float(res.get("confidence", res.get("p_true", 1.0)))
                    prev = root._discovered_conf.get(tri)
                    if prev is None or conf > prev:
                        root._discovered_conf[tri] = conf

        rank_logger(self.logger, self.rank)(
            f"Evaluated {len(to_eval)}/{len(self.candidate_entities)} new candidates -> {len(correct)} positive"
        )
        return correct, len(to_eval)


class SearchRootNode(SearchNode):
    """Root node holding per-pair filter caches, geometric decay ratio, and evaluated-entity registry."""

    BASE_TOP_P = 0.3

    def __init__(self, context: Context, target_depth: int = 4):
        super().__init__(context)
        self.candidate_entities = set(context.unfiltered_entities)
        self._kge_rank_map: dict[str, int] | None = None
        self._graph_rank_map: dict[str, int] | None = None
        self._llm_rank_map: dict[str, int] | None = None
        self._evaluated_entities: set[str] = set()
        self._discovered_conf: dict[tuple[str, str, str], float] = {}

        n_root = len(self.candidate_entities)
        if n_root > self.leaf_threshold and target_depth > 0:
            self.decay_ratio: float | None = (self.leaf_threshold / n_root) ** (1.0 / target_depth)
        else:
            self.decay_ratio = None

    def _filter(self) -> set[str]:
        return self.candidate_entities


