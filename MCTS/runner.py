"""Unified distributed MCTS runner for sparse KG auxiliary triple discovery."""

import argparse
from collections import defaultdict
import json
import math
import os
import sys
import time
from typing import Any

import torch
import torch.distributed as dist
from tqdm.auto import tqdm
from transformers.utils import logging as hf_logging

from checkpoint import AsyncCheckpointManager
from discriminator_factory import create_llm_discriminator
from kg_data_loader import KGDataLoader
from mcts_tree import MCTS
from model_calls import OpenKEClient
from node import Context, SearchRootNode
from rollout_policy import MomentumRewardPolicy
from setup_logger import rank_logger, setup_logger
from utils import SearchStatsTracker, cleanup_distributed, get_device, init_distributed, shard_indices

hf_logging.set_verbosity_error()


class MCTSRunner:
    """Single clean DDP MCTS runner (replaces duplicated SearchRunner + KGEnhancer)."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.logger = setup_logger(self.__class__.__name__)
        self.rank = int(os.environ.get("RANK", 0))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.device, self.device_type = get_device(self.local_rank)
        if self.device_type == "cuda":
            torch.cuda.set_device(self.device)
        self.is_distributed = init_distributed(self.rank, self.local_rank, self.world_size)

        self.ckpt = AsyncCheckpointManager(args.output_folder, self.rank, "mcts", self.logger)
        self.budget_weights = self._load_budget_weights(args.processed_data)

        raw_data = torch.load(args.processed_data, map_location="cpu", weights_only=False)
        already_done = self.ckpt.load_all_processed_entities(self.world_size)
        self.processed_data = {k: v for k, v in raw_data.items() if k not in already_done}
        self.processed_entities, self.local_triplets, self.local_conf = self.ckpt.load_rank_state()

        self.data_loader = KGDataLoader(
            entity2name_path=f"{args.data_folder}/entity2name.txt",
            entity2embedding_path=args.entity2embedding_path,
            relation2id_path=f"{args.data_folder}/relation2id.txt",
            entity2id_path=f"{args.data_folder}/entity2id.txt",
            kg_path=f"{args.data_folder}/train.txt",
        )
        self.kge_model = OpenKEClient(
            path=args.kge_path, model_name=args.kge_model_name, rank=self.rank, local_rank=self.local_rank
        )
        self.discriminator = create_llm_discriminator(
            data_loader=self.data_loader,
            device=self.device,
            llm_path=args.llm_path,
            lora_path=args.lora_path,
            embedding_path=args.embedding_path,
            valid_path=f"{args.data_folder}/valid.txt",
            dtype=args.dtype,
            batch_size=args.batch_size,
        )
        self.mcts = MCTS(
            rank=self.rank,
            exploration_weight=args.exploration_weight,
            rollout_policy=MomentumRewardPolicy(rank=self.rank, exploration_factor=1.414),
            adaptive_exploration=args.adaptive_exploration,
        )
        self.all_entities = set(self.data_loader.entity2name.keys())
        self.stats_tracker = SearchStatsTracker(strategy="mcts")
        self.sample_traces: list[dict[str, Any]] = []

    @staticmethod
    def _load_budget_weights(processed_data_path: str) -> dict[str, float]:
        wp = f"{processed_data_path}.budget_weights.json"
        if not os.path.isfile(wp):
            return {}
        with open(wp, encoding="utf-8") as f:
            payload = json.load(f)
        mults = payload.get("budget_multipliers", payload) if isinstance(payload, dict) else {}
        return {k: float(v) for k, v in mults.items()}

    def _resolve_candidates(self, entity: str, relation: str, position: str) -> set[str]:
        if not self.args.enable_type_constraint:
            return self.all_entities - {entity}
        known_schema = (
            relation in self.data_loader.rel_range if position == "head" else relation in self.data_loader.rel_domain
        )
        if not known_schema:
            return self.all_entities - {entity}
        return self.data_loader.get_type_constrained_candidates(
            entity,
            relation,
            position,
            enable_cardinality_gating=self.args.enable_cardinality_gating,
            cardinality_threshold=self.args.cardinality_threshold,
        )

    def _search_pair(self, entity: str, position: str, relation: str, pair_budget: int) -> set[tuple[str, str, str]]:
        if self.args.enable_cardinality_gating and self.data_loader.is_cardinality_gated(
            entity, relation, position, self.args.cardinality_threshold
        ):
            self.stats_tracker.record_skipped_cardinality()
            return set()

        candidates = self._resolve_candidates(entity, relation, position)
        if not candidates:
            return set()
        ctx = Context(
            rank=self.rank,
            sparse_entity=entity,
            position=position,
            relation=relation,
            unfiltered_entities=candidates,
            output_folder=self.args.output_folder,
            data_loader=self.data_loader,
            triplet_discriminator=self.discriminator,
            kge_model=self.kge_model,
            leaf_threshold=self.args.leaf_threshold,
            parent=None,
        )
        root = SearchRootNode(context=ctx, target_depth=self.args.target_depth)
        self.mcts.reset()

        found_pair: set[tuple[str, str, str]] = set()
        budget_used, zero_streak = 0, 0
        timeline: list[tuple[int, int]] = []
        pair_actions = {"Graph": 0, "KGE": 0, "LLM": 0}
        t0 = time.perf_counter()

        for _ in range(self.args.mcts_iterations):
            if budget_used >= pair_budget or len(root._evaluated_entities) >= len(root.candidate_entities):
                break
            found, inc = self.mcts.do_iteration(root, budget_used=budget_used, total_budget=pair_budget)
            found_pair.update(found)
            budget_used += inc
            timeline.append((budget_used, len(found_pair)))
            for k in pair_actions:
                pair_actions[k] += self.mcts.last_action_counts.get(k, 0)
            zero_streak = (zero_streak + 1) if inc == 0 else 0
            if zero_streak >= 5:
                break

        elapsed = time.perf_counter() - t0
        if self.args.max_aux_per_pair > 0 and len(found_pair) > self.args.max_aux_per_pair:
            ranked = sorted(found_pair, key=lambda t: root._discovered_conf.get(t, 0.0), reverse=True)
            found_pair = set(ranked[: self.args.max_aux_per_pair])

        for tri in found_pair:
            conf = float(root._discovered_conf.get(tri, 1.0))
            if tri not in self.local_conf or conf > self.local_conf[tri]:
                self.local_conf[tri] = conf

        self.stats_tracker.record_pair(budget_used, timeline, pair_actions, elapsed, len(found_pair))
        if len(self.sample_traces) < 5:
            self.sample_traces.append(
                {
                    "sparse_entity": entity,
                    "sparse_entity_name": self.data_loader.get_entity_name(entity),
                    "position": position,
                    "relation": relation,
                    "relation_name": self.data_loader.get_relation_name(relation),
                    "initial_candidates": len(candidates),
                    "budget_limit": pair_budget,
                    "budget_used": budget_used,
                    "num_discovered": len(found_pair),
                    "elapsed_sec": round(elapsed, 4),
                    "action_counts": dict(pair_actions),
                    "tree": self.mcts.export_tree_trace(root),
                }
            )
        return found_pair

    def run(self) -> None:
        items = list(self.processed_data.items())
        local_items = [items[i] for i in shard_indices(len(items), self.rank, self.world_size)]
        progress = tqdm(total=len(local_items), desc=f"[mcts] r{self.rank}", disable=(self.rank != 0))
        since_save = 0

        for entity, pos_rels in local_items:
            if entity in self.processed_entities:
                progress.update(1)
                continue
            for position, relation in pos_rels:
                mult = self.budget_weights.get(relation, 1.0)
                pair_budget = max(self.args.leaf_threshold, int(round(self.args.budget_per_entity * mult)))
                self.local_triplets.update(self._search_pair(entity, position, relation, pair_budget))
            self.processed_entities.add(entity)
            since_save += 1
            if since_save >= self.args.checkpoint_interval:
                self.ckpt.save_async(self.processed_entities, self.local_triplets, self.local_conf)
                since_save = 0
            progress.update(1)

        progress.close()
        self.ckpt.join()
        self.ckpt.save_sync(self.processed_entities, self.local_triplets, self.local_conf)


        local_conf_str = {f"{h}\t{r}\t{t}": float(c) for (h, r, t), c in self.local_conf.items()}
        local_stats = self.stats_tracker.to_raw_state()

        if self.is_distributed:
            dist.barrier()
            g_tri = [None] * self.world_size if self.rank == 0 else None
            g_conf = [None] * self.world_size if self.rank == 0 else None
            g_stats = [None] * self.world_size if self.rank == 0 else None
            g_trc = [None] * self.world_size if self.rank == 0 else None
            dist.gather_object(list(self.local_triplets), g_tri, dst=0)
            dist.gather_object(local_conf_str, g_conf, dst=0)
            dist.gather_object(local_stats, g_stats, dst=0)
            dist.gather_object(self.sample_traces, g_trc, dst=0)
            if self.rank != 0:
                return
            all_tri = {tuple(t) for sub in g_tri for t in sub}
            all_conf: dict[str, float] = {}
            for cd in g_conf:
                for k, v in cd.items():
                    if k not in all_conf or v > all_conf[k]:
                        all_conf[k] = float(v)
            all_stats = g_stats
            all_traces = [tr for sub in g_trc for tr in sub][:5]
        else:
            all_tri = set(self.local_triplets)
            all_conf = local_conf_str
            all_stats = [local_stats]
            all_traces = self.sample_traces[:5]

        # Cardinality-matched output capacity directly from train-only (avg_tails, avg_heads):
        # K(r, head) = min(K_max, max(1, floor(avg_t_r))), K(r, tail) = min(K_max, max(1, floor(avg_h_r))).
        # Eliminates separate post-filtering and per-dataset tau_min; Stage-3 dual truncation handles noise.
        k_cap = int(getattr(self.args, "max_cardinality_cap", 0))
        if k_cap > 0:
            ordered = sorted(all_tri, key=lambda tri: all_conf.get(f"{tri[0]}\t{tri[1]}\t{tri[2]}", 0.0), reverse=True)
            hr_cnt: dict[tuple[str, str], int] = defaultdict(int)
            tr_cnt: dict[tuple[str, str], int] = defaultdict(int)
            bounded: list[tuple[str, str, str]] = []
            for h, r, t in ordered:
                kh = min(k_cap, max(1, int(math.floor(self.data_loader.rel_avg_tails.get(r, 1.0)))))
                kt = min(k_cap, max(1, int(math.floor(self.data_loader.rel_avg_heads.get(r, 1.0)))))
                if hr_cnt[(h, r)] >= kh or tr_cnt[(t, r)] >= kt:
                    continue
                hr_cnt[(h, r)] += 1
                tr_cnt[(t, r)] += 1
                bounded.append((h, r, t))
            selected_tri = sorted(bounded)
        else:
            selected_tri = sorted(all_tri)

        os.makedirs(self.args.output_folder, exist_ok=True)
        with open(os.path.join(self.args.output_folder, "discovered_triplets.txt"), "w", encoding="utf-8") as f:
            f.writelines(f"{h}\t{r}\t{t}\n" for h, r, t in selected_tri)
        final_conf = {f"{h}\t{r}\t{t}": round(float(all_conf.get(f"{h}\t{r}\t{t}", 1.0)), 6) for h, r, t in selected_tri}
        with open(os.path.join(self.args.output_folder, "auxiliary_triples_confidence.json"), "w", encoding="utf-8") as f:
            json.dump(final_conf, f, ensure_ascii=False)
        summary = SearchStatsTracker.merge_raw_states(all_stats, total_unique_discovered=len(selected_tri))
        with open(os.path.join(self.args.output_folder, "search_stats.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        with open(os.path.join(self.args.output_folder, "sample_traces.json"), "w", encoding="utf-8") as f:
            json.dump(all_traces, f, ensure_ascii=False, indent=2)
        rank_logger(self.logger, self.rank)(
            f"Finished MCTS: {len(selected_tri)}/{len(all_tri)} cardinality-bounded unique triples (K_max={k_cap})"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SynKGR Distributed MCTS Runner")
    p.add_argument("--data_folder", required=True)
    p.add_argument("--processed_data", required=True)
    p.add_argument("--output_folder", default="MCTS/output")
    p.add_argument("--entity2embedding_path", required=True)
    p.add_argument("--kge_path", required=True)
    p.add_argument("--llm_path", required=True)
    p.add_argument("--lora_path", required=True)
    p.add_argument("--embedding_path", required=True)
    p.add_argument("--root_dir", default=".")
    p.add_argument("--dtype", default="bf16", choices=["fp32", "fp16", "bf16"])
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--exploration_weight", type=float, default=1.0)
    p.add_argument("--leaf_threshold", type=int, default=32)
    p.add_argument("--mcts_iterations", type=int, default=10)
    p.add_argument("--budget_per_entity", type=int, default=200)
    p.add_argument("--checkpoint_interval", type=int, default=50)
    p.add_argument("--target_depth", type=int, default=4)
    p.add_argument("--kge_model_name", default="RotatE", choices=["RotatE", "TransE", "ComplEx"])
    p.add_argument("--enable_type_constraint", action="store_true", default=True)
    p.add_argument("--no_type_constraint", action="store_false", dest="enable_type_constraint")
    p.add_argument("--enable_cardinality_gating", action="store_true")
    p.add_argument("--cardinality_threshold", type=float, default=1.5)
    p.add_argument("--max_aux_per_pair", type=int, default=0)
    p.add_argument("--max_cardinality_cap", type=int, default=5, help="Global cardinality capacity cap K_max (0 disables)")
    p.add_argument("--adaptive_exploration", action="store_true")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(args.root_dir)
    MCTSRunner(args).run()
    cleanup_distributed()
