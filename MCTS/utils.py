"""Distributed helpers, device setup, and unified SearchStatsTracker for MCTS strategies."""

from datetime import timedelta
import math
from typing import Any

import torch
import torch.distributed as dist


def shard_indices(total_size: int, rank: int, world_size: int) -> list[int]:
    per = total_size // world_size
    rem = total_size % world_size
    start = rank * per + min(rank, rem)
    end = start + per + (1 if rank < rem else 0)
    return list(range(start, end))


def get_device(local_rank: int = 0) -> tuple[torch.device, str]:
    if torch.cuda.is_available():
        return torch.device(f"cuda:{local_rank}"), "cuda"
    return torch.device("cpu"), "cpu"


def init_distributed(rank: int, local_rank: int, world_size: int) -> bool:
    del rank, local_rank
    if world_size <= 1 or dist.is_initialized():
        return False
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend, timeout=timedelta(hours=10))
    return True


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


class SearchStatsTracker:
    """Tracks calls, discoveries, wall time, action Shannon entropy, and budget milestones."""

    MILESTONES = (25, 50, 100, 150, 200)

    def __init__(self, strategy: str = "mcts"):
        self.strategy = strategy
        self.total_pairs_searched = 0
        self.total_pairs_skipped_cardinality = 0
        self.total_discriminator_calls = 0
        self.total_discovered_sum = 0
        self.total_wall_time_sec = 0.0
        self.action_counts: dict[str, int] = {"Graph": 0, "KGE": 0, "LLM": 0}
        self.milestone_discovered_sum: dict[str, int] = {str(m): 0 for m in self.MILESTONES}

    def record_skipped_cardinality(self) -> None:
        self.total_pairs_skipped_cardinality += 1

    def record_pair(
        self,
        budget_used: int,
        timeline: list[tuple[int, int]],
        action_counts: dict[str, int],
        elapsed_sec: float,
        num_discovered: int,
    ) -> None:
        self.total_pairs_searched += 1
        self.total_discriminator_calls += int(budget_used)
        self.total_discovered_sum += int(num_discovered)
        self.total_wall_time_sec += float(elapsed_sec)
        for k in ("Graph", "KGE", "LLM"):
            self.action_counts[k] += int(action_counts.get(k, 0))
        for m in self.MILESTONES:
            val = 0
            for b, cnt in timeline:
                if b <= m:
                    val = cnt
                else:
                    break
            if timeline and timeline[-1][0] <= m:
                val = max(val, int(num_discovered))
            self.milestone_discovered_sum[str(m)] += val

    def to_raw_state(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "total_pairs_searched": self.total_pairs_searched,
            "total_pairs_skipped_cardinality": self.total_pairs_skipped_cardinality,
            "total_discriminator_calls": self.total_discriminator_calls,
            "total_discovered_sum": self.total_discovered_sum,
            "total_wall_time_sec": self.total_wall_time_sec,
            "action_counts": dict(self.action_counts),
            "milestone_discovered_sum": dict(self.milestone_discovered_sum),
        }

    @classmethod
    def merge_raw_states(cls, states: list[dict[str, Any]], total_unique_discovered: int) -> dict[str, Any]:
        strategy = states[0]["strategy"] if states else "unknown"
        total_pairs = sum(s.get("total_pairs_searched", 0) for s in states)
        total_skipped = sum(s.get("total_pairs_skipped_cardinality", 0) for s in states)
        total_calls = sum(s.get("total_discriminator_calls", 0) for s in states)
        total_disc_sum = sum(s.get("total_discovered_sum", 0) for s in states)
        total_wall = sum(s.get("total_wall_time_sec", 0.0) for s in states)

        action_counts = {"Graph": 0, "KGE": 0, "LLM": 0}
        for s in states:
            for k in action_counts:
                action_counts[k] += int(s.get("action_counts", {}).get(k, 0))

        total_actions = sum(action_counts.values())
        entropy = 0.0
        if total_actions > 0:
            for cnt in action_counts.values():
                if cnt > 0:
                    p = cnt / total_actions
                    entropy -= p * math.log2(p)

        milestones = {}
        for m in cls.MILESTONES:
            mk = str(m)
            m_sum = sum(int(s.get("milestone_discovered_sum", {}).get(mk, 0)) for s in states)
            milestones[mk] = {
                "sum_discovered": m_sum,
                "avg_discovered_per_pair": (m_sum / total_pairs) if total_pairs > 0 else 0.0,
                "pairs_counted": total_pairs,
            }

        return {
            "strategy": strategy,
            "total_pairs_searched": total_pairs,
            "total_pairs_skipped_cardinality": total_skipped,
            "total_discriminator_calls": total_calls,
            "total_discovered_sum": total_disc_sum,
            "total_unique_discovered": int(total_unique_discovered),
            "avg_calls_per_pair": (total_calls / total_pairs) if total_pairs > 0 else 0.0,
            "discovery_rate": (total_unique_discovered / total_calls) if total_calls > 0 else 0.0,
            "total_wall_time_sec": round(total_wall, 4),
            "action_counts": action_counts,
            "action_entropy": round(entropy, 6),
            "milestones": milestones,
        }


