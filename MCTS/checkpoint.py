"""Async atomic checkpoint manager for distributed MCTS/strategy runners."""

import json
import os
import threading

from setup_logger import rank_logger


class AsyncCheckpointManager:
    def __init__(self, output_folder: str, rank: int, strategy_name: str, logger):
        self.output_folder = output_folder
        self.rank = rank
        self.strategy_name = strategy_name
        self.logger = logger
        os.makedirs(os.path.join(output_folder, "checkpoints"), exist_ok=True)
        self.filepath = os.path.join(output_folder, f"checkpoints/checkpoint_rank_{rank}.json")
        self._thread: threading.Thread | None = None

    def load_all_processed_entities(self, world_size: int) -> set[str]:
        processed: set[str] = set()
        for r in range(world_size):
            fp = os.path.join(self.output_folder, f"checkpoints/checkpoint_rank_{r}.json")
            if not os.path.isfile(fp):
                continue
            with open(fp, encoding="utf-8") as f:
                processed.update(json.load(f).get("processed_entities", []))
        return processed

    def load_rank_state(self) -> tuple[set[str], set[tuple[str, str, str]], dict[tuple[str, str, str], float]]:
        if not os.path.isfile(self.filepath):
            return set(), set(), {}
        try:
            with open(self.filepath, encoding="utf-8") as f:
                data = json.load(f)
            processed = set(data.get("processed_entities", []))
            triplets = {tuple(t) for t in data.get("discovered_triplets", []) if len(t) == 3}
            conf: dict[tuple[str, str, str], float] = {}
            for k, v in data.get("discovered_conf", {}).items():
                parts = k.split("\t")
                if len(parts) == 3:
                    conf[(parts[0], parts[1], parts[2])] = float(v)
            rank_logger(self.logger, self.rank)(
                f"Loaded checkpoint: {len(processed)} entities, {len(triplets)} triplets"
            )
            return processed, triplets, conf
        except Exception as exc:
            rank_logger(self.logger, self.rank)(f"Checkpoint load failed ({exc}); starting fresh.")
            return set(), set(), {}

    def _write_atomic(self, payload: dict) -> None:
        tmp = self.filepath + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

            os.replace(tmp, self.filepath)
        except Exception as exc:
            rank_logger(self.logger, self.rank)(f"Async checkpoint write failed: {exc}")

    def _build_payload(
        self,
        processed_entities: set[str],
        triplets: set[tuple[str, str, str]],
        conf_map: dict[tuple[str, str, str], float],
    ) -> dict:
        return {
            "processed_entities": list(processed_entities),
            "discovered_triplets": [list(t) for t in triplets],
            "discovered_conf": {f"{h}\t{r}\t{t}": float(c) for (h, r, t), c in conf_map.items()},
            "strategy": self.strategy_name,
            "entity_count": len(processed_entities),
            "triplet_count": len(triplets),
        }

    def save_async(
        self,
        processed_entities: set[str],
        triplets: set[tuple[str, str, str]],
        conf_map: dict[tuple[str, str, str], float],
    ) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        payload = self._build_payload(processed_entities, triplets, conf_map)
        self._thread = threading.Thread(target=self._write_atomic, args=(payload,), daemon=True)
        self._thread.start()

    def save_sync(
        self,
        processed_entities: set[str],
        triplets: set[tuple[str, str, str]],
        conf_map: dict[tuple[str, str, str], float],
    ) -> None:
        self.join()
        self._write_atomic(self._build_payload(processed_entities, triplets, conf_map))


    def join(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._thread.join()
