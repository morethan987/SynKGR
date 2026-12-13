"""LLM discriminator factory with deterministic rank-0 DDP threshold calibration."""

import os
import random

import torch
import torch.distributed as dist

from base_discriminator import BaseDiscriminator
from kg_data_loader import KGDataLoader

_DTYPE_MAP = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype '{dtype}'. Choose from {sorted(_DTYPE_MAP)}")
    return _DTYPE_MAP[key]


def prepare_llm_calibration_data(
    data_loader: KGDataLoader,
    valid_path: str | None,
    num_neg_per_positive: int = 10,
    max_samples: int = 2000,
    seed: int = 42,
) -> list[dict]:
    """Build deterministic positive + corrupted-tail validation samples for LLM calibration."""
    if not valid_path or not os.path.isfile(valid_path):
        return []

    rng = random.Random(seed)
    ent2id = data_loader.entity2id
    rel2id = data_loader.relation2id
    all_ent_ids = list(ent2id.values())
    samples: list[dict] = []

    with open(valid_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            h_s, r_s, t_s = parts
            h_id, r_id, t_id = ent2id.get(h_s), rel2id.get(r_s), ent2id.get(t_s)
            if h_id is None or r_id is None or t_id is None:
                continue
            h_name = data_loader.get_entity_name(h_s).replace("_", " ")
            r_name = data_loader.get_relation_name(r_s)
            t_name = data_loader.get_entity_name(t_s).replace("_", " ")
            samples.append(
                {
                    "input": f"\nThe input triple: \n( {h_name}, {r_name}, {t_name} )\n",
                    "embedding_ids": [h_id, r_id, t_id],
                    "label": 1,
                }
            )
            for _ in range(num_neg_per_positive):
                neg_id = rng.choice(all_ent_ids)
                if neg_id == t_id:
                    continue
                neg_s = data_loader.id2entity.get(neg_id, "")
                if not neg_s:
                    continue
                neg_name = data_loader.get_entity_name(neg_s).replace("_", " ")
                samples.append(
                    {
                        "input": f"\nThe input triple: \n( {h_name}, {r_name}, {neg_name} )\n",
                        "embedding_ids": [h_id, r_id, neg_id],
                        "label": 0,
                    }
                )

    if len(samples) > max_samples:
        rng.shuffle(samples)
        samples = samples[:max_samples]
    return samples


def create_llm_discriminator(
    data_loader: KGDataLoader,
    device: str | torch.device,
    llm_path: str,
    lora_path: str,
    embedding_path: str,
    valid_path: str | None = None,
    dtype: str | torch.dtype = "bf16",
    batch_size: int = 32,
) -> BaseDiscriminator:
    """Instantiate KoPA LLM discriminator with rank-0 deterministic calibration broadcast."""
    from LLM_Discriminator.discriminator import TriplesDiscriminator

    disc = TriplesDiscriminator(
        llm_path=llm_path,
        lora_path=lora_path,
        embedding_path=embedding_path,
        device=device,
        dtype=resolve_dtype(dtype),
        batch_size=batch_size,
    )
    is_ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_ddp else 0
    if rank == 0:
        cal_data = prepare_llm_calibration_data(data_loader, valid_path)
        if cal_data:
            disc.calibrate(cal_data)
    if is_ddp:
        th_box = [disc.default_threshold]
        dist.broadcast_object_list(th_box, src=0)
        disc.default_threshold = float(th_box[0])
    return disc
