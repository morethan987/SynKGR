"""Evaluate fine-tuned KoPA LLM triple discriminator (single-GPU or DDP, bf16 default)."""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import torch
import torch.distributed as dist

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, os.path.dirname(_THIS_DIR))
from discriminator import TriplesDiscriminator


def _compute_metrics(labels: np.ndarray, scores: np.ndarray, thresh: float) -> dict[str, float]:
    preds = (scores >= thresh).astype(int)
    fp = int(np.sum((preds == 1) & (labels == 0)))
    tn = int(np.sum((preds == 0) & (labels == 0)))
    return {
        "threshold": round(float(thresh), 4),
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "precision": round(float(precision_score(labels, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(labels, preds, zero_division=0)), 4),
        "fpr": round(float(fp / max(1, fp + tn)), 4),
        "auc": round(float(roc_auc_score(labels, scores)), 4) if len(np.unique(labels)) > 1 else 0.0,
    }


def main(args: argparse.Namespace) -> None:
    is_ddp = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if is_ddp:
        dist.init_process_group(backend="nccl")
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    else:
        rank, local_rank, world_size = 0, 0, 1

    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    emb_path = args.embedding_path or os.path.join(args.lora_path, "embeddings.pth")
    disc = TriplesDiscriminator(
        llm_path=args.llm_path,
        lora_path=args.lora_path,
        embedding_path=emb_path,
        device=device,
        dtype=dtype_map[args.dtype],
        batch_size=args.batch_size,
    )

    with open(args.test_json, encoding="utf-8") as f:
        test_data = json.load(f)
    local_slice = test_data[rank::world_size]
    preds = disc.judge_batch(local_slice)
    local_pairs = [(p["confidence"], 1 if "True" in item["output"] else 0) for p, item in zip(preds, local_slice)]

    if is_ddp:
        gathered: list[list[tuple[float, int]]] = [[] for _ in range(world_size)]
        dist.barrier()
        dist.all_gather_object(gathered, local_pairs)
        if rank != 0:
            dist.destroy_process_group()
            return

        all_pairs = [x for sub in gathered for x in sub]

    else:
        all_pairs = local_pairs

    scores = np.array([s for s, _ in all_pairs], dtype=np.float64)
    labels = np.array([y for _, y in all_pairs], dtype=np.int64)
    m_def = _compute_metrics(labels, scores, 0.5)

    best_f1, best_th = -1.0, 0.5
    for th in np.percentile(scores, np.arange(5, 96, 2)):
        m = _compute_metrics(labels, scores, float(th))
        if m["f1"] > best_f1:
            best_f1, best_th = m["f1"], float(th)
    m_cal = _compute_metrics(labels, scores, best_th)

    report = {"total_samples": len(labels), "default_0.5": m_def, "calibrated": m_cal}
    print(json.dumps(report, indent=2))
    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate KoPA LLM triple discriminator")
    p.add_argument("--llm_path", "--base_model", dest="llm_path", required=True)
    p.add_argument("--lora_path", "--lora_weights", dest="lora_path", required=True)
    p.add_argument("--embedding_path", default=None)
    p.add_argument("--test_json", "--test_data", dest="test_json", required=True)
    p.add_argument("--output_json", default=None)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    main(p.parse_args())
