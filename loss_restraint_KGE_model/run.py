"""Thin entrypoint dispatching Stage-3 noise-robust CompGCN-ComplEx training and evaluation."""

import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cli import parse_args
from dataset import load_kg_data
from evaluator import Evaluator
from helper import get_logger
from model import CompGCNComplEx
from trainer import Trainer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(argv=None) -> None:
    params = parse_args(argv)
    set_seed(params.seed)
    device = torch.device(f"cuda:{params.gpu}") if (params.gpu != "-1" and torch.cuda.is_available()) else torch.device("cpu")

    os.makedirs(params.save_dir, exist_ok=True)
    logger = get_logger(params.name, params.save_dir)
    logger.info(f"Running mode={params.mode} on {device} | dataset={params.dataset} | name={params.name}")

    arch_keys = {
        "dataset", "opn", "embed_dim", "gcn_layer", "adapt_aggr", "gcn_act", "gcn_residual",
        "bias", "dropout", "hid_drop", "semantic_init", "semantic_init_path",
        "semantic_gate_init", "semantic_drop", "aux_triples", "aux_confidence", "aux_mode",
        "dual_truncation", "graph_gate_mode",
    }
    ckpt_path = os.path.join(params.save_dir, f"{params.name}.pth")
    ckpt_data = None
    if params.restore:
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found for --restore: {ckpt_path}")
        ckpt_data = torch.load(ckpt_path, map_location=device, weights_only=False)
        for key in arch_keys:
            if key in ckpt_data.get("args", {}) and hasattr(params, key):
                setattr(params, key, ckpt_data["args"][key])

    bundle = load_kg_data(params, device, logger)
    model = CompGCNComplEx(
        bundle.edge_index,
        bundle.edge_type,
        params.num_rel,
        params,
        sem_emb=bundle.sem_emb,
        num_gt_edges=bundle.num_gt_edges,
        edge_conf=bundle.edge_conf,
    ).to(device)

    if ckpt_data is not None:
        incomp = model.load_state_dict(ckpt_data["state_dict"], strict=False)
        if incomp.missing_keys or incomp.unexpected_keys:
            logger.warning(f"Checkpoint key mismatch: missing={incomp.missing_keys}, unexpected={incomp.unexpected_keys}")
        logger.info(f"Loaded checkpoint weights from {ckpt_path}")

    evaluator = Evaluator(model, bundle, params, device, logger)
    dispatch = {
        "train": lambda: Trainer(model, bundle, evaluator, params, device, logger, initial_ckpt=ckpt_data).fit(),
        "test": lambda: evaluator.log_results("Test", evaluator.evaluate("test")),
        "test_relation_type": evaluator.test_relation_type,
        "test_relation_pattern": evaluator.test_relation_pattern,
        "test_entity_degree": evaluator.test_entity_degree,
        "test_inference_time": evaluator.test_inference_time,
        "case_study": lambda: evaluator.case_study(params.case_queries),
    }
    dispatch[params.mode]()


if __name__ == "__main__":
    main()
