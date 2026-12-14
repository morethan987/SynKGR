"""Shared numerical, logging, and metric helpers for Stage-3 KGE."""

import logging
import os
import sys
from typing import Dict

import torch
from torch.nn import Parameter
from torch.nn.init import xavier_normal_


def get_param(shape) -> Parameter:
    param = Parameter(torch.Tensor(*shape))
    xavier_normal_(param.data)
    return param



def get_logger(name: str, log_dir: str) -> logging.Logger:
    """Create a file + stdout logger without duplicate handlers."""
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s - [%(levelname)s] - %(message)s")
    fh = logging.FileHandler(os.path.join(log_dir, f"{name}.log"), mode="a")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def get_combined_results(left: Dict[str, float], right: Dict[str, float]) -> Dict[str, float]:
    """Combine tail (left) and head (right) evaluation dictionaries."""
    lc, rc = float(left["count"]), float(right["count"])
    results: Dict[str, float] = {
        "left_mr": round(left["mr"] / lc, 5),
        "left_mrr": round(left["mrr"] / lc, 5),
        "right_mr": round(right["mr"] / rc, 5),
        "right_mrr": round(right["mrr"] / rc, 5),
    }
    results["mr"] = round((results["left_mr"] + results["right_mr"]) / 2.0, 5)
    results["mrr"] = round((results["left_mrr"] + results["right_mrr"]) / 2.0, 5)

    for k in (1, 3, 5, 10):
        lk = round(left[f"hits@{k}"] / lc, 5)
        rk = round(right[f"hits@{k}"] / rc, 5)
        results[f"left_hits@{k}"] = lk
        results[f"right_hits@{k}"] = rk
        results[f"hits@{k}"] = round((lk + rk) / 2.0, 5)
    return results
