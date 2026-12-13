"""Minimal logging helpers for MCTS workers."""

import logging
import sys


def setup_logger(name: str = "MCTS", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        logger.addHandler(handler)
    return logger


def rank_logger(logger: logging.Logger, rank: int):
    def _log(msg: str) -> None:
        if rank == 0:
            logger.info(msg)

    return _log
