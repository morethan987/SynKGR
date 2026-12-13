"""Lean OpenKE KGE client with @torch.no_grad() and vectorized score export."""

import os

import torch

from setup_logger import rank_logger, setup_logger


class OpenKEClient:
    """Loads pretrained OpenKE models (RotatE/TransE/ComplEx) for fast candidate ranking."""

    def __init__(self, path: str, model_name: str, rank: int = 0, local_rank: int | None = None):
        self.logger = setup_logger(self.__class__.__name__)
        self.rank = rank
        self.local_rank = int(os.environ.get("LOCAL_RANK", str(rank))) if local_rank is None else int(local_rank)
        self.device = torch.device(f"cuda:{self.local_rank}") if torch.cuda.is_available() else torch.device("cpu")

        self.kge_model = self._load_openke_model(path, model_name).to(self.device)
        self.kge_model.eval()
        self.ent_count = self.kge_model.ent_tot
        self.rel_count = self.kge_model.rel_tot
        rank_logger(self.logger, self.rank)(
            f"Loaded OpenKE {model_name} from {path} on {self.device} ({self.ent_count} ents, {self.rel_count} rels)"
        )

    def _load_openke_model(self, path: str, model_name: str):
        from openke.module.model import ComplEx, RotatE, TransE

        state_dict = torch.load(path, map_location="cpu", weights_only=False)
        if "ent_re_embeddings.weight" in state_dict:
            ent_tot = state_dict["ent_re_embeddings.weight"].shape[0]
            rel_tot = state_dict["rel_re_embeddings.weight"].shape[0]
            dim = state_dict["rel_re_embeddings.weight"].shape[1]
            margin = None
        else:
            ent_tot = state_dict["ent_embeddings.weight"].shape[0]
            rel_tot = state_dict["rel_embeddings.weight"].shape[0]
            dim = state_dict["rel_embeddings.weight"].shape[1]
            raw_m = state_dict.get("margin", None)
            margin = float(raw_m.item()) if isinstance(raw_m, torch.Tensor) else raw_m

        key = model_name.lower()
        if key == "rotate":
            model = RotatE(ent_tot=ent_tot, rel_tot=rel_tot, dim=dim, margin=6.0 if margin is None else margin, epsilon=2.0)
        elif key == "transe":
            eps = 2.0 if "embedding_range" in state_dict else None
            model = TransE(ent_tot=ent_tot, rel_tot=rel_tot, dim=dim, margin=margin, epsilon=eps)
        elif key == "complex":
            model = ComplEx(ent_tot=ent_tot, rel_tot=rel_tot, dim=dim)
        else:
            raise ValueError(f"Unsupported OpenKE model: {model_name}")

        model.load_state_dict(state_dict)
        return model

    @torch.no_grad()
    def _predict(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        scores = self.kge_model.predict({"batch_h": h, "batch_r": r, "batch_t": t, "mode": "normal"})
        if not torch.is_tensor(scores):
            scores = torch.as_tensor(scores, dtype=torch.float32)
        return -scores

    @torch.no_grad()
    def get_tail2score(self, head_id: int, rel_id: int, candidate_tail_ids: list[int] | None = None) -> dict[int, float]:
        cands = list(range(self.ent_count)) if candidate_tail_ids is None else list(candidate_tail_ids)
        if not cands:
            return {}
        t = torch.tensor(cands, dtype=torch.long, device=self.device)
        h = torch.full_like(t, head_id)
        r = torch.full_like(t, rel_id)
        scores = self._predict(h, r, t).detach().float().cpu().tolist()
        return dict(zip(cands, scores))

    @torch.no_grad()
    def get_head2score(self, rel_id: int, tail_id: int, candidate_head_ids: list[int] | None = None) -> dict[int, float]:
        cands = list(range(self.ent_count)) if candidate_head_ids is None else list(candidate_head_ids)
        if not cands:
            return {}
        h = torch.tensor(cands, dtype=torch.long, device=self.device)
        r = torch.full_like(h, rel_id)
        t = torch.full_like(h, tail_id)
        scores = self._predict(h, r, t).detach().float().cpu().tolist()
        return dict(zip(cands, scores))
