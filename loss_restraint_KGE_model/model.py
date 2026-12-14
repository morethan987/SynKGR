"""Single-file Residual CompGCN-ComplEx model with single-end offline semantic fusion."""

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import Parameter

from compgcn_conv import CompGCNConv
from helper import get_param


def _resolve_activation(name: str):
    return {"gelu": F.gelu, "relu": F.relu, "none": lambda x: x}.get(name, torch.tanh)


class CompGCNComplEx(nn.Module):
    """Residual CompGCN encoder + single-end offline semantic input fusion + ComplEx scorer."""

    def __init__(
        self,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        num_rel: int,
        params,
        sem_emb: torch.Tensor | None = None,
        num_gt_edges: int = -1,
        edge_conf: torch.Tensor | None = None,
    ):
        super().__init__()
        self.p = params
        dim = int(params.embed_dim)
        if dim <= 0 or dim % 2 != 0:
            raise ValueError(f"embed_dim must be a positive even integer for ComplEx, got {dim}")
        self.act = _resolve_activation(params.gcn_act)
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("edge_type", edge_type)

        total_half = edge_index.size(1) // 2
        self.num_gt_edges = total_half if num_gt_edges < 0 else int(num_gt_edges)
        self.num_aux_edges = max(0, total_half - self.num_gt_edges)
        self.dual_truncation = bool(getattr(params, "dual_truncation", False)) and getattr(params, "loss_restraint_mode", "adaptive") == "adaptive"
        if edge_conf is None:
            edge_conf = torch.ones(edge_index.size(1), dtype=torch.float32, device=edge_index.device)
        self.register_buffer("edge_conf", edge_conf)
        # Directed active mask over all edges (clean GT always True; aux gated by adaptive truncation)
        init_mask = torch.ones(edge_index.size(1), dtype=torch.bool, device=edge_index.device)
        if self.dual_truncation and self.num_aux_edges > 0:
            init_mask[self.num_gt_edges : total_half] = False
            init_mask[total_half + self.num_gt_edges :] = False
        self.register_buffer("edge_active_mask", init_mask)
        self._active_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None

        self.init_embed = get_param((params.num_ent, dim))
        self.init_rel = get_param((num_rel * 2, dim))
        self.drop = nn.Dropout(params.hid_drop)
        self.register_parameter("bias", Parameter(torch.zeros(params.num_ent)))

        # Learnable residual gates preserving unbounded capacity alongside neighborhood aggregation
        gcn_res = float(params.gcn_residual)
        self.res_ent_gate = Parameter(torch.full((1, dim), gcn_res)) if gcn_res > 0.0 else None
        self.res_rel_gate = Parameter(torch.full((1, dim), gcn_res)) if gcn_res > 0.0 else None

        # Single-end offline textual semantic initialization (zero online LLM latency)
        if sem_emb is not None:
            self.register_buffer("sem_emb", sem_emb)
            hid_dim = max(dim, min(sem_emb.size(1), dim * 2))
            self.sem_proj = nn.Sequential(
                nn.Linear(sem_emb.size(1), hid_dim),
                nn.GELU(),
                nn.Dropout(float(params.semantic_drop)),
                nn.Linear(hid_dim, dim),
                nn.LayerNorm(dim),
            )
            self.sem_gate = Parameter(torch.full((1, dim), float(params.semantic_gate_init)))

        else:
            self.sem_emb = None
            self.sem_proj = None
            self.sem_gate = None

        adaptive = params.adapt_aggr > 0
        self.convs = nn.ModuleList(
            [
                CompGCNConv(
                    dim,
                    dim,
                    opn=params.opn,
                    dropout=params.dropout,
                    bias=params.bias,
                    act=self.act,
                    adaptive=adaptive,
                )
                for _ in range(int(params.gcn_layer))
            ]
        )

    def set_aux_edge_mask(self, fwd_mask: torch.Tensor, rev_mask: torch.Tensor) -> None:
        """Update active auxiliary edges in both forward and reverse directions and invalidate cache."""
        total_half = self.edge_index.size(1) // 2
        self.edge_active_mask.fill_(True)
        if self.num_aux_edges > 0:
            self.edge_active_mask[self.num_gt_edges : total_half] = fwd_mask.to(self.edge_active_mask.device, dtype=torch.bool)
            self.edge_active_mask[total_half + self.num_gt_edges :] = rev_mask.to(self.edge_active_mask.device, dtype=torch.bool)
        self._active_cache = None

    def _get_active_graph(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int | None]:
        if not self.dual_truncation or self.num_aux_edges == 0:
            return self.edge_index, self.edge_type, None, None
        if self._active_cache is None:
            total_half = self.edge_index.size(1) // 2
            mask = self.edge_active_mask
            num_fwd = int(mask[:total_half].sum().item())
            self._active_cache = (
                self.edge_index[:, mask],
                self.edge_type[mask],
                self.edge_conf[mask],
                num_fwd,
            )
        return self._active_cache

    def encode_graph(self, apply_drop: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        x_in = self.init_embed
        r_in = self.init_rel
        if self.sem_emb is not None and self.sem_proj is not None:
            x_in = x_in + self.sem_gate * self.sem_proj(self.sem_emb)

        if not self.convs:
            return x_in, r_in

        ei, et, ec, num_fwd = self._get_active_graph()
        x_conv, r_conv = x_in, r_in
        for conv in self.convs:
            x_conv, r_conv = conv(x_conv, ei, et, r_conv, edge_conf=ec, num_fwd=num_fwd)
            if apply_drop:
                x_conv = self.drop(x_conv)

        if self.res_ent_gate is not None:
            return x_in + self.res_ent_gate * x_conv, r_in + self.res_rel_gate * r_conv
        return x_conv, r_conv

    def decode_from_emb(
        self, sub_emb: torch.Tensor, rel_emb: torch.Tensor, all_ent: torch.Tensor
    ) -> torch.Tensor:
        half = all_ent.size(-1) // 2
        hr, hi = sub_emb[:, :half], sub_emb[:, half:]
        rr, ri = rel_emb[:, :half], rel_emb[:, half:]
        tr, ti = all_ent[:, :half], all_ent[:, half:]
        logits = torch.mm(hr * rr - hi * ri, tr.transpose(1, 0)) + torch.mm(hr * ri + hi * rr, ti.transpose(1, 0))
        return logits + self.bias.unsqueeze(0)

    def decode(
        self,
        sub: torch.Tensor,
        rel: torch.Tensor,
        all_ent: torch.Tensor,
        all_rel: torch.Tensor,
    ) -> torch.Tensor:
        return self.decode_from_emb(torch.index_select(all_ent, 0, sub), torch.index_select(all_rel, 0, rel), all_ent)

    def score_logits(
        self, sub: torch.Tensor, rel: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        all_ent, all_rel = self.encode_graph(apply_drop=True)
        sub_emb = torch.index_select(all_ent, 0, sub)
        rel_emb = torch.index_select(all_rel, 0, rel)
        logits = self.decode_from_emb(sub_emb, rel_emb, all_ent)
        return logits, sub_emb, rel_emb, all_ent
