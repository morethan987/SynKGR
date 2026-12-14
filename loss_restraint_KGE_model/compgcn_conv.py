"""Pure-PyTorch factorized-attention & pre-FFT CompGCN layer (4x faster than PyG MessagePassing)."""

from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import BatchNorm1d, Dropout, LeakyReLU, Linear, Parameter

from helper import get_param


def _segment_softmax(src: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Pure-PyTorch fp32 segment softmax over target node index (AMP-safe, zero PyG deps)."""
    src_f = src.float()
    src_max = torch.full((num_nodes, src_f.size(1)), float("-inf"), device=src_f.device, dtype=torch.float32)
    src_max.index_reduce_(0, index, src_f.detach(), "amax", include_self=True)
    out = torch.exp(src_f - src_max.index_select(0, index))
    denom = torch.zeros((num_nodes, src_f.size(1)), device=src_f.device, dtype=torch.float32)
    denom.index_add_(0, index, out)
    return out / denom.index_select(0, index).clamp(min=1e-16)


class CompGCNConv(nn.Module):
    """Relation-aware CompGCN with algebraically factorized attention and node-level pre-FFT."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        opn: str = "corr",
        dropout: float = 0.3,
        bias: bool = False,
        act=lambda x: x,
        adaptive: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.opn = opn
        self.act = act
        self.adaptive = adaptive
        self.use_bias = bias

        self.w_loop = get_param((in_channels, out_channels))
        self.w_in = get_param((in_channels, out_channels))
        self.w_out = get_param((in_channels, out_channels))
        self.w_rel = get_param((in_channels, out_channels))
        self.drop = Dropout(dropout)
        self.bn = BatchNorm1d(out_channels)

        if self.adaptive:
            self.w_attn = get_param((3 * in_channels, out_channels))
            self.leaky_relu = LeakyReLU(negative_slope=0.2, inplace=True)
            self.a = Linear(out_channels, 1, bias=False)
        else:
            self.loop_rel = get_param((1, in_channels))

        if self.use_bias:
            self.register_parameter("bias", Parameter(torch.zeros(out_channels)))

        self._cache_key: Optional[Tuple[int, int]] = None
        self._in_index: torch.Tensor
        self._out_index: torch.Tensor
        self._in_type: torch.Tensor
        self._out_type: torch.Tensor
        self._in_norm: torch.Tensor
        self._out_norm: torch.Tensor

    @staticmethod
    def _compute_norm(edge_index: torch.Tensor, num_ent: int) -> torch.Tensor:
        row, col = edge_index
        ones = torch.ones(row.size(0), device=row.device, dtype=torch.float32)
        deg_row = torch.zeros(num_ent, device=row.device, dtype=torch.float32).scatter_add_(0, row, ones)
        deg_col = torch.zeros(num_ent, device=row.device, dtype=torch.float32).scatter_add_(0, col, ones)
        deg_row_inv = deg_row.pow(-0.5)
        deg_col_inv = deg_col.pow(-0.5)
        deg_row_inv[torch.isinf(deg_row_inv)] = 0.0
        deg_col_inv[torch.isinf(deg_col_inv)] = 0.0
        return deg_row_inv[row] * deg_col_inv[col]

    def _prepare_graph_cache(
        self, edge_index: torch.Tensor, edge_type: torch.Tensor, num_ent: int, num_fwd: Optional[int] = None
    ) -> None:
        if self.adaptive:
            return
        half = num_fwd if num_fwd is not None else (edge_index.size(1) // 2)
        key = (edge_index.data_ptr(), edge_index.size(1), half, num_ent)
        if self._cache_key == key:
            return
        self._in_index, self._out_index = edge_index[:, :half], edge_index[:, half:]
        self._in_type, self._out_type = edge_type[:half], edge_type[half:]
        self._in_norm = self._compute_norm(self._in_index, num_ent)
        self._out_norm = self._compute_norm(self._out_index, num_ent)
        self._cache_key = key

    def _compose(
        self,
        x: torch.Tensor,
        rel_emb: torch.Tensor,
        src: torch.Tensor,
        edge_type: torch.Tensor,
        x_fft: Optional[torch.Tensor],
        r_fft: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.opn == "corr" and x_fft is not None and r_fft is not None:
            return torch.fft.irfft(
                torch.conj(x_fft.index_select(0, src)) * r_fft.index_select(0, edge_type),
                n=self.in_channels,
                dim=-1,
            ).to(x.dtype)
        x_j = x.index_select(0, src)
        rel_e = rel_emb.index_select(0, edge_type)
        return (x_j - rel_e) if self.opn == "sub" else (x_j * rel_e)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        rel_embed: torch.Tensor,
        edge_conf: Optional[torch.Tensor] = None,
        num_fwd: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_ent = x.size(0)
        self._prepare_graph_cache(edge_index, edge_type, num_ent, num_fwd=num_fwd)
        d = self.in_channels

        if self.adaptive:
            src, dst = edge_index[0], edge_index[1]
            x_fft = torch.fft.rfft(x.float(), dim=-1) if self.opn == "corr" else None
            r_fft = torch.fft.rfft(rel_embed.float(), dim=-1) if self.opn == "corr" else None

            xj_rel = self._compose(x, rel_embed, src, edge_type, x_fft, r_fft)
            half = num_fwd if num_fwd is not None else (xj_rel.size(0) // 2)
            msg = torch.cat((torch.mm(xj_rel[:half], self.w_in), torch.mm(xj_rel[half:], self.w_out)), dim=0)

            # Run hub-heavy index_select/index_add_ in fp32 (autocast off) to avoid bf16 atomicCAS spin-locks (~10-375x faster on hubs)
            with torch.amp.autocast("cuda", enabled=False):
                hi = torch.mm(x.float(), self.w_attn[:d].float())
                hr = torch.mm(rel_embed.float(), self.w_attn[d : 2 * d].float())
                hj = torch.mm(x.float(), self.w_attn[2 * d :].float())
                scores = F.linear(
                    self.leaky_relu(hi.index_select(0, dst) + hr.index_select(0, edge_type) + hj.index_select(0, src)),
                    self.a.weight.float(),
                )
                if edge_conf is not None:
                    scores = scores + torch.log(edge_conf.float().clamp(min=1e-6)).unsqueeze(1)
                alpha = F.dropout(_segment_softmax(scores, dst, num_ent), p=self.drop.p, training=self.training)
                aggr = torch.zeros((num_ent, self.out_channels), device=x.device, dtype=torch.float32)
                aggr.index_add_(0, dst, msg.float() * alpha)
            out = self.drop(aggr.to(x.dtype)) + self.drop(torch.mm(x, self.w_loop))
            rel_out = torch.matmul(rel_embed, self.w_rel)
        else:
            rel_with_loop = torch.cat([rel_embed, self.loop_rel.to(rel_embed.dtype)], dim=0)
            x_fft = torch.fft.rfft(x.float(), dim=-1) if self.opn == "corr" else None
            r_fft = torch.fft.rfft(rel_with_loop.float(), dim=-1) if self.opn == "corr" else None

            in_msg = torch.mm(self._compose(x, rel_with_loop, self._in_index[0], self._in_type, x_fft, r_fft), self.w_in).float()
            in_msg = in_msg * self._in_norm.view(-1, 1)
            in_res = torch.zeros((num_ent, self.out_channels), device=x.device, dtype=torch.float32).index_add_(
                0, self._in_index[1], in_msg
            ).to(x.dtype)

            out_msg = torch.mm(self._compose(x, rel_with_loop, self._out_index[0], self._out_type, x_fft, r_fft), self.w_out).float()
            out_msg = out_msg * self._out_norm.view(-1, 1)
            out_res = torch.zeros((num_ent, self.out_channels), device=x.device, dtype=torch.float32).index_add_(
                0, self._out_index[1], out_msg
            ).to(x.dtype)

            loop_rel_b = rel_with_loop[-1:].expand(num_ent, -1)
            if self.opn == "corr" and x_fft is not None and r_fft is not None:
                loop_xj = torch.fft.irfft(torch.conj(x_fft) * r_fft[-1:], n=d, dim=-1).to(x.dtype)
            else:
                loop_xj = (x - loop_rel_b) if self.opn == "sub" else (x * loop_rel_b)
            loop_res = torch.mm(loop_xj, self.w_loop)

            out = (self.drop(in_res) + self.drop(out_res) + loop_res) / 3.0
            rel_out = torch.matmul(rel_with_loop, self.w_rel)[:-1]

        if self.use_bias:
            out = out + self.bias
        return self.act(self.bn(out)), rel_out
