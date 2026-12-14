"""Sparse-indexed decoupled 1-vs-All Softmax CE + N3 regularization + adaptive loss truncation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_complex_n3_penalty(
    sub_emb: torch.Tensor,
    rel_emb: torch.Tensor,
    all_ent: torch.Tensor,
    obs_row: torch.Tensor,
    obs_col: torch.Tensor,
    n3_reg: float,
) -> torch.Tensor:
    """Complex-modulus N3 nuclear norm directly over packed positive indices (no nonzero() scan)."""
    if n3_reg <= 0.0 or obs_row.numel() == 0:
        return sub_emb.new_zeros(())
    h = sub_emb.float()[obs_row]
    r = rel_emb.float()[obs_row]
    t = all_ent.float()[obs_col]
    half = h.size(-1) // 2
    h_mod = torch.sqrt(h[:, :half].square() + h[:, half:].square() + 1e-12)
    r_mod = torch.sqrt(r[:, :half].square() + r[:, half:].square() + 1e-12)
    t_mod = torch.sqrt(t[:, :half].square() + t[:, half:].square() + 1e-12)
    reg = (h_mod.pow(3).sum(dim=-1) + r_mod.pow(3).sum(dim=-1) + t_mod.pow(3).sum(dim=-1)).mean()
    return (n3_reg / 3.0) * reg


class DecoupledCELoss(nn.Module):
    """Sparse-indexed 1-vs-All Softmax CE decoupling clean GT and adaptively truncated auxiliary triples."""

    def __init__(self, params):
        super().__init__()
        self.lbl_smooth = float(params.lbl_smooth)
        self.n3_reg = float(params.n3_reg)
        self.restraint_mode = params.loss_restraint_mode
        self.warmup_epochs = int(params.adaptive_warmup_epochs)
        self.sigma = float(params.adaptive_sigma)
        self.aux_loss_weight = float(params.aux_loss_weight)
        self.dual_truncation = bool(getattr(params, "dual_truncation", False))
        self.num_rel = int(params.num_rel)

    def forward(
        self,
        logits: torch.Tensor,
        obs_row: torch.Tensor,
        obs_col: torch.Tensor,
        row_obs_cnt: torch.Tensor,
        aux_row: torch.Tensor,
        aux_col: torch.Tensor,
        aux_conf: torch.Tensor,
        sub_emb: torch.Tensor,
        rel_emb: torch.Tensor,
        all_ent: torch.Tensor,
        epoch: int = 0,
        rel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        nll = -F.log_softmax(logits.float(), dim=1)
        row_obs_f = row_obs_cnt.float()
        denom = row_obs_f.sum().clamp(min=1.0)

        obs_nll = nll[obs_row, obs_col] if obs_row.numel() > 0 else nll.new_zeros((0,))
        uniform_nll = nll.mean(dim=1)
        gt_ce = ((1.0 - self.lbl_smooth) * obs_nll.sum() + self.lbl_smooth * (uniform_nll * row_obs_f).sum()) / denom
        loss = gt_ce

        if self.aux_loss_weight > 0.0 and aux_row.numel() > 0:
            if not (self.dual_truncation and self.restraint_mode == "adaptive" and epoch < self.warmup_epochs):
                aux_nll = nll[aux_row, aux_col]
                weights = aux_conf.float().clamp(0.0, 1.0)
                if self.restraint_mode == "adaptive" and epoch >= self.warmup_epochs and obs_nll.numel() > 1:
                    if self.dual_truncation and rel is not None:
                        obs_fwd_m = rel[obs_row] < self.num_rel
                        aux_fwd_m = rel[aux_row] < self.num_rel
                        obs_f = obs_nll[obs_fwd_m]
                        obs_r = obs_nll[~obs_fwd_m]
                        t_all = obs_nll.mean().detach() + self.sigma * obs_nll.std().detach()
                        t_fwd = (obs_f.mean().detach() + self.sigma * obs_f.std().detach()) if obs_f.numel() > 1 else t_all
                        t_rev = (obs_r.mean().detach() + self.sigma * obs_r.std().detach()) if obs_r.numel() > 1 else t_all
                        thresh = torch.where(aux_fwd_m, t_fwd, t_rev)
                    else:
                        thresh = obs_nll.mean().detach() + self.sigma * obs_nll.std().detach()
                    weights = weights * (aux_nll <= thresh).float()
                loss = loss + self.aux_loss_weight * ((aux_nll * weights).sum() / denom)

        return loss + compute_complex_n3_penalty(sub_emb, rel_emb, all_ent, obs_row, obs_col, self.n3_reg)
