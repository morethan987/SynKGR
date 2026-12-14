"""Sync-free Stage-3 training loop with AMP bf16, early stopping, and optional epoch dynamics."""

import json
import os
import time

import numpy as np
import torch

from dataset import KGDataBundle, TrainDataset, make_loader, train_collate
from losses import DecoupledCELoss
from model import CompGCNComplEx


def save_checkpoint(
    model: CompGCNComplEx, optimizer, scheduler, best_val: dict, best_epoch: int, epoch: int, params, path: str
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "best_val": best_val,
            "best_epoch": best_epoch,
            "epoch": epoch,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "args": vars(params),
        },
        path,
    )


def load_checkpoint(path: str, model: CompGCNComplEx, device: torch.device, optimizer=None, scheduler=None) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model._active_cache = None
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt


class Trainer:
    def __init__(
        self,
        model: CompGCNComplEx,
        bundle: KGDataBundle,
        evaluator,
        params,
        device: torch.device,
        logger,
        initial_ckpt: dict | None = None,
    ):
        self.model = model
        self.bundle = bundle
        self.evaluator = evaluator
        self.p = params
        self.device = device
        self.logger = logger
        self.initial_ckpt = initial_ckpt

        use_aux = bool(params.aux_triples and params.aux_mode == "both")
        train_ds = TrainDataset(bundle.triples["train"], use_aux=use_aux)
        self.train_loader = make_loader(
            train_ds,
            params.batch_size,
            shuffle=True,
            num_workers=params.num_workers,
            cuda=(device.type == "cuda"),
            collate_fn=train_collate,
            drop_last=False,
        )
        self.criterion = DecoupledCELoss(params)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=params.lr, weight_decay=params.l2)
        self.scheduler = self._build_scheduler()
        self.dynamics_log: list[dict] = []
        self._gt_unseen_set = set(bundle.data.get("valid", [])) | set(bundle.data.get("test", []))

    def _build_scheduler(self):
        if self.p.lr_scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=max(1, self.p.max_epochs), eta_min=self.p.lr * 0.01
            )
        if self.p.lr_scheduler == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max", factor=0.5, patience=10, min_lr=1e-5
            )
        return None

    def _run_epoch(self, epoch: int) -> float:
        self.model.train()
        use_amp = bool(self.p.amp and self.device.type == "cuda")
        nb = self.device.type == "cuda"
        loss_sum = torch.zeros((), device=self.device, dtype=torch.float32)
        n_steps = 0

        for sub, rel, obs_row, obs_col, row_obs_cnt, aux_row, aux_col, aux_conf in self.train_loader:
            self.optimizer.zero_grad(set_to_none=True)
            sub = sub.to(self.device, non_blocking=nb)
            rel = rel.to(self.device, non_blocking=nb)
            obs_row = obs_row.to(self.device, non_blocking=nb)
            obs_col = obs_col.to(self.device, non_blocking=nb)
            row_obs_cnt = row_obs_cnt.to(self.device, non_blocking=nb)
            aux_row = aux_row.to(self.device, non_blocking=nb)
            aux_col = aux_col.to(self.device, non_blocking=nb)
            aux_conf = aux_conf.to(self.device, non_blocking=nb)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, sub_emb, rel_emb, all_ent = self.model.score_logits(sub, rel)
                loss = self.criterion(
                    logits, obs_row, obs_col, row_obs_cnt, aux_row, aux_col, aux_conf, sub_emb, rel_emb, all_ent, epoch=epoch, rel=rel
                )

            loss.backward()
            if self.p.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.p.grad_clip)
            self.optimizer.step()
            loss_sum += loss.detach()
            n_steps += 1

        return float((loss_sum / max(1, n_steps)).item())

    def fit(self) -> dict[str, float]:
        save_path = os.path.join(self.p.save_dir, f"{self.p.name}.pth")
        best_val_mrr, best_val, best_epoch, start_epoch = 0.0, {}, 0, 0
        kill_cnt = 0

        if self.p.restore:
            ckpt = self.initial_ckpt if self.initial_ckpt is not None else load_checkpoint(
                save_path, self.model, self.device, self.optimizer, self.scheduler
            )
            if self.initial_ckpt is not None:
                if "optimizer" in ckpt:
                    self.optimizer.load_state_dict(ckpt["optimizer"])
                if self.scheduler is not None and ckpt.get("scheduler") is not None:
                    self.scheduler.load_state_dict(ckpt["scheduler"])
            best_val = ckpt.get("best_val", {})
            best_val_mrr = float(best_val.get("mrr", 0.0))
            best_epoch = int(ckpt.get("best_epoch", 0))
            start_epoch = int(ckpt.get("epoch", best_epoch)) + 1

        eval_every = max(1, int(self.p.eval_every))
        patience = int(self.p.patience)

        for epoch in range(start_epoch, self.p.max_epochs):
            if self.model.dual_truncation and self.model.num_aux_edges > 0:
                if epoch == self.p.adaptive_warmup_epochs or (
                    epoch > self.p.adaptive_warmup_epochs and epoch % eval_every == 0
                ):
                    self._refresh_aux_edge_mask(epoch)
            t0 = time.perf_counter()
            train_loss = self._run_epoch(epoch)
            dt = time.perf_counter() - t0

            if self.scheduler is not None and self.p.lr_scheduler == "cosine":
                self.scheduler.step()

            if self.p.log_dynamics_path and (epoch % eval_every == 0 or epoch < 10):
                self._record_epoch_dynamics(epoch)

            if (epoch % eval_every == 0) or (epoch == self.p.max_epochs - 1):
                val_res = self.evaluator.evaluate("valid")
                if self.scheduler is not None and self.p.lr_scheduler == "plateau":
                    self.scheduler.step(val_res["mrr"])
                if val_res["mrr"] > best_val_mrr:
                    best_val_mrr, best_val, best_epoch = val_res["mrr"], val_res, epoch
                    save_checkpoint(self.model, self.optimizer, self.scheduler, best_val, best_epoch, epoch, self.p, save_path)
                    kill_cnt = 0
                else:
                    kill_cnt += eval_every
                    if kill_cnt > patience:
                        self.logger.info(f"Early stopping at epoch {epoch} (best_epoch={best_epoch})")
                        break
                self.logger.info(
                    f"[Epoch {epoch:3d}] Loss={train_loss:.5f} ({dt:.2f}s) | "
                    f"Valid MRR={val_res['mrr']:.5f} (Best={best_val_mrr:.5f})"
                )

        if self.p.log_dynamics_path and self.dynamics_log:
            os.makedirs(os.path.dirname(self.p.log_dynamics_path) or ".", exist_ok=True)
            with open(self.p.log_dynamics_path, "w", encoding="utf-8") as f:
                json.dump(self.dynamics_log, f, indent=2)
            self.logger.info(f"Saved epoch dynamics to {self.p.log_dynamics_path}")

        self.logger.info("Loading best checkpoint for final Test evaluation...")
        if os.path.isfile(save_path):
            load_checkpoint(save_path, self.model, self.device)
        test_res = self.evaluator.evaluate("test")
        self.evaluator.log_results("Final Test", test_res)
        return test_res

    @torch.no_grad()
    def _refresh_aux_edge_mask(self, epoch: int) -> None:
        """Compute clean-positive NLL threshold T_e = mu_pos + sigma * s_pos and gate auxiliary GNN edges."""
        aux_tris = self.bundle.aux_fwd_triples
        if not aux_tris:
            return
        self.model.eval()
        all_ent, all_rel = self.model.encode_graph(apply_drop=False)
        num_rel = self.p.num_rel
        n_aux = len(aux_tris)

        # 1. Direction-aware clean training positive NLL statistics (forward r < |R| vs reverse r >= |R|)
        fwd_obs_parts, rev_obs_parts = [], []
        for is_fwd, out_parts in ((True, fwd_obs_parts), (False, rev_obs_parts)):
            items = [
                it for it in self.bundle.triples["train"]
                if it["label"] and ((it["triple"][1] < num_rel) == is_fwd)
            ]
            for start in range(0, len(items), 512):
                chunk = items[start : start + 512]
                subs = torch.tensor([it["triple"][0] for it in chunk], device=self.device)
                rels = torch.tensor([it["triple"][1] for it in chunk], device=self.device)
                nll_mat = -torch.log_softmax(self.model.decode(subs, rels, all_ent, all_rel).float(), dim=1)
                obs_r, obs_c = [], []
                for row_i, it in enumerate(chunk):
                    for o in it["label"]:
                        obs_r.append(row_i)
                        obs_c.append(o)
                if obs_r:
                    out_parts.append(nll_mat[torch.tensor(obs_r, device=self.device), torch.tensor(obs_c, device=self.device)])
        fwd_obs = torch.cat(fwd_obs_parts)
        rev_obs = torch.cat(rev_obs_parts)
        sig = float(self.p.adaptive_sigma)
        t_fwd = float(fwd_obs.mean().item()) + sig * float(fwd_obs.std().item())
        t_rev = float(rev_obs.mean().item()) + sig * float(rev_obs.std().item())

        # 2. Score each auxiliary triple in forward (h, r) -> t and reverse (t, r_inv) -> h
        fwd_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
        rev_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for idx, (h, r, t) in enumerate(aux_tris):
            fwd_map.setdefault((h, r), []).append((idx, t))
            rev_map.setdefault((t, r + num_rel), []).append((idx, h))

        fwd_nll = torch.full((n_aux,), float("inf"), device=self.device)
        rev_nll = torch.full((n_aux,), float("inf"), device=self.device)
        for qmap, out_buf in ((fwd_map, fwd_nll), (rev_map, rev_nll)):
            qkeys = list(qmap.keys())
            for start in range(0, len(qkeys), 512):
                ckeys = qkeys[start : start + 512]
                subs = torch.tensor([k[0] for k in ckeys], device=self.device)
                rels = torch.tensor([k[1] for k in ckeys], device=self.device)
                nll_mat = -torch.log_softmax(self.model.decode(subs, rels, all_ent, all_rel).float(), dim=1)
                rows, cols, idxs = [], [], []
                for row_i, k in enumerate(ckeys):
                    for idx, tgt in qmap[k]:
                        rows.append(row_i)
                        cols.append(tgt)
                        idxs.append(idx)
                out_buf[torch.tensor(idxs, device=self.device)] = nll_mat[
                    torch.tensor(rows, device=self.device), torch.tensor(cols, device=self.device)
                ]

        mode = getattr(self.p, "graph_gate_mode", "directed")
        if mode == "both":
            m = (fwd_nll <= t_fwd) & (rev_nll <= t_rev)
            fwd_mask = rev_mask = m
        elif mode == "mean":
            m = (fwd_nll + rev_nll) <= (t_fwd + t_rev)
            fwd_mask = rev_mask = m
        else:
            fwd_mask = fwd_nll <= t_fwd
            rev_mask = rev_nll <= t_rev

        self.model.set_aux_edge_mask(fwd_mask, rev_mask)
        if epoch == self.p.adaptive_warmup_epochs or epoch % (self.p.eval_every * 10) == 0:
            self.logger.info(
                f"[DualTrunc Ep {epoch:3d}] T_fwd={t_fwd:.2f}, T_rev={t_rev:.2f} | "
                f"Active aux fwd={int(fwd_mask.sum())}/{n_aux} ({100.0*float(fwd_mask.float().mean()):.1f}%), "
                f"rev={int(rev_mask.sum())}/{n_aux} ({100.0*float(rev_mask.float().mean()):.1f}%)"
            )

    @torch.no_grad()
    def _record_epoch_dynamics(self, epoch: int) -> None:
        self.model.eval()
        all_ent, all_rel = self.model.encode_graph(apply_drop=False)
        fwd_items = [it for it in self.bundle.triples["train"] if it["triple"][1] < self.p.num_rel]
        confs = [self.bundle.aux_conf_map.get(t, 1.0) for t in self.bundle.aux_triple_set if t[1] < self.p.num_rel]
        if not fwd_items or not confs:
            return
        q33, q67 = float(np.percentile(confs, 33.3)), float(np.percentile(confs, 66.7))
        train_nlls, hit_nlls, unconf_nlls, lo_nlls, hi_nlls = [], [], [], [], []
        for start in range(0, len(fwd_items), 512):
            chunk = fwd_items[start : start + 512]
            subs = torch.tensor([it["triple"][0] for it in chunk], device=self.device)
            rels = torch.tensor([it["triple"][1] for it in chunk], device=self.device)
            nll_mat = -torch.log_softmax(self.model.decode(subs, rels, all_ent, all_rel).float(), dim=1)
            obs_r, obs_c, aux_r, aux_c, aux_meta = [], [], [], [], []
            for row_i, it in enumerate(chunk):
                sub, rel, _ = it["triple"]
                lbl = it["label"]
                if lbl:
                    obs_r.extend([row_i] * len(lbl))
                    obs_c.extend(lbl)
                aux = it.get("aux_label", ())
                if aux:
                    aux_r.extend([row_i] * len(aux))
                    aux_c.extend(aux)
                    for a, c in zip(aux, it.get("aux_conf", ())):
                        aux_meta.append(((sub, rel, a) in self._gt_unseen_set, c))
            if obs_r:
                r_t = torch.tensor(obs_r, device=self.device, dtype=torch.long)
                c_t = torch.tensor(obs_c, device=self.device, dtype=torch.long)
                train_nlls.extend(nll_mat[r_t, c_t].cpu().tolist())
            if aux_r:
                r_t = torch.tensor(aux_r, device=self.device, dtype=torch.long)
                c_t = torch.tensor(aux_c, device=self.device, dtype=torch.long)
                for (is_hit, c), v in zip(aux_meta, nll_mat[r_t, c_t].cpu().tolist()):
                    (hit_nlls if is_hit else unconf_nlls).append(v)
                    if c <= q33:
                        lo_nlls.append(v)
                    elif c > q67:
                        hi_nlls.append(v)
        if not train_nlls or not hit_nlls or not unconf_nlls:
            return
        tr_a, hi_a, un_a = np.asarray(train_nlls), np.asarray(hit_nlls), np.asarray(unconf_nlls)
        mu, sd = float(tr_a.mean()), float(tr_a.std())
        thresh = mu + self.p.adaptive_sigma * sd
        keep_gt, keep_un = float((hi_a <= thresh).mean()), float((un_a <= thresh).mean())
        raw_p = len(hi_a) / (len(hi_a) + len(un_a))
        kept_gt = int((hi_a <= thresh).sum())
        kept_p = kept_gt / max(1, kept_gt + int((un_a <= thresh).sum()))
        self.dynamics_log.append({
            "epoch": epoch,
            "mu_pos": round(mu, 4),
            "std_pos": round(sd, 4),
            "thresh": round(thresh, 4),
            "nll_gt_hit": round(float(hi_a.mean()), 4),
            "nll_unconf": round(float(un_a.mean()), 4),
            "nll_lo_conf": round(float(np.mean(lo_nlls)), 4) if lo_nlls else 0.0,
            "nll_hi_conf": round(float(np.mean(hi_nlls)), 4) if hi_nlls else 0.0,
            "keep_gt_hit": round(keep_gt, 4),
            "keep_unconf": round(keep_un, 4),
            "purity_lift": round(kept_p / max(raw_p, 1e-9), 4),
        })
