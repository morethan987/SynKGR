"""Train & evaluate official HAKE (AAAI 2020) baseline and compute unified 5-bin degree MRR.

Implements Zhang et al., "Learning Hierarchy-Aware Knowledge Graph Embeddings for Link Prediction"
(AAAI 2020, MIRALab-USTC/KGE-HAKE) with exact polar-coordinate modulus/phase scoring and
self-adversarial negative sampling, evaluated under the identical tie-aware filtered ranking and
entity-degree binning protocol as `loss_restraint_KGE_model/evaluator.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
DEGREE_EDGES = (20, 50, 100, 200)
DEGREE_LABELS = ("[0, 20)", "[20, 50)", "[50, 100)", "[100, 200)", "[200, ∞)")

# Official MIRALab-USTC/KGE-HAKE hyperparameters (AAAI 2020)
DATASET_PRESETS: dict[str, dict[str, float | int]] = {
    "CoDEx-S": {
        "dim": 500,
        "gamma": 9.0,
        "modulus_weight": 3.5,
        "phase_weight": 1.0,
        "adv_temp": 1.0,
        "neg_size": 256,
        "batch_size": 512,
        "lr": 1.5e-4,
        "steps": 8000,
        "eval_every": 2000,
    },
    "FB15k-237N": {
        "dim": 500,
        "gamma": 9.0,
        "modulus_weight": 3.5,
        "phase_weight": 1.0,
        "adv_temp": 1.0,
        "neg_size": 256,
        "batch_size": 512,
        "lr": 1.5e-4,
        "steps": 16000,
        "eval_every": 4000,
    },
    "PrimeKG": {
        "dim": 500,
        "gamma": 9.0,
        "modulus_weight": 3.5,
        "phase_weight": 1.0,
        "adv_temp": 1.0,
        "neg_size": 256,
        "batch_size": 512,
        "lr": 1.5e-4,
        "steps": 16000,
        "eval_every": 4000,
    },
}


class HAKE(nn.Module):
    """Exact official HAKE model (Zhang et al., AAAI 2020)."""

    def __init__(
        self,
        num_ent: int,
        num_rel: int,
        dim: int,
        gamma: float,
        modulus_weight: float = 3.5,
        phase_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_ent = num_ent
        self.num_rel = num_rel
        self.dim = dim
        self.gamma = float(gamma)
        self.epsilon = 2.0
        self.embedding_range = (self.gamma + self.epsilon) / float(dim)

        self.ent_emb = nn.Embedding(num_ent, dim * 2)
        nn.init.uniform_(self.ent_emb.weight, -self.embedding_range, self.embedding_range)

        self.rel_emb = nn.Embedding(num_rel, dim * 3)
        nn.init.uniform_(self.rel_emb.weight, -self.embedding_range, self.embedding_range)
        with torch.no_grad():
            self.rel_emb.weight[:, dim : 2 * dim].fill_(1.0)
            self.rel_emb.weight[:, 2 * dim : 3 * dim].zero_()

        self.phase_weight = nn.Parameter(torch.tensor([phase_weight * self.embedding_range]))
        self.modulus_weight = nn.Parameter(torch.tensor([modulus_weight]))

    def score_batch(
        self,
        h_emb: torch.Tensor,
        r_emb: torch.Tensor,
        t_emb: torch.Tensor,
        mode: str,
    ) -> torch.Tensor:
        """Compute HAKE scores with shapes (B, 1/N, 2d) and (B, 1, 3d)."""
        phase_h, mod_h = torch.chunk(h_emb, 2, dim=-1)
        phase_t, mod_t = torch.chunk(t_emb, 2, dim=-1)
        phase_r, mod_r, bias_r = torch.chunk(r_emb, 3, dim=-1)

        scale = math.pi / self.embedding_range
        phase_h = phase_h * scale
        phase_t = phase_t * scale
        phase_r = phase_r * scale

        if mode == "head-batch":
            phase_diff = phase_h + (phase_r - phase_t)
        else:
            phase_diff = (phase_h + phase_r) - phase_t

        mod_r = torch.abs(mod_r)
        bias_r = torch.clamp(bias_r, max=1.0)
        bias_r = torch.where(bias_r < -mod_r, -mod_r, bias_r)

        r_score = mod_h * (mod_r + bias_r) - mod_t * (1.0 - bias_r)
        phase_score = torch.sum(torch.abs(torch.sin(phase_diff * 0.5)), dim=-1) * self.phase_weight
        mod_score = torch.norm(r_score, dim=-1) * self.modulus_weight
        return self.gamma - (phase_score + mod_score)

    def forward_train(
        self,
        pos_h: torch.Tensor,
        pos_r: torch.Tensor,
        pos_t: torch.Tensor,
        neg_ent: torch.Tensor,
        mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r_emb = self.rel_emb(pos_r).unsqueeze(1)
        h_pos = self.ent_emb(pos_h).unsqueeze(1)
        t_pos = self.ent_emb(pos_t).unsqueeze(1)
        pos_score = self.score_batch(h_pos, r_emb, t_pos, mode="single").squeeze(1)

        neg_emb = self.ent_emb(neg_ent)  # (B, K, 2d)
        if mode == "tail-batch":
            neg_score = self.score_batch(h_pos, r_emb, neg_emb, mode="tail-batch")
        else:
            neg_score = self.score_batch(neg_emb, r_emb, t_pos, mode="head-batch")
        return pos_score, neg_score


def load_dataset(data_name: str) -> dict:
    data_dir = REPO_ROOT / "data" / data_name
    ent2id: dict[str, int] = {}
    rel2id: dict[str, int] = {}

    def read_split(fname: str) -> list[tuple[int, int, int]]:
        triples: list[tuple[int, int, int]] = []
        for line in (data_dir / fname).read_text(encoding="utf-8").splitlines():
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            h_s, r_s, t_s = parts[0], parts[1], parts[2]
            if h_s not in ent2id:
                ent2id[h_s] = len(ent2id)
            if t_s not in ent2id:
                ent2id[t_s] = len(ent2id)
            if r_s not in rel2id:
                rel2id[r_s] = len(rel2id)
            triples.append((ent2id[h_s], rel2id[r_s], ent2id[t_s]))
        return triples

    train = read_split("train.txt")
    valid = read_split("valid.txt")
    test = read_split("test.txt")

    hr2t: dict[tuple[int, int], set[int]] = defaultdict(set)
    tr2h: dict[tuple[int, int], set[int]] = defaultdict(set)
    for h, r, t in train + valid + test:
        hr2t[(h, r)].add(t)
        tr2h[(t, r)].add(h)

    train_deg: dict[int, int] = defaultdict(int)
    hr_cnt: dict[tuple[int, int], int] = defaultdict(int)
    tr_cnt: dict[tuple[int, int], int] = defaultdict(int)
    for h, r, t in train:
        train_deg[h] += 1
        train_deg[t] += 1
        hr_cnt[(h, r)] += 1
        tr_cnt[(t, r)] += 1

    sub_weights = np.array(
        [1.0 / math.sqrt(hr_cnt[(h, r)] + tr_cnt[(t, r)] + 4.0) for h, r, t in train],
        dtype=np.float32,
    )

    return {
        "train": np.array(train, dtype=np.int64),
        "valid": valid,
        "test": test,
        "num_ent": len(ent2id),
        "num_rel": len(rel2id),
        "hr2t": hr2t,
        "tr2h": tr2h,
        "train_deg": train_deg,
        "sub_weights": sub_weights,
    }


@torch.no_grad()
def evaluate_hake(
    model: HAKE,
    triples: list[tuple[int, int, int]],
    hr2t: dict[tuple[int, int], set[int]],
    tr2h: dict[tuple[int, int], set[int]],
    train_deg: dict[int, int],
    device: torch.device,
    chunk_size: int = 128,
) -> dict:
    """Exact tie-aware filtered evaluation matching loss_restraint_KGE_model/evaluator.py."""
    model.eval()
    all_ent = model.ent_emb.weight  # (E, 2d)
    scale = math.pi / model.embedding_range
    all_phase, all_mod = torch.chunk(all_ent, 2, dim=-1)
    all_phase_s = all_phase * scale  # (E, d)
    pw = model.phase_weight
    mw = model.modulus_weight
    num_ent = model.num_ent

    ent_rr: dict[int, float] = defaultdict(float)
    ent_cnt: dict[int, int] = defaultdict(int)
    all_ranks: list[float] = []

    def score_against_all(
        fixed_idx: torch.Tensor,
        rel_idx: torch.Tensor,
        is_tail: bool,
    ) -> torch.Tensor:
        # Compute scores of (B, E) in memory-safe entity blocks
        b = fixed_idx.size(0)
        fixed_emb = all_ent[fixed_idx]
        r_emb = model.rel_emb(rel_idx)
        ph_f, mod_f = torch.chunk(fixed_emb, 2, dim=-1)
        ph_r, mod_r, bias_r = torch.chunk(r_emb, 3, dim=-1)
        ph_f_s = ph_f * scale
        ph_r_s = ph_r * scale

        mod_r = torch.abs(mod_r)
        bias_r = torch.clamp(bias_r, max=1.0)
        bias_r = torch.where(bias_r < -mod_r, -mod_r, bias_r)

        out = torch.empty((b, num_ent), device=device, dtype=torch.float32)
        ent_blk = 2048
        if is_tail:
            # Query: (h, r, ?) -> phase_diff = (ph_h + ph_r) - ph_t
            ph_hr = (ph_f_s + ph_r_s).unsqueeze(1)  # (B, 1, d)
            mod_hr = (mod_f * (mod_r + bias_r)).unsqueeze(1)  # (B, 1, d)
            w_t = (1.0 - bias_r).unsqueeze(1)  # (B, 1, d)
            for s0 in range(0, num_ent, ent_blk):
                s1 = min(s0 + ent_blk, num_ent)
                p_sc = torch.sum(torch.abs(torch.sin((ph_hr - all_phase_s[s0:s1].unsqueeze(0)) * 0.5)), dim=-1) * pw
                m_sc = torch.norm(mod_hr - all_mod[s0:s1].unsqueeze(0) * w_t, dim=-1) * mw
                out[:, s0:s1] = model.gamma - (p_sc + m_sc)
        else:
            # Query: (?, r, t) -> phase_diff = ph_h + (ph_r - ph_t)
            ph_rt = (ph_r_s - ph_f_s).unsqueeze(1)  # (B, 1, d)
            mod_rt = (mod_f * (1.0 - bias_r)).unsqueeze(1)  # (B, 1, d)
            w_h = (mod_r + bias_r).unsqueeze(1)  # (B, 1, d)
            for s0 in range(0, num_ent, ent_blk):
                s1 = min(s0 + ent_blk, num_ent)
                p_sc = torch.sum(torch.abs(torch.sin((all_phase_s[s0:s1].unsqueeze(0) + ph_rt) * 0.5)), dim=-1) * pw
                m_sc = torch.norm(all_mod[s0:s1].unsqueeze(0) * w_h - mod_rt, dim=-1) * mw
                out[:, s0:s1] = model.gamma - (p_sc + m_sc)
        return out

    for i in range(0, len(triples), chunk_size):
        batch = triples[i : i + chunk_size]
        h_t = torch.tensor([x[0] for x in batch], device=device, dtype=torch.long)
        r_t = torch.tensor([x[1] for x in batch], device=device, dtype=torch.long)
        t_t = torch.tensor([x[2] for x in batch], device=device, dtype=torch.long)

        # Tail prediction: (h, r, ?) -> attributed to predicted target entity t (matching evaluator.py obj)
        tail_scores = score_against_all(h_t, r_t, is_tail=True)
        for j, (hi, ri, ti) in enumerate(batch):
            target = float(tail_scores[j, ti].item())
            filt = hr2t.get((hi, ri))
            if filt:
                tail_scores[j, list(filt)] = -1e9
            tail_scores[j, ti] = target
            gt = int((tail_scores[j] > target).sum().item())
            eq = int((tail_scores[j] == target).sum().item())
            rank = gt + 1.0 + (eq - 1.0) * 0.5
            all_ranks.append(rank)
            ent_rr[ti] += 1.0 / rank
            ent_cnt[ti] += 1

        # Head prediction: (?, r, t) -> attributed to predicted target entity h (matching evaluator.py rev obj)
        head_scores = score_against_all(t_t, r_t, is_tail=False)
        for j, (hi, ri, ti) in enumerate(batch):
            target = float(head_scores[j, hi].item())
            filt = tr2h.get((ti, ri))
            if filt:
                head_scores[j, list(filt)] = -1e9
            head_scores[j, hi] = target
            gt = int((head_scores[j] > target).sum().item())
            eq = int((head_scores[j] == target).sum().item())
            rank = gt + 1.0 + (eq - 1.0) * 0.5
            all_ranks.append(rank)
            ent_rr[hi] += 1.0 / rank
            ent_cnt[hi] += 1

    ranks_arr = np.asarray(all_ranks, dtype=np.float64)
    rr_sum = [0.0] * 5
    cnt_sum = [0] * 5
    for ent, rr_v in ent_rr.items():
        d = train_deg.get(ent, 0)
        b = next((idx for idx, edge in enumerate(DEGREE_EDGES) if d < edge), 4)
        rr_sum[b] += rr_v
        cnt_sum[b] += ent_cnt[ent]

    bin_mrr = [round(rr_sum[b] / cnt_sum[b], 4) if cnt_sum[b] > 0 else 0.0 for b in range(5)]
    return {
        "mrr": round(float(np.mean(1.0 / ranks_arr)), 4),
        "mr": round(float(np.mean(ranks_arr)), 2),
        "hits1": round(float(np.mean(ranks_arr <= 1.0)), 4),
        "hits3": round(float(np.mean(ranks_arr <= 3.0)), 4),
        "hits10": round(float(np.mean(ranks_arr <= 10.0)), 4),
        "degree_bins": dict(zip(DEGREE_LABELS, bin_mrr)),
        "degree_bin_list": bin_mrr,
        "degree_counts": dict(zip(DEGREE_LABELS, cnt_sum)),
    }


def train_and_eval(data_name: str, seed: int, gpu: int) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")

    cfg = DATASET_PRESETS[data_name]
    ds = load_dataset(data_name)
    model = HAKE(
        num_ent=ds["num_ent"],
        num_rel=ds["num_rel"],
        dim=int(cfg["dim"]),
        gamma=float(cfg["gamma"]),
        modulus_weight=float(cfg["modulus_weight"]),
        phase_weight=float(cfg["phase_weight"]),
    ).to(device)

    lr = float(cfg["lr"])
    steps = int(cfg["steps"])
    eval_every = int(cfg["eval_every"])
    batch_size = int(cfg["batch_size"])
    neg_size = int(cfg["neg_size"])
    adv_temp = float(cfg["adv_temp"])

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_arr = torch.tensor(ds["train"], device=device, dtype=torch.long)
    sub_w_arr = torch.tensor(ds["sub_weights"], device=device, dtype=torch.float32)
    n_train = train_arr.size(0)
    num_ent = ds["num_ent"]
    num_rel = ds["num_rel"]

    # Pre-sort packed int64 keys of training triples on GPU for O(log |T|) true-triple negative filtering
    train_keys = (train_arr[:, 0] * num_rel + train_arr[:, 1]) * num_ent + train_arr[:, 2]
    train_keys, _ = torch.sort(train_keys)
    max_key_idx = train_keys.size(0) - 1

    best_val_mrr = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.time()

    print(
        f"[{data_name}] Training official HAKE | E={num_ent}, R={num_rel}, "
        f"train={n_train}, dim={cfg['dim']}, steps={steps}, lr={lr}"
    )

    for step in range(1, steps + 1):
        model.train()
        if step == int(steps * 0.6) or step == int(steps * 0.85):
            for pg in optimizer.param_groups:
                pg["lr"] *= 0.2

        idx = torch.randint(0, n_train, (batch_size,), device=device)
        batch = train_arr[idx]
        w = sub_w_arr[idx]
        pos_h, pos_r, pos_t = batch[:, 0], batch[:, 1], batch[:, 2]

        mode = "tail-batch" if (step % 2 == 1) else "head-batch"
        neg_ent = torch.randint(0, num_ent, (batch_size, neg_size), device=device)

        # Mask colliding training positives so self-adversarial weighting never penalizes true facts
        if mode == "tail-batch":
            cand_keys = (pos_h.unsqueeze(1) * num_rel + pos_r.unsqueeze(1)) * num_ent + neg_ent
        else:
            cand_keys = (neg_ent * num_rel + pos_r.unsqueeze(1)) * num_ent + pos_t.unsqueeze(1)
        pos_in_train = torch.searchsorted(train_keys, cand_keys).clamp(max=max_key_idx)
        is_true = train_keys[pos_in_train] == cand_keys

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pos_score, neg_score = model.forward_train(pos_h, pos_r, pos_t, neg_ent, mode=mode)
        pos_score = pos_score.float()
        neg_score = neg_score.float()
        with torch.no_grad():
            adv_logits = neg_score * adv_temp
            adv_logits = adv_logits.masked_fill(is_true, -1e9)
            neg_weights = F.softmax(adv_logits, dim=-1)
            neg_weights = neg_weights.masked_fill(is_true, 0.0)
        neg_loss = -(neg_weights * F.logsigmoid(-neg_score)).sum(dim=-1)
        pos_loss = -F.logsigmoid(pos_score)
        loss = ((pos_loss + neg_loss) * w).sum() / w.sum() * 0.5

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % eval_every == 0 or step == steps:
            val_res = evaluate_hake(
                model,
                ds["valid"],
                ds["hr2t"],
                ds["tr2h"],
                ds["train_deg"],
                device,
            )
            elapsed = time.time() - t0
            print(
                f"  step {step:5d}/{steps} ({elapsed:5.1f}s) | loss={loss.item():.4f} | "
                f"valid MRR={val_res['mrr']:.4f} H@1={val_res['hits1']:.4f} H@10={val_res['hits10']:.4f}"
            )
            if val_res["mrr"] > best_val_mrr:
                best_val_mrr = val_res["mrr"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_res = evaluate_hake(
        model,
        ds["test"],
        ds["hr2t"],
        ds["tr2h"],
        ds["train_deg"],
        device,
    )
    out_dir = REPO_ROOT / "openke" / "output" / data_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "hake_best.pth"
    torch.save({"state_dict": best_state, "config": cfg, "seed": seed, "valid_mrr": best_val_mrr}, ckpt_path)

    report = {
        "dataset": data_name,
        "model": "HAKE",
        "seed": seed,
        "config": cfg,
        "best_valid_mrr": best_val_mrr,
        "test": test_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    report_path = out_dir / "hake_degree_eval.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{data_name}] TEST: MRR={test_res['mrr']:.4f}, MR={test_res['mr']}, H@1={test_res['hits1']:.4f}, H@10={test_res['hits10']:.4f}")
    print(f"[{data_name}] DEGREE BINS: {test_res['degree_bin_list']} -> saved to {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate HAKE external baseline across 3 datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["CoDEx-S", "FB15k-237N", "PrimeKG"],
        choices=list(DATASET_PRESETS),
    )
    parser.add_argument("--seed", type=int, default=41504)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    for ds in args.datasets:
        train_and_eval(ds, seed=args.seed, gpu=args.gpu)


if __name__ == "__main__":
    main()
