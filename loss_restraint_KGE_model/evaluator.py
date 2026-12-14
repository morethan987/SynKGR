"""Fast cached-GNN, sparse-mask, sort-free evaluator for all Stage-3 benchmark modes."""

from collections import defaultdict as ddict
import time

import torch

from dataset import KGDataBundle, TestDataset, make_loader, test_collate
from helper import get_combined_results
from model import CompGCNComplEx


class Evaluator:
    def __init__(self, model: CompGCNComplEx, bundle: KGDataBundle, params, device: torch.device, logger):
        self.model = model
        self.bundle = bundle
        self.p = params
        self.device = device
        self.logger = logger
        self._loaders: dict[str, torch.utils.data.DataLoader] = {}


    def _get_loader(self, split_key: str, triples: list[dict] | None = None):
        if triples is not None:
            return make_loader(
                TestDataset(triples), self.p.batch_size, False, 0, self.device.type == "cuda", test_collate
            )
        if split_key not in self._loaders:
            self._loaders[split_key] = make_loader(
                TestDataset(self.bundle.triples[split_key]),
                self.p.batch_size,
                False,
                0,
                self.device.type == "cuda",
                test_collate,
            )
        return self._loaders[split_key]

    @torch.no_grad()
    def _predict_split(
        self,
        split_key: str,
        all_ent: torch.Tensor,
        all_rel: torch.Tensor,
        collect_entity_mrr: bool = False,
        triples: list[dict] | None = None,
    ) -> tuple[dict[str, float], dict[int, float], dict[int, int]]:
        """Sparse-masked, sort-free O(B*N) exact ranking with single end-of-split sync."""
        loader = self._get_loader(split_key, triples)
        acc = torch.zeros(6, device=self.device, dtype=torch.float64)  # mr, mrr, h1, h3, h5, h10
        count = 0
        ent_rr: dict[int, float] = ddict(float)
        ent_cnt: dict[int, int] = ddict(int)
        nb = self.device.type == "cuda"

        for sub, rel, obj, filt_row, filt_col in loader:
            sub = sub.to(self.device, non_blocking=nb)
            rel = rel.to(self.device, non_blocking=nb)
            obj = obj.to(self.device, non_blocking=nb)
            filt_row = filt_row.to(self.device, non_blocking=nb)
            filt_col = filt_col.to(self.device, non_blocking=nb)

            pred = self.model.decode(sub, rel, all_ent, all_rel).float()
            b_idx = torch.arange(pred.size(0), device=self.device)
            target_scores = pred[b_idx, obj].clone()

            if filt_row.numel() > 0:
                pred[filt_row, filt_col] = float("-inf")
            pred[b_idx, obj] = target_scores

            greater = (pred > target_scores.unsqueeze(1)).sum(dim=1)
            equal = ((pred == target_scores.unsqueeze(1)).sum(dim=1) - 1).clamp(min=0)
            ranks = (greater + 1).float() + 0.5 * equal.float()
            rr = 1.0 / ranks

            count += ranks.numel()
            acc[0] += ranks.sum()
            acc[1] += rr.sum()
            acc[2] += (ranks <= 1).sum()
            acc[3] += (ranks <= 3).sum()
            acc[4] += (ranks <= 5).sum()
            acc[5] += (ranks <= 10).sum()

            if collect_entity_mrr:
                for o_id, rr_val in zip(obj.cpu().tolist(), rr.cpu().tolist()):
                    ent_rr[o_id] += rr_val
                    ent_cnt[o_id] += 1

        vals = acc.cpu().tolist()
        results = {
            "count": float(count),
            "mr": vals[0],
            "mrr": vals[1],
            "hits@1": vals[2],
            "hits@3": vals[3],
            "hits@5": vals[4],
            "hits@10": vals[5],
        }
        return results, ent_rr, ent_cnt

    @torch.no_grad()
    def evaluate(
        self,
        split_prefix: str = "valid",
        collect_entity_mrr: bool = False,
        tail_triples: list[dict] | None = None,
        head_triples: list[dict] | None = None,
    ) -> dict[str, float]:
        self.model.eval()
        all_ent, all_rel = self.model.encode_graph(apply_drop=False)
        left, l_rr, l_cnt = self._predict_split(f"{split_prefix}_tail", all_ent, all_rel, collect_entity_mrr, tail_triples)
        right, r_rr, r_cnt = self._predict_split(f"{split_prefix}_head", all_ent, all_rel, collect_entity_mrr, head_triples)
        combined = get_combined_results(left, right)
        if collect_entity_mrr:
            tot_rr, tot_cnt = ddict(float), ddict(int)
            for d_rr, d_cnt in ((l_rr, l_cnt), (r_rr, r_cnt)):
                for k, v in d_rr.items():
                    tot_rr[k] += v
                for k, v in d_cnt.items():
                    tot_cnt[k] += v
            combined["_ent_rr"] = tot_rr  # type: ignore[assignment]
            combined["_ent_cnt"] = tot_cnt  # type: ignore[assignment]
        return combined

    def log_results(self, tag: str, res: dict[str, float]) -> None:
        self.logger.info(
            f"{tag} | MRR: Tail={res['left_mrr']:.5f}, Head={res['right_mrr']:.5f}, Avg={res['mrr']:.5f} | "
            f"MR: {res['mr']:.2f} | H@1={res['hits@1']:.5f}, H@3={res['hits@3']:.5f}, H@5={res['hits@5']:.5f}, H@10={res['hits@10']:.5f}"
        )

    def _eval_subsets(self, prefix: str, subsets: dict[str, list[tuple[int, int, int]]]) -> dict[str, dict[str, float]]:
        summary: dict[str, dict[str, float]] = {}
        for key, tlist in subsets.items():
            if not tlist:
                continue
            tail_d, head_d = [], []
            for s, r, o in tlist:
                r_inv = r + self.p.num_rel
                tail_d.append({"triple": (s, r, o), "label": self.bundle.sr2o_gt[(s, r)]})
                head_d.append({"triple": (o, r_inv, s), "label": self.bundle.sr2o_gt[(o, r_inv)]})
            res = self.evaluate(f"{prefix}_{key}", tail_triples=tail_d, head_triples=head_d)
            summary[key] = res
            self.log_results(f"{prefix}[{key}] (n={len(tlist)})", res)
        return summary

    def test_relation_type(self) -> dict[str, dict[str, float]]:
        rel_h2t: dict[int, dict[int, set[int]]] = ddict(lambda: ddict(set))
        rel_t2h: dict[int, dict[int, set[int]]] = ddict(lambda: ddict(set))
        for h, r, t in self.bundle.data["train_gt"]:
            rel_h2t[r][h].add(t)
            rel_t2h[r][t].add(h)
        rel_map: dict[int, str] = {}
        for r in range(self.p.num_rel):
            if not rel_h2t[r] or not rel_t2h[r]:
                rel_map[r] = "n-n"
                continue
            avg_t = sum(len(v) for v in rel_h2t[r].values()) / len(rel_h2t[r])
            avg_h = sum(len(v) for v in rel_t2h[r].values()) / len(rel_t2h[r])
            rel_map[r] = (
                "1-1" if (avg_t < 1.5 and avg_h < 1.5) else
                "1-n" if (avg_t >= 1.5 and avg_h < 1.5) else
                "n-1" if (avg_t < 1.5 and avg_h >= 1.5) else "n-n"
            )
        subsets = {k: [t for t in self.bundle.data["test"] if rel_map.get(t[1]) == k] for k in ("1-1", "1-n", "n-1", "n-n")}
        return self._eval_subsets("Relation", subsets)

    def test_relation_pattern(self) -> dict[str, dict[str, float]]:
        all_gt = self.bundle.data["train_gt"] + self.bundle.data["valid"] + self.bundle.data["test"]
        gt_set = set(all_gt)
        by_rel: dict[int, list[tuple[int, int, int]]] = ddict(list)
        for tri in all_gt:
            by_rel[tri[1]].append(tri)
        sym_r, anti_r, inv_r, refl_r = set(), set(), set(), set()
        for r, tlist in by_rel.items():
            n = len(tlist)
            sym_frac = sum(1 for h, _, t in tlist if (t, r, h) in gt_set) / n
            if sym_frac >= 0.5:
                sym_r.add(r)
            if sym_frac <= 0.05:
                anti_r.add(r)
            if sum(1 for h, _, t in tlist if h == t) / n >= 0.05:
                refl_r.add(r)
            if any(r2 != r and sum(1 for h, _, t in tlist if (t, r2, h) in gt_set) / n >= 0.3 for r2 in by_rel):
                inv_r.add(r)

        out_nb, in_nb = ddict(set), ddict(set)
        for h, _, t in self.bundle.data["train_gt"]:
            if h != t:
                out_nb[h].add(t)
                in_nb[t].add(h)
        subsets = {
            "symmetry": [t for t in self.bundle.data["test"] if t[1] in sym_r],
            "antisymmetry": [t for t in self.bundle.data["test"] if t[1] in anti_r],
            "inversion": [t for t in self.bundle.data["test"] if t[1] in inv_r],
            "reflexivity": [t for t in self.bundle.data["test"] if t[1] in refl_r],
            "composition": [t for t in self.bundle.data["test"] if (out_nb[t[0]] & in_nb[t[2]]) - {t[0], t[2]}],
        }
        return self._eval_subsets("Pattern", subsets)

    def test_entity_degree(self) -> list[float]:
        res = self.evaluate("test", collect_entity_mrr=True)
        ent_rr: dict[int, float] = res["_ent_rr"]  # type: ignore[assignment]
        ent_cnt: dict[int, int] = res["_ent_cnt"]  # type: ignore[assignment]
        deg: dict[int, int] = ddict(int)
        for h, _, t in self.bundle.data["train_gt"]:
            deg[h] += 1
            deg[t] += 1
        edges = [10, 15, 20, 50, 100, 200, 350]
        rr_sum, cnt_sum = [0.0] * (len(edges) + 1), [0] * (len(edges) + 1)
        for ent, rr_v in ent_rr.items():
            b = next((i for i, e in enumerate(edges) if deg[ent] < e), len(edges))
            rr_sum[b] += rr_v
            cnt_sum[b] += ent_cnt[ent]
        perf = [(rr_sum[i] / cnt_sum[i]) if cnt_sum[i] > 0 else 0.0 for i in range(len(rr_sum))]
        self.logger.info(f"Entity degree bin counts: {cnt_sum}")
        self.logger.info(f"Entity degree MRR: {[round(x, 5) for x in perf]}")
        return perf

    @torch.no_grad()
    def test_inference_time(self) -> float:
        self.model.eval()
        all_ent, all_rel = self.model.encode_graph(apply_drop=False)
        tail_loader, head_loader = self._get_loader("test_tail"), self._get_loader("test_head")
        nb = self.device.type == "cuda"
        for i, (sub, rel, _, _, _) in enumerate(tail_loader):
            if i >= 3:
                break
            _ = self.model.decode(sub.to(self.device, non_blocking=nb), rel.to(self.device, non_blocking=nb), all_ent, all_rel)
        if nb:
            torch.cuda.synchronize(self.device)
        total_q, total_ms = 0, 0.0
        for loader in (tail_loader, head_loader):
            for sub, rel, _, _, _ in loader:
                sub, rel = sub.to(self.device, non_blocking=nb), rel.to(self.device, non_blocking=nb)
                if nb:
                    torch.cuda.synchronize(self.device)
                t0 = time.perf_counter()
                _ = self.model.decode(sub, rel, all_ent, all_rel)
                if nb:
                    torch.cuda.synchronize(self.device)
                total_ms += (time.perf_counter() - t0) * 1000.0
                total_q += sub.size(0)
        avg_ms = total_ms / max(1, total_q)
        self.logger.info(f"Inference benchmark: {total_q} queries in {total_ms:.2f} ms -> {avg_ms:.4f} ms/query")
        return avg_ms

    @torch.no_grad()
    def case_study(self, queries: list[str] | None = None, top_k: int = 5) -> None:
        self.model.eval()
        all_ent, all_rel = self.model.encode_graph(apply_drop=False)
        for raw in (queries or ()):
            parts = raw.strip().split("\t")
            if len(parts) != 3:
                continue
            s_n, r_n, o_n = map(str.lower, parts)
            if s_n not in self.bundle.ent2id or r_n not in self.bundle.rel2id or o_n not in self.bundle.ent2id:
                continue
            hi, ri, ti = self.bundle.ent2id[s_n], self.bundle.rel2id[r_n], self.bundle.ent2id[o_n]
            scores = self.model.decode(
                torch.tensor([hi], device=self.device), torch.tensor([ri], device=self.device), all_ent, all_rel
            )[0].float()
            target_s = scores[ti].item()
            for known in self.bundle.sr2o_gt.get((hi, ri), ()):
                if known != ti:
                    scores[known] = float("-inf")
            rank = int((scores > target_s).sum().item()) + 1
            top_names = [self.bundle.id2ent[i] for i in torch.topk(scores, min(top_k, scores.numel())).indices.cpu().tolist()]
            self.logger.info(f"Case ({s_n}, {r_n}, {o_n}): rank={rank} | top-{top_k}={top_names}")
