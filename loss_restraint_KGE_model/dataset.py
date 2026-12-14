"""Dataset loading with strict sr2o_gt separation and packed sparse-index DataLoaders."""

from collections import defaultdict as ddict
from dataclasses import dataclass
import json
import os

import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class KGDataBundle:
    ent2id: dict[str, int]
    rel2id: dict[str, int]
    id2ent: dict[int, str]
    id2rel: dict[int, str]
    data: dict[str, list[tuple[int, int, int]]]
    sr2o_gt: dict[tuple[int, int], list[int]]
    triples: dict[str, list[dict]]
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    sem_emb: torch.Tensor | None
    aux_conf_map: dict[tuple[int, int, int], float]
    aux_triple_set: set[tuple[int, int, int]]
    num_gt_edges: int = 0
    edge_conf: torch.Tensor | None = None
    aux_fwd_triples: list[tuple[int, int, int]] | None = None


class TrainDataset(Dataset):
    """Lightweight dataset holding compact Python lists; collated into sparse 1D GPU index tensors."""

    def __init__(self, triples: list[dict], use_aux: bool = True):
        self.triples = triples
        self.use_aux = use_aux

    def __len__(self) -> int:
        return len(self.triples)

    def __getitem__(self, idx: int):
        ele = self.triples[idx]
        sub, rel, _ = ele["triple"]
        obs = ele["label"]
        if not self.use_aux:
            return sub, rel, obs, (), ()
        aux = ele.get("aux_label", ())
        confs = [float(c) for c in ele.get("aux_conf", ())]
        return sub, rel, obs, aux, confs


def train_collate(batch):
    subs, rels, row_obs_cnt = [], [], []
    obs_rows, obs_cols = [], []
    aux_rows, aux_cols, aux_confs = [], [], []
    for i, (sub, rel, obs, aux, confs) in enumerate(batch):
        subs.append(sub)
        rels.append(rel)
        row_obs_cnt.append(len(obs))
        if obs:
            obs_rows.extend([i] * len(obs))
            obs_cols.extend(obs)
        if aux:
            aux_rows.extend([i] * len(aux))
            aux_cols.extend(aux)
            aux_confs.extend(confs)
    return (
        torch.tensor(subs, dtype=torch.long),
        torch.tensor(rels, dtype=torch.long),
        torch.tensor(obs_rows, dtype=torch.long),
        torch.tensor(obs_cols, dtype=torch.long),
        torch.tensor(row_obs_cnt, dtype=torch.long),
        torch.tensor(aux_rows, dtype=torch.long),
        torch.tensor(aux_cols, dtype=torch.long),
        torch.tensor(aux_confs, dtype=torch.float32),
    )


class TestDataset(Dataset):
    """Evaluation dataset using strictly clean sr2o_gt filtered indices."""

    def __init__(self, triples: list[dict]):
        self.triples = triples

    def __len__(self) -> int:
        return len(self.triples)

    def __getitem__(self, idx: int):
        ele = self.triples[idx]
        s, r, o = ele["triple"]
        return s, r, o, ele["label"]


def test_collate(batch):
    subs, rels, objs, filt_rows, filt_cols = [], [], [], [], []
    for i, (s, r, o, filt) in enumerate(batch):
        subs.append(s)
        rels.append(r)
        objs.append(o)
        if filt:
            filt_rows.extend([i] * len(filt))
            filt_cols.extend(filt)
    return (
        torch.tensor(subs, dtype=torch.long),
        torch.tensor(rels, dtype=torch.long),
        torch.tensor(objs, dtype=torch.long),
        torch.tensor(filt_rows, dtype=torch.long),
        torch.tensor(filt_cols, dtype=torch.long),
    )


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    cuda: bool,
    collate_fn,
    drop_last: bool = False,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=cuda,
        persistent_workers=(num_workers > 0),
        drop_last=drop_last,
    )


def _read_id_map(path: str) -> dict[str, int]:
    out: dict[str, int] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 2:
                out[parts[0]] = int(parts[1])
    return out


def _load_vocab(params, data_dir: str) -> tuple[dict[str, int], dict[str, int]]:
    ent_file = os.path.join(params.save_dir, "entity2id.txt")
    rel_file = os.path.join(params.save_dir, "relation2id.txt")
    if params.restore and os.path.isfile(ent_file) and os.path.isfile(rel_file):
        ent2id = _read_id_map(ent_file)
        rel2id = {k: v for k, v in _read_id_map(rel_file).items() if not k.endswith("_reverse")}
        return ent2id, rel2id

    ents: dict[str, None] = {}
    rels: dict[str, None] = {}
    for split in ("train", "valid", "test"):
        with open(os.path.join(data_dir, f"{split}.txt"), encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 3:
                    sub, rel, obj = map(str.lower, parts[:3])
                    ents[sub] = None
                    rels[rel] = None
                    ents[obj] = None
    ent2id = {e: i for i, e in enumerate(ents)}
    rel2id = {r: i for i, r in enumerate(rels)}
    os.makedirs(params.save_dir, exist_ok=True)
    with open(ent_file, "w", encoding="utf-8") as f:
        f.writelines(f"{e}\t{i}\n" for e, i in ent2id.items())
    with open(rel_file, "w", encoding="utf-8") as f:
        f.writelines(f"{r}\t{i}\n" for r, i in rel2id.items())
    return ent2id, rel2id


def _load_confidence_map(path: str | None, ent2id: dict, rel2id: dict, num_rel: int) -> dict:
    if not path or not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    conf_map: dict[tuple[int, int, int], float] = {}
    for k, v in (raw.items() if isinstance(raw, dict) else ()):
        parts = k.split("\t")
        if len(parts) == 3:
            s, r, o = map(str.lower, parts)
            if s in ent2id and r in rel2id and o in ent2id:
                hi, ri, ti, c = ent2id[s], rel2id[r], ent2id[o], float(v)
                conf_map[(hi, ri, ti)] = c
                conf_map[(ti, ri + num_rel, hi)] = c
    return conf_map


def _load_semantic_embeddings(params, ent2id: dict, device: torch.device, logger) -> torch.Tensor | None:
    if not params.semantic_init:
        return None
    sem_path = params.semantic_init_path or os.path.join("data", params.dataset, "entity2embedding.pth")
    if not os.path.isfile(sem_path):
        logger.warning(f"Semantic embedding file not found: {sem_path}; disabled.")
        return None
    raw = torch.load(sem_path, map_location="cpu", weights_only=False)
    sample = next(iter(raw.values()))
    dim = sample.numel() if torch.is_tensor(sample) else len(sample)
    lookup = {str(k).lower(): v for k, v in raw.items()}
    mat = torch.zeros((params.num_ent, dim), dtype=torch.float32)
    matched = 0
    for name, idx in ent2id.items():
        vec = lookup.get(name)
        if vec is not None:
            t = vec.float().view(-1) if torch.is_tensor(vec) else torch.tensor(vec, dtype=torch.float32)
            norm = float(t.norm().item())
            mat[idx] = (t / norm) if norm > 1e-8 else t
            matched += 1
    logger.info(f"Loaded semantic embeddings from {sem_path}: matched {matched}/{params.num_ent} (dim={dim})")
    return mat.to(device)


def load_kg_data(params, device: torch.device, logger) -> KGDataBundle:
    """Load train/valid/test + optional filtered aux triples with strict sr2o_gt separation."""
    data_dir = os.path.join("data", params.dataset)
    ent2id, rel2id = _load_vocab(params, data_dir)
    params.num_ent, params.num_rel = len(ent2id), len(rel2id)
    id2ent = {i: e for e, i in ent2id.items()}
    id2rel = {i: r for r, i in rel2id.items()}
    id2rel.update({i + params.num_rel: f"{r}_reverse" for r, i in rel2id.items()})

    data: dict[str, list[tuple[int, int, int]]] = ddict(list)
    sr2o_gt_sets: dict[tuple[int, int], set[int]] = ddict(set)
    sr2o_train_obs: dict[tuple[int, int], set[int]] = ddict(set)

    for split in ("train", "valid", "test"):
        with open(os.path.join(data_dir, f"{split}.txt"), encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                s, r, o = map(str.lower, parts[:3])
                if s not in ent2id or r not in rel2id or o not in ent2id:
                    continue
                hi, ri, ti = ent2id[s], rel2id[r], ent2id[o]
                data[split].append((hi, ri, ti))
                sr2o_gt_sets[(hi, ri)].add(ti)
                sr2o_gt_sets[(ti, ri + params.num_rel)].add(hi)
                if split == "train":
                    sr2o_train_obs[(hi, ri)].add(ti)
                    sr2o_train_obs[(ti, ri + params.num_rel)].add(hi)

    data["train_gt"] = list(data["train"])
    train_gt_set = set(data["train_gt"])
    aux_conf_map = _load_confidence_map(params.aux_confidence, ent2id, rel2id, params.num_rel)
    aux_triple_set: set[tuple[int, int, int]] = set()
    sr2o_aux: dict[tuple[int, int], set[int]] = ddict(set)
    aux_graph_edges: list[tuple[int, int, int]] = []

    if params.aux_triples and os.path.isfile(params.aux_triples):
        with open(params.aux_triples, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                s, r, o = map(str.lower, parts[:3])
                if s not in ent2id or r not in rel2id or o not in ent2id:
                    continue
                tri = (ent2id[s], rel2id[r], ent2id[o])
                if tri in train_gt_set or tri in aux_triple_set:
                    continue
                aux_graph_edges.append(tri)
                hi, ri, ti = tri
                aux_triple_set.add(tri)
                aux_triple_set.add((ti, ri + params.num_rel, hi))
                if params.aux_mode == "both":
                    sr2o_aux[(hi, ri)].add(ti)
                    sr2o_aux[(ti, ri + params.num_rel)].add(hi)
        logger.info(f"Loaded {len(aux_graph_edges)} aux triples from {params.aux_triples} (mode={params.aux_mode})")

    n_gt = len(data["train_gt"])
    fwd_edges = list(data["train_gt"]) + aux_graph_edges
    src_f = [h for h, _, _ in fwd_edges]
    dst_f = [t for _, _, t in fwd_edges]
    rel_f = [r for _, r, _ in fwd_edges]
    rel_b = [r + params.num_rel for _, r, _ in fwd_edges]
    edge_index = torch.tensor([src_f + dst_f, dst_f + src_f], dtype=torch.long, device=device)
    edge_type = torch.tensor(rel_f + rel_b, dtype=torch.long, device=device)
    aux_c = [float(aux_conf_map.get(tri, 1.0)) for tri in aux_graph_edges]
    edge_conf = torch.tensor([1.0] * n_gt + aux_c + [1.0] * n_gt + aux_c, dtype=torch.float32, device=device)

    sr2o_gt = {k: sorted(v) for k, v in sr2o_gt_sets.items()}
    triples: dict[str, list[dict]] = ddict(list)
    for sub, rel in sorted(set(sr2o_train_obs.keys()) | set(sr2o_aux.keys())):
        obs_set = sr2o_train_obs.get((sub, rel), set())
        obs_list = sorted(obs_set)
        aux_list = sorted(o for o in sr2o_aux.get((sub, rel), ()) if o not in obs_set)
        if not obs_list and not aux_list:
            continue
        aux_confs = [aux_conf_map.get((sub, rel, o), 1.0) for o in aux_list]
        triples["train"].append(
            {"triple": (sub, rel, -1), "label": obs_list, "aux_label": aux_list, "aux_conf": aux_confs}
        )

    for split in ("valid", "test"):
        for sub, rel, obj in data[split]:
            rel_inv = rel + params.num_rel
            triples[f"{split}_tail"].append({"triple": (sub, rel, obj), "label": sr2o_gt[(sub, rel)]})
            triples[f"{split}_head"].append({"triple": (obj, rel_inv, sub), "label": sr2o_gt[(obj, rel_inv)]})

    sem_emb = _load_semantic_embeddings(params, ent2id, device, logger)
    return KGDataBundle(
        ent2id=ent2id,
        rel2id=rel2id,
        id2ent=id2ent,
        id2rel=id2rel,
        data=dict(data),
        sr2o_gt=sr2o_gt,
        triples=dict(triples),
        edge_index=edge_index,
        edge_type=edge_type,
        sem_emb=sem_emb,
        aux_conf_map=aux_conf_map,
        aux_triple_set=aux_triple_set,
        num_gt_edges=n_gt,
        edge_conf=edge_conf,
        aux_fwd_triples=aux_graph_edges,
    )
