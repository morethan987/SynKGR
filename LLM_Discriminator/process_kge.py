"""Load pretrained OpenKE entity and relation embedding matrices onto CPU."""

import torch


def load_pretrain_kge(path: str) -> tuple[torch.Tensor, torch.Tensor]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if "ent_re_embeddings.weight" in state:
        ent_embs = torch.cat(
            (state["ent_re_embeddings.weight"].detach().clone(), state["ent_im_embeddings.weight"].detach().clone()),
            dim=-1,
        )
        rel_embs = torch.cat(
            (state["rel_re_embeddings.weight"].detach().clone(), state["rel_im_embeddings.weight"].detach().clone()),
            dim=-1,
        )
    else:
        ent_embs = state["ent_embeddings.weight"].detach().clone()
        rel_embs = state["rel_embeddings.weight"].detach().clone()
        if ent_embs.shape[1] != rel_embs.shape[1]:
            rel_embs = torch.cat((rel_embs, rel_embs), dim=-1)

    ent_embs.requires_grad_(False)
    rel_embs.requires_grad_(False)
    return ent_embs, rel_embs
