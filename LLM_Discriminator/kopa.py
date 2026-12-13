"""KoPA structure-prefix adapter modules for multi-scale LLM triple discriminators."""

from typing import Any

import torch
from torch import nn

from process_kge import load_pretrain_kge


def _infer_llm_dim(model: Any, default: int = 4096) -> int:
    config = getattr(model, "config", None)
    if config is not None and getattr(config, "hidden_size", None) is not None:
        return int(config.hidden_size)
    return default


class PretrainKGEmbedding(nn.Module):
    """Projects frozen RotatE/KGE entity & relation embeddings into virtual LLM prefix tokens."""

    def __init__(
        self,
        pretrain_ent_embs: torch.Tensor,
        pretrain_rel_embs: torch.Tensor,
        dim_llm: int,
        num_prefix: int,
    ):
        super().__init__()
        self.num_prefix = num_prefix
        self.llm_dim = dim_llm
        self.emb_dim = num_prefix * dim_llm
        self.ent_embeddings = nn.Embedding.from_pretrained(pretrain_ent_embs, freeze=True)
        self.rel_embeddings = nn.Embedding.from_pretrained(pretrain_rel_embs, freeze=True)
        self.pretrain_dim = self.ent_embeddings.weight.shape[1]
        self.adapter = nn.Linear(self.pretrain_dim, self.emb_dim)

    def forward(self, triple_ids: torch.Tensor) -> torch.Tensor:
        if triple_ids.shape[1] == 3:
            h = self.ent_embeddings(triple_ids[:, 0])
            r = self.rel_embeddings(triple_ids[:, 1])
            t = self.ent_embeddings(triple_ids[:, 2])
            stacked = torch.stack((h, r, t), dim=1)
            return self.adapter(stacked).reshape(-1, 3 * self.num_prefix, self.llm_dim)
        emb = self.ent_embeddings(triple_ids.reshape(-1))
        return self.adapter(emb).reshape(-1, self.num_prefix, self.llm_dim)


class KoPAWithAdapter(nn.Module):
    """Wraps a LoRA-adapted causal LLM with trainable KGE structure-prefix tokens."""

    def __init__(
        self,
        model: Any,
        num_prefix: int,
        kge_model: str,
        pretrain_emb_path: str | None = None,
        llm_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.llama_model = model
        resolved_dim = _infer_llm_dim(model) if llm_dim is None else int(llm_dim)
        ent_embs, rel_embs = load_pretrain_kge(kge_model)
        if pretrain_emb_path is None:
            self.embeddings = PretrainKGEmbedding(
                pretrain_ent_embs=ent_embs,
                pretrain_rel_embs=rel_embs,
                dim_llm=resolved_dim,
                num_prefix=num_prefix,
            )
        else:
            self.embeddings = torch.load(pretrain_emb_path, map_location="cpu", weights_only=False)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[torch.FloatTensor] | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        embedding_ids: torch.LongTensor | None = None,
    ):
        del inputs_embeds
        assert embedding_ids is not None and input_ids is not None
        assert attention_mask is not None and labels is not None

        kg_embeds = self.embeddings(embedding_ids)
        batch_size, seq_len, _ = kg_embeds.shape
        token_embeds = self.llama_model.get_input_embeddings()(input_ids)
        input_embeds = torch.cat((kg_embeds.to(dtype=token_embeds.dtype), token_embeds), dim=1)

        device = token_embeds.device
        prefix_mask = torch.ones((batch_size, seq_len), dtype=attention_mask.dtype, device=device)
        prefix_labels = torch.full((batch_size, seq_len), fill_value=-100, dtype=torch.long, device=device)
        return self.llama_model(
            input_ids=None,
            attention_mask=torch.cat((prefix_mask, attention_mask), dim=-1),
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=input_embeds,
            labels=torch.cat((prefix_labels, labels), dim=-1),
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
