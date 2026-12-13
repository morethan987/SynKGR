import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict, Any, Tuple, Union

from MCTS.base_discriminator import BaseDiscriminator
from MCTS.prompts import ALPACA_PROMPT


class TriplesDiscriminator(BaseDiscriminator):

    def __init__(
        self,
        llm_path: str,
        lora_path: str,
        embedding_path: str,
        device: str = "",
        dtype: Union[str, torch.dtype] = "bf16",
        batch_size: int = 8,
        threshold: float = 0.5,
    ):
        """
        Initializes the TriplesDiscriminator.

        Args:
            llm_path (str): Path to the base language model (e.g., Alpaca-7B).
            lora_path (str): Path to the trained LoRA weights.
            embedding_path (str): Path to the knowledge graph embeddings file (.pth).
            device (str, optional): The device to run the model on ('npu', 'cuda', 'cpu').
            dtype (str, optional): The data type for model computations ('bf16', 'fp16', 'fp32').
            batch_size (int, optional): The batch size for judging triples.
        """
        self.llm_path = llm_path
        self.lora_path = lora_path
        self.embedding_path = embedding_path
        self.batch_size = batch_size
        self.default_threshold = threshold
        if device:
            self.device = device
        elif hasattr(torch, "npu") and torch.npu.is_available():
            self.device = "npu"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        # Set torch dtype based on the string or torch.dtype input
        if isinstance(dtype, torch.dtype):
            self.torch_dtype = dtype
        else:
            self.torch_dtype = {
                "fp32": torch.float32,
                "float32": torch.float32,
                "fp16": torch.float16,
                "float16": torch.float16,
                "bf16": torch.bfloat16,
                "bfloat16": torch.bfloat16,
            }.get(str(dtype).lower(), torch.bfloat16)
        self._load_model_and_tokenizer()

    @staticmethod
    def resolve_true_false_token_ids(tokenizer) -> Tuple[int, int]:
        """Resolve the exact token IDs for 'True' and 'False' in the prompt response position."""
        prefix = ALPACA_PROMPT.format(input="x", output="").rstrip("\n") + "\n"
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        true_full = tokenizer.encode(prefix + "True", add_special_tokens=False)
        false_full = tokenizer.encode(prefix + "False", add_special_tokens=False)
        if len(true_full) > len(prefix_ids) and len(false_full) > len(prefix_ids):
            true_token_id = int(true_full[len(prefix_ids)])
            false_token_id = int(false_full[len(prefix_ids)])
        else:
            true_ids = tokenizer.encode("True", add_special_tokens=False)
            false_ids = tokenizer.encode("False", add_special_tokens=False)
            true_token_id = int(true_ids[-1])
            false_token_id = int(false_ids[-1])
        assert true_token_id != false_token_id, (
            f"Resolved identical token IDs for 'True' and 'False': {true_token_id}"
        )
        return true_token_id, false_token_id
    def _load_model_and_tokenizer(self):
        """
        Loads the tokenizer, base model, LoRA weights, and KG embeddings.
        Supports both LLaMA/Alpaca and Qwen2.5 backbones.
        """
        print(f"Loading model components to device: {self.device}")

        # 1. Load tokenizer and resolve True/False token IDs dynamically
        self.tokenizer = AutoTokenizer.from_pretrained(self.llm_path, local_files_only=True)
        self.true_token_id, self.false_token_id = self.resolve_true_false_token_ids(self.tokenizer)
        self.TRUE_TOKEN_ID = self.true_token_id
        self.FALSE_TOKEN_ID = self.false_token_id

        # 2. Load base model
        model = AutoModelForCausalLM.from_pretrained(
            self.llm_path,
            torch_dtype=self.torch_dtype,
            local_files_only=True
        ).to(self.device)
        self.llm_dim = int(model.config.hidden_size)

        # 3. Apply LoRA weights (PeftModel)
        self.model = PeftModel.from_pretrained(
            model,
            self.lora_path,
            torch_dtype=self.torch_dtype,
        ).to(self.device)

        # 4. Preserve valid tokenizer/model special token IDs without clobbering
        is_llama_like = getattr(model.config, "model_type", "").lower() in ("llama", "alpaca")
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.unk_token_id is not None:
                self.tokenizer.pad_token_id = self.tokenizer.unk_token_id
            elif is_llama_like:
                self.tokenizer.pad_token_id = 0
            else:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

        if getattr(self.model.config, "bos_token_id", None) is None:
            if self.tokenizer.bos_token_id is not None:
                self.model.config.bos_token_id = self.tokenizer.bos_token_id
            elif is_llama_like:
                self.model.config.bos_token_id = 1
        if getattr(self.model.config, "eos_token_id", None) is None:
            if self.tokenizer.eos_token_id is not None:
                self.model.config.eos_token_id = self.tokenizer.eos_token_id
            elif is_llama_like:
                self.model.config.eos_token_id = 2

        # 5. Load and validate knowledge graph embeddings
        self.kg_embeddings = torch.load(
            self.embedding_path, map_location=self.device, weights_only=False
        )
        if hasattr(self.kg_embeddings, "to"):
            self.kg_embeddings = self.kg_embeddings.to(self.device)
        if hasattr(self.kg_embeddings, "eval"):
            self.kg_embeddings.eval()
        emb_llm_dim = getattr(self.kg_embeddings, "llm_dim", None)
        if emb_llm_dim is None and hasattr(self.kg_embeddings, "adapter"):
            num_prefix = getattr(self.kg_embeddings, "num_prefix", 1)
            emb_llm_dim = self.kg_embeddings.adapter.out_features // max(1, num_prefix)
        if emb_llm_dim is not None and int(emb_llm_dim) != self.llm_dim:
            raise ValueError(
                f"KG embedding dim ({emb_llm_dim}) does not match base model hidden_size ({self.llm_dim})"
            )

        # 6. Set model to evaluation mode
        self.model.eval()
        print(
            f"Model and tokenizer loaded successfully (hidden_size={self.llm_dim}, "
            f"true_id={self.true_token_id}, false_id={self.false_token_id}, "
            f"pad_id={self.tokenizer.pad_token_id})."
        )
    def _get_p_true_batch(self, batch_data: List[Dict[str, Any]]) -> torch.Tensor:
        """
        Forward pass to get P(True) for a batch of triples.

        Returns:
            torch.Tensor of shape (batch_size,) with P(True) for each triple
        """
        prompts = [
            ALPACA_PROMPT.format(input=item["input"], output="").rstrip("\n") + "\n"
            for item in batch_data
        ]

        inputs = self.tokenizer(
            prompts, return_tensors="pt", padding=True
        )
        input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)

        token_embeds = self.model.get_input_embeddings()(input_ids).to(self.torch_dtype)

        embedding_ids = torch.LongTensor(
            [item["embedding_ids"] for item in batch_data]
        ).to(self.device)
        prefix_embeds = self.kg_embeddings(embedding_ids).to(self.torch_dtype)

        input_embeds = torch.cat((prefix_embeds, token_embeds), dim=1)

        prefix_len = prefix_embeds.shape[1]
        prefix_attention = torch.ones(
            attention_mask.shape[0], prefix_len,
            dtype=attention_mask.dtype, device=self.device
        )
        full_attention_mask = torch.cat([prefix_attention, attention_mask], dim=1)

        outputs = self.model(
            inputs_embeds=input_embeds,
            attention_mask=full_attention_mask,
            use_cache=False,
            logits_to_keep=1,
        )


        last_logits = outputs.logits[:, -1, :]
        logit_true = last_logits[:, self.true_token_id]
        logit_false = last_logits[:, self.false_token_id]
        binary_logits = torch.stack([logit_true, logit_false], dim=-1)
        p_true = torch.softmax(binary_logits, dim=-1)[:, 0]

        return p_true

    def judge_batch(self, triples_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Judges a list of triples using forward() + logit extraction.

        Args:
            triples_list: Each item contains "input" and "embedding_ids".

        Returns:
            List of dicts with "triple_str", "is_correct", and "confidence".
        """
        results = []
        with torch.no_grad():
            for i in range(0, len(triples_list), self.batch_size):
                batch_data = triples_list[i:i + self.batch_size]

                p_true_list = self._get_p_true_batch(batch_data).detach().float().cpu().tolist()
                for item, score_val in zip(batch_data, p_true_list):
                    results.append({
                        "triple_str": item.get("input", ""),
                        "is_correct": bool(score_val >= self.default_threshold),
                        "confidence": score_val,
                        "p_true": score_val,
                    })
        return results

    def calibrate(
        self,
        samples_with_labels: List[Dict[str, Any]],
        beta: float = 1.0,
    ):
        """
        在带标签的样本上搜索最优 P(True) 阈值（支持 F-beta 优化，默认 beta=1.0 即 F1）。

        Args:
            samples_with_labels: 每个元素包含 "input", "embedding_ids", "label" (1=正, 0=负)
            beta: F-beta 权重（beta=1.0 为 F1，beta=0.5 偏向高精度）
        """
        all_scores = []
        all_labels = []

        with torch.no_grad():
            total_batches = (len(samples_with_labels) + self.batch_size - 1) // self.batch_size
            for batch_idx, i in enumerate(range(0, len(samples_with_labels), self.batch_size)):
                batch = samples_with_labels[i:i + self.batch_size]
                batch_data = [{"input": s["input"], "embedding_ids": s["embedding_ids"]} for s in batch]
                p_true_list = self._get_p_true_batch(batch_data).detach().float().cpu().tolist()
                all_scores.extend(p_true_list)
                all_labels.extend(s["label"] for s in batch)
                if (batch_idx + 1) % 50 == 0 or batch_idx == total_batches - 1:
                    print(f"[LLM Discriminator] Calibration progress: {batch_idx + 1}/{total_batches} batches")

        scores_arr = np.array(all_scores)
        labels_arr = np.array(all_labels)

        best_thresh = self.default_threshold
        best_score = 0.0
        beta_sq = float(beta) ** 2

        candidate_thresholds = np.percentile(scores_arr, np.arange(5, 96, 2))
        for thresh in candidate_thresholds:
            preds = (scores_arr >= thresh).astype(int)
            tp = np.sum((preds == 1) & (labels_arr == 1))
            fp = np.sum((preds == 1) & (labels_arr == 0))
            fn = np.sum((preds == 0) & (labels_arr == 1))
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            denom = beta_sq * precision + recall
            f_beta = ((1.0 + beta_sq) * precision * recall / denom) if denom > 0 else 0.0
            if f_beta > best_score:
                best_score = f_beta
                best_thresh = float(thresh)

        self.default_threshold = best_thresh
        print(f"[LLM Discriminator] Calibrated threshold: {best_thresh:.4f} (F{beta:g}={best_score:.4f})")
        print(f"  Score stats: min={scores_arr.min():.4f}, max={scores_arr.max():.4f}, "
              f"mean={scores_arr.mean():.4f}")
