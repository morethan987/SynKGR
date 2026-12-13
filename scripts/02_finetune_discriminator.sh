#!/usr/bin/env bash
set -euo pipefail
# Stage 1b: Build train-only KoPA JSON & fine-tune Qwen2.5-1.5B LoRA discriminator
DATASET="${1:-PrimeKG}"
BASE_MODEL="${2:-models/qwen2.5-1.5b-instruct}"
OUT_DIR="LLM_Discriminator/output/qwen25_1.5b_${DATASET,,}"
GPUS="${GPUS:-0,1}"
NPROC=$(echo "$GPUS" | awk -F',' '{print NF}')

uv run python LLM_Discriminator/build_llm_data.py \
  --data_dir "data/${DATASET}" \
  --output_prefix "LLM_Discriminator/data/${DATASET}" \
  --neg_ratio 2 --max_train_pos 30000

CUDA_VISIBLE_DEVICES="$GPUS" TOKENIZERS_PARALLELISM=false \
uv run torchrun --nproc_per_node="$NPROC" --master_port=29612 LLM_Discriminator/finetune.py \
  --base_model "$BASE_MODEL" \
  --data_path "LLM_Discriminator/data/${DATASET}-train.json" \
  --output_dir "$OUT_DIR" \
  --kge_model "LLM_Discriminator/data/${DATASET}-rotate.pth" \
  --num_epochs 1 --lora_r 16 --learning_rate 3e-4 \
  --batch_size 64 --micro_batch_size 8 --num_prefix 1 \
  --lora_target_modules '[q_proj,k_proj,v_proj,o_proj]' \
  --train_sampling_strategy group_by_length --train_on_inputs False \
  --gradient_checkpointing False

CUDA_VISIBLE_DEVICES="${GPUS%%,*}" uv run python LLM_Discriminator/test_with_discriminator.py \
  --llm_path "$BASE_MODEL" --lora_path "$OUT_DIR" \
  --test_json "LLM_Discriminator/data/${DATASET}-test.json" \
  --output_json "${OUT_DIR}/eval_metrics.json" --batch_size 64 --dtype bf16
