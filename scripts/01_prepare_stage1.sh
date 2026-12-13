#!/usr/bin/env bash
set -euo pipefail
# Stage 1a: Encode offline BGE entity descriptions & train OpenKE RotatE
DATASET="${1:-PrimeKG}"
EMBED_MODEL="${2:-models/bge-large-en-v1.5}"
GPU="${GPU:-0}"

CUDA_VISIBLE_DEVICES="$GPU" uv run python data/run_embedding.py \
  --dataset "data/${DATASET}" \
  --embedding_dir "${EMBED_MODEL}" \
  --output_path "data/${DATASET}/entity2embedding_bge.pth" \
  --batch_size 256

CUDA_VISIBLE_DEVICES="$GPU" uv run python LLM_Discriminator/train_kge.py \
  --model RotatE \
  --in_path "openke/${DATASET}/" \
  --out_path "openke/output/${DATASET}/rotate" \
  --dimension 256 --batch_size 2048 --learning_rate 2e-5 \
  --margin 6.0 --epsilon 2.0 --neg_ent 64 --epochs 200 --use_gpu

mkdir -p LLM_Discriminator/data
cp -f "openke/output/${DATASET}/rotate/checkpoint/rotate.ckpt" "LLM_Discriminator/data/${DATASET}-rotate.pth"

