#!/usr/bin/env bash
set -euo pipefail
# Stage 2: Preprocess sparse queries -> DDP cardinality-gated MCTS -> train-only filter
DATASET="${1:-PrimeKG}"
BASE_MODEL="${2:-models/qwen2.5-1.5b-instruct}"
LORA_DIR="LLM_Discriminator/output/qwen25_1.5b_${DATASET,,}"
OUT_DIR="MCTS/output/${DATASET,,}/mcts_qwen15b_gated"
PROC_FILE="MCTS/output/processed_data_${DATASET,,}_gated.pth"
GPUS="${GPUS:-0,1,2}"
NPROC=$(echo "$GPUS" | awk -F',' '{print NF}')

case "$DATASET" in
  CoDEx-S)    DEFAULT_TH="0.0005" ;;
  FB15k-237N) DEFAULT_TH="0.00009" ;;
  PrimeKG)    DEFAULT_TH="0.00011" ;;
  *)          DEFAULT_TH="0.0001" ;;
esac
THRESHOLD="${THRESHOLD:-$DEFAULT_TH}"

uv run python MCTS/preprocess.py \
  --data_folder "data/${DATASET}" --output_file "$PROC_FILE" \
  --threshold "$THRESHOLD" --enable_cardinality_gating


CUDA_VISIBLE_DEVICES="$GPUS" TOKENIZERS_PARALLELISM=false \
uv run torchrun --nproc_per_node="$NPROC" --master_port=29621 MCTS/runner.py \
  --data_folder "data/${DATASET}" --processed_data "$PROC_FILE" --output_folder "$OUT_DIR" \
  --entity2embedding_path "data/${DATASET}/entity2embedding_bge.pth" \
  --kge_path "LLM_Discriminator/data/${DATASET}-rotate.pth" \
  --llm_path "$BASE_MODEL" --lora_path "$LORA_DIR" --embedding_path "${LORA_DIR}/embeddings.pth" \
  --dtype bf16 --batch_size 64 --budget_per_entity 64 --mcts_iterations 6 \
  --leaf_threshold 32 --target_depth 4 --enable_type_constraint \
  --enable_cardinality_gating --cardinality_threshold 1.5 --adaptive_exploration \
  --max_aux_per_pair 15 --checkpoint_interval 50

uv run python MCTS/filter_auxiliary_triples.py \
  --dataset "$DATASET" --data_dir "data/${DATASET}" \
  --input "${OUT_DIR}/discovered_triplets.txt" \
  --confidence_in "${OUT_DIR}/auxiliary_triples_confidence.json" \
  --output "${OUT_DIR}/filtered_c80_k5.txt" \
  --confidence_out "${OUT_DIR}/filtered_c80_k5_conf.json" \
  --min_conf 0.80 --max_per_sr 5 --enable_type_constraint --enable_cardinality_gating
