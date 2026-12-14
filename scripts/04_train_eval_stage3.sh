#!/usr/bin/env bash
set -euo pipefail
# Stage 3: Single-end semantic residual CompGCN-ComplEx + decoupled adaptive loss truncation
DATASET="${1:-CoDEx-S}"
AUX_FILE="${2:-}"
AUX_CONF="${3:-}"
SAVE_DIR="${4:-loss_restraint_KGE_model/output/${DATASET,,}/synkgr}"
NAME="${5:-synkgr}"
MODE="${MODE:-train}"
GPU="${GPU:-0}"
SEED="${SEED:-41504}"
RESTORE_ARG=()
[ "$MODE" != "train" ] && RESTORE_ARG=(--restore)

AUX_ARGS=()
if [ -n "$AUX_FILE" ]; then
  AUX_ARGS+=(--aux_triples "$AUX_FILE" --aux_mode both --aux_loss_weight 0.125)
  [ -n "$AUX_CONF" ] && AUX_ARGS+=(--aux_confidence "$AUX_CONF")
fi

CUDA_VISIBLE_DEVICES="$GPU" uv run python loss_restraint_KGE_model/run.py \
  --mode "$MODE" --data "$DATASET" --save "$SAVE_DIR" --name "$NAME" --gpu 0 --seed "$SEED" \
  "${RESTORE_ARG[@]}" \
  --embed_dim 600 --gcn_layer 1 --adapt_aggr 1 --gcn_act gelu --gcn_residual 0.5 \
  --dropout 0.3 --hid_drop 0.4 --semantic_init \
  --semantic_init_path "data/${DATASET}/entity2embedding_bge.pth" \
  --semantic_gate_init 0.05 --semantic_drop 0.5 \
  --n3_reg 0.025 --lbl_smooth 0.1 --loss_restraint_mode adaptive \
  --adaptive_warmup_epochs 20 --adaptive_sigma 1.0 --dual_truncation --graph_gate_mode both \
  --batch_size 1024 --max_epochs 150 --lr 8e-4 --lr_scheduler cosine --amp --eval_every 3 \
  "${AUX_ARGS[@]}"
