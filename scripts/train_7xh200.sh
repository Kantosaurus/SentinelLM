#!/usr/bin/env bash
# Launch SentinelLM fine-tuning across 7x H200 GPUs using DeepSpeed ZeRO-2.
#
# Usage:
#   bash scripts/train_7xh200.sh                    # defaults
#   bash scripts/train_7xh200.sh --epochs 15        # override any CLI arg
#   NPROC=4 bash scripts/train_7xh200.sh            # fewer GPUs
set -euo pipefail

NPROC="${NPROC:-7}"

# NCCL tuning for NVLink-connected H200s
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5
export NCCL_P2P_LEVEL=NVL
export NCCL_ALGO=Ring
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

torchrun --nproc_per_node="$NPROC" \
    -m sentinellm.training.finetune_qwen \
    --no-packing \
    --epochs 10 \
    --lr 2.625e-5 \
    --batch-size 16 \
    --grad-accum 1 \
    --eval-steps 200 \
    --save-steps 200 \
    --lora-rank 128 \
    --lora-alpha 256 \
    --lora-dropout 0.1 \
    --early-stopping-patience 5 \
    --label-smoothing 0.1 \
    --dora \
    --deepspeed configs/ds_zero2.json \
    --logging-dir checkpoints/sentinellm-qwen-sft/logs \
    --run-eval \
    "$@"
