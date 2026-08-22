#!/usr/bin/env bash
# Stage-2 RL training (DiffusionNFT on top of the Stage-1 SFT LoRA).
set -e
cd "$(dirname "$0")/.."

CONFIG_PATH="${1:-./configs/dnf_sr.yml}"
MASTER_PORT="${MASTER_PORT:-29528}"

export WANDB_DISABLED=true
export HF_HUB_DISABLE_XET=1

GPU_LIST="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
GPU_COUNT=$(awk -F, '{print NF}' <<< "$GPU_LIST")
CUDA_VISIBLE_DEVICES="$GPU_LIST" torchrun \
    --standalone --nproc_per_node="$GPU_COUNT" --master_port="$MASTER_PORT" \
    train/train_dnf.py --config "$CONFIG_PATH"
