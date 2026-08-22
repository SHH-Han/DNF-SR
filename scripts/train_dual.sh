#!/usr/bin/env bash
# Stage-1 SFT training (dual LoRA on FLUX.1-Kontext-dev).
set -e
cd "$(dirname "$0")/.."

export WANDB_DISABLED=true
export HF_HUB_DISABLE_XET=1

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch \
    --multi_gpu --num_processes=8 --num_machines=1 --main_process_port 29510 \
    train/train_dual.py --config ./configs/dual_sft.yml
