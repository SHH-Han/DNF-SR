#!/usr/bin/env bash
# Inference with the final DNFSR model (./ckpt/dnfsr).
# Give it an image (or a directory), a prompt, and an upscale factor.
set -e
cd "$(dirname "$0")/.."

export HF_HUB_DISABLE_XET=1

INPUT="${INPUT:-./data/test_LR}"           # a single image, or a directory of images
OUTPUT="${OUTPUT:-./outputs/infer}"
LORA="${LORA:-./ckpt/dnfsr}"
PROMPT="${PROMPT:-Make this image more realistic and detailed.}"
UPSCALE="${UPSCALE:-4}"
SEED="${SEED:-42}"

CUDA_VISIBLE_DEVICES=0 python infer/infer_dual.py \
    --input_image "$INPUT" \
    --output_dir "$OUTPUT" \
    --flux_path black-forest-labs/FLUX.1-Kontext-dev \
    --lora_path "$LORA" \
    --upscale "$UPSCALE" \
    --seed "$SEED" \
    --mid_timestep 244 \
    --align_method adain \
    --prompt "$PROMPT"
