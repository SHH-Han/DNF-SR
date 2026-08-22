#!/usr/bin/env bash
# Super-resolve a folder of LQ images with the final DNFSR model (./ckpt/dnfsr),
# then compute metrics. Without GT_DIR only no-reference metrics are computed;
# with GT_DIR (same image count) full-reference metrics are added.
set -e
cd "$(dirname "$0")/.."

export HF_HUB_DISABLE_XET=1

INPUT="${INPUT:-./data/test_LR}"           # folder of LQ images
OUTPUT="${OUTPUT:-./outputs/eval}"
LORA="${LORA:-./ckpt/dnfsr}"
PROMPT="${PROMPT:-Make this image more realistic and detailed.}"
UPSCALE="${UPSCALE:-4}"
SEED="${SEED:-42}"
GT_DIR="${GT_DIR:-}"                        # optional; leave empty for no-reference only

GT_ARG=()
[ -n "$GT_DIR" ] && GT_ARG=(--gt_dir "$GT_DIR")

CUDA_VISIBLE_DEVICES=1 python eval_infer.py \
    --input_dir "$INPUT" \
    --output_dir "$OUTPUT" \
    --flux_path black-forest-labs/FLUX.1-Kontext-dev \
    --lora_path "$LORA" \
    --prompt "$PROMPT" \
    --upscale "$UPSCALE" \
    --seed "$SEED" \
    --mid_timestep 244 \
    --align_method adain \
    --output_csv "$OUTPUT/metrics.csv" \
    "${GT_ARG[@]}"
