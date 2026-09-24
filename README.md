# DNF-SR

[![arXiv](https://img.shields.io/badge/arXiv-2609.15120-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2609.15120)

This is the official PyTorch implementation of **"DNF-SR: Dual-Input and Negative-Aware Feature Fine-Tuning for Real-World Image Super-Resolution"** (**CVPR 2026**).

Real-world image super-resolution built on **FLUX.1-Kontext-dev**, trained in two stages:

1. **Stage-1 (SFT)** — supervised LoRA fine-tuning with an L1 + DINOv3-perceptual (DISTS) + GAN objective. See `train/train_dual.py`.
2. **Stage-2 (RL)** — reward-weighted policy optimization on top of the SFT LoRA, using IQA rewards (CLIPIQA / MUSIQ / MANIQA as no-reference, LPIPS / DISTS as a light full-reference anchor) plus a discriminator anchor. See `train/train_dnf.py`.

Both stages train LoRA adapters on the FLUX transformer and the VAE encoder; the base FLUX weights stay frozen.

## Repository layout

```
configs/    training configs (dual SFT + dnf RL)
dataset/    paired-CSV dataset + RealESRGAN online degradation
dinov3_gan/ DINOv3 ConvNeXt DISTS loss + discriminator (training only)
train/      the two training entry points
infer/      inference pipeline (infer_dual.py)
eval_infer.py     super-resolve a folder + compute metrics (FR when GT is given, else NR only)
eval_metrics.py   standalone metric evaluation on an existing results folder
scripts/    ready-to-run shell wrappers
```

## Setup

```bash
pip install -r requirements.txt
```

Additional requirements:

- **FLUX.1-Kontext-dev** — the base model. Configs reference `black-forest-labs/FLUX.1-Kontext-dev`; it is downloaded from Hugging Face on first use (gated, requires `huggingface-cli login`). You may also set a local path via `flux_path` / `--flux_path`.
- **DINOv3 ConvNeXt-Large weights** — required for **training only**. Download and place under `dinov3_gan/dinov3_weights/` (see `dinov3_gan/dinov3_weights/README.md`).
- **pyiqa** metric weights (CLIPIQA/MUSIQ/MANIQA/LPIPS/Q-Align) are fetched automatically on first use by `pyiqa`.

## Checkpoints

Model weights are **not** bundled in this repository. The training scripts write LoRA
adapters to `./outputs/`; place a trained (or downloaded) checkpoint under `./ckpt/` to
run inference. A checkpoint directory contains `flux_adapter/` and
`vae_encoder_adapter/` LoRA weights, e.g.:

```
ckpt/dnfsr/flux_adapter/
ckpt/dnfsr/vae_encoder_adapter/
```

### Pre-trained checkpoints

Pre-trained DNF-SR checkpoints are available on Hugging Face Hub:

👉 **[hanshuhao/DNFSR](https://huggingface.co/hanshuhao/DNFSR)**

Download the `flux_adapter/` and `vae_encoder_adapter/` directories from the Hugging Face repo and place them under `./ckpt/dnfsr/` (or any directory of your choice, then point `lora_path` / `LORA` at it).

The Stage-2 RL run starts from a Stage-1 SFT checkpoint (`lora_path` in `configs/dnf_sr.yml`).

## Data

Training reads a CSV of **ground-truth (high-quality) images**; the low-quality input is generated on-the-fly via RealESRGAN degradation. The CSV needs two columns:

```csv
path,prompt
/abs/path/to/img_0001.png,a photo of a mountain landscape
/abs/path/to/img_0002.png,a close-up portrait of a cat
```

Point `dataset_txt_or_dir_paths` in the config at your CSV (default `./data/high_quality.csv`).

## Training

```bash
# Stage 1: SFT
bash scripts/train_dual.sh

# Stage 2: RL. Set lora_path in configs/dnf_sr.yml to your Stage-1 checkpoint first.
bash scripts/train_dnf.sh
```

Both scripts assume 8 GPUs; edit `CUDA_VISIBLE_DEVICES` / `--num_processes` for other setups. Outputs go to `./outputs/`.

To evaluate at every checkpoint during training, set `eval_enabled: True` in the config and point `eval_lr_dir` / `eval_hr_dir` at a paired LR/HR test set. `scripts/watch_checkpoints.sh <config> <output_dir>` polls an output directory and evaluates new checkpoints as they appear.

## Inference

```bash
# Uses ./ckpt/dnfsr and seed 42 by default. Override with INPUT / OUTPUT / LORA / PROMPT / UPSCALE / SEED.
INPUT=./data/test_LR OUTPUT=./outputs/infer UPSCALE=4 SEED=42 bash scripts/infer.sh

# Or call the script directly on a single image:
python3 infer/infer_dual.py --input demo/Canon_050_LR4.png --output_dir ./outputs/infer \
    --flux_path black-forest-labs/FLUX.1-Kontext-dev --lora_path ./ckpt/dual_sft/ \
    --prompt "A close-up, shallow-focus photograph highlights a bottle of pink Martini rosé wine against a blurred background of other liquor bottles on a shelf. Make this image more realistic and detailed." --upscale 4
```

You give it **one image (or a directory), one prompt, and one upscale factor**. Processing works at a native 1024 resolution:

- If the upscaled image's short side would be **below 1024**, the input is first enlarged so its short side hits 1024, processed in a single pass, then resized back down to the true target size (`original × upscale`).
- If the upscaled image is **exactly 1024×1024**, it is processed in one pass.
- If it is **larger than 1024**, it is split into overlapping 1024×1024 tiles that are processed and blended back together.

## Evaluation

End-to-end: super-resolve a folder of LQ images (same processing logic as inference), save the results, then compute metrics.

```bash
# No GT -> no-reference metrics only (CLIPIQA / MANIQA / MUSIQ / Q-Align)
INPUT=./data/test_LR OUTPUT=./outputs/eval UPSCALE=4 bash scripts/eval_infer.sh

# With GT -> also full-reference metrics (PSNR / SSIM / LPIPS)
INPUT=./data/test_LR GT_DIR=./data/test_HR OUTPUT=./outputs/eval UPSCALE=4 bash scripts/eval_infer.sh
```

Full-reference metrics are only added when `--gt_dir` is given **and** it holds the same number of images as the input folder; pred/GT are then paired by sorted filename order and compared at the GT resolution.

To score an already-generated results folder without re-running inference:

```bash
python eval_metrics.py --pred_dir <SR_dir> [--gt_dir <GT_dir>]
```

## Citation

If you find DNF-SR useful in your research, please cite:

```bibtex
@inproceedings{han2026dnf,
  title={DNF-SR: Dual-Input and Negative-Aware Feature Fine-Tuning for Real-World Image Super-Resolution},
  author={Han, Shuhao and Liao, Wenjie and Vance, Hayden and Dong, Hang and Zhang, Rui and Guo, Chun-Le and Li, Chongyi},
  booktitle={CVPR},
  pages={38176--38186},
  year={2026}
}
```

## Acknowledgements

- Base model: [FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)
- Perceptual/discriminator backbone: [DINOv3](https://github.com/facebookresearch/dinov3) (bundled under `dinov3_gan/facebookresearch_dinov3_main/`, subject to the DINOv3 License Agreement)
- Degradation pipeline adapted from [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
