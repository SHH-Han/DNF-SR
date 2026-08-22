"""
End-to-end evaluation: run DNFSR super-resolution on a folder of LQ images
(same processing logic as infer/infer_dual.py), save the results, then compute
image-quality metrics.

    # No GT -> only no-reference metrics (CLIPIQA / MANIQA / MUSIQ / Q-Align)
    python eval_infer.py --input_dir <LQ_dir> --upscale 4 --output_dir <SR_dir> \
        --flux_path black-forest-labs/FLUX.1-Kontext-dev --lora_path ./ckpt/dnfsr

    # With GT -> also full-reference metrics (PSNR / SSIM / LPIPS)
    python eval_infer.py --input_dir <LQ_dir> --upscale 4 --output_dir <SR_dir> \
        --gt_dir <GT_dir> \
        --flux_path black-forest-labs/FLUX.1-Kontext-dev --lora_path ./ckpt/dnfsr

FR metrics require the GT folder to hold the same number of images as the LQ
folder; results are paired by sorted filename order. FR metrics compare the SR
output against GT at the GT resolution.
"""
import os
import csv
import argparse

import torch
from PIL import Image
from tqdm import tqdm

from infer.infer_dual import DualSRPipeline, list_images, DTYPE_MAP
from eval_metrics import (
    FR_METRICS, NR_METRICS, build_metrics, get_score_value, load_image_tensor,
)


def run_inference(pipe, input_dir, upscale, output_dir):
    """Super-resolve every image in input_dir, save to output_dir, return the
    sorted list of (lq_path, saved_pred_path)."""
    lq_files = list_images(input_dir)
    if not lq_files:
        raise RuntimeError(f"no images found in {input_dir}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"Running SR on {len(lq_files)} images, upscale={upscale}")

    pairs = []
    total_time = 0.0
    for lq_path in tqdm(lq_files, desc="SR"):
        output_pil, elapsed = pipe(Image.open(lq_path), upscale)
        total_time += elapsed
        pred_path = os.path.join(
            output_dir, os.path.splitext(os.path.basename(lq_path))[0] + ".png")
        output_pil.save(pred_path)
        pairs.append((lq_path, pred_path))
    print(f"Average inference time: {total_time / max(1, len(pairs))}s")
    return pairs


def build_eval_items(pred_pairs, gt_dir):
    """Attach a GT path to each (lq, pred) pair. GT is used only when it is
    present and holds the same number of images as the LQ/pred set."""
    pred_paths = [p for _, p in pred_pairs]
    if not gt_dir:
        print(f"pred: {len(pred_paths)},  gt: None -> no-reference metrics only")
        return [(p, None) for p in pred_paths]

    gt_files = sorted(list_images(gt_dir))
    if len(gt_files) != len(pred_paths):
        print(f"[warn] gt count ({len(gt_files)}) != pred count ({len(pred_paths)}); "
              f"skipping full-reference metrics")
        return [(p, None) for p in pred_paths]

    print(f"pred: {len(pred_paths)},  gt: {len(gt_files)} -> paired for full-reference metrics")
    return list(zip(sorted(pred_paths), gt_files))


def evaluate(eval_items, requested_metrics, device, output_csv=None):
    has_gt = any(gt is not None for _, gt in eval_items)
    active = [m for m in requested_metrics if m in NR_METRICS]
    if has_gt:
        active = [m for m in requested_metrics if m in FR_METRICS] + active
    metrics = build_metrics(active, device)

    rows = []
    sums = {m: 0.0 for m in metrics}
    counts = {m: 0 for m in metrics}

    for pred_path, gt_path in tqdm(eval_items, desc="Eval"):
        with torch.no_grad():
            row = {"name": os.path.splitext(os.path.basename(pred_path))[0]}
            gt = None
            if gt_path is not None and any(m in FR_METRICS for m in metrics):
                gt = load_image_tensor(gt_path, device)
                ref_size = (gt.shape[-1], gt.shape[-2])
                pred = load_image_tensor(pred_path, device, ref_size=ref_size)
            else:
                pred = load_image_tensor(pred_path, device)

            for name, metric in metrics.items():
                if name in FR_METRICS and gt is None:
                    row[name] = float("nan")
                    continue
                try:
                    score = get_score_value(metric(pred, gt) if name in FR_METRICS else metric(pred))
                except Exception as e:
                    print(f"[{name}] {row['name']} failed: {e}")
                    score = float("nan")
                row[name] = score
                if score == score:  # not NaN
                    sums[name] += score
                    counts[name] += 1
            rows.append(row)

    print(f"\n========= Average over {len(rows)} images =========")
    avg_row = {"name": "AVERAGE"}
    for name in metrics:
        avg = sums[name] / counts[name] if counts[name] else float("nan")
        avg_row[name] = avg
        print(f"  {name:12s}: {avg:.4f}  (N={counts[name]})")
    print("=" * 50)

    if output_csv:
        os.makedirs(os.path.dirname(os.path.abspath(output_csv)) or ".", exist_ok=True)
        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["name"] + list(metrics.keys()))
            writer.writeheader()
            writer.writerows(rows)
            writer.writerow(avg_row)
        print(f"Per-image + AVERAGE written to {output_csv}")


def main():
    parser = argparse.ArgumentParser(description="DNFSR super-resolution + metric evaluation")
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Folder of LQ images to super-resolve")
    parser.add_argument("--upscale", type=int, default=4, help="Upscaling factor")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Folder to write the SR results")
    parser.add_argument("--gt_dir", type=str, default=None,
                        help="Optional GT folder. If given (and same image count as input), "
                             "full-reference metrics are computed; otherwise only no-reference.")

    parser.add_argument("--flux_path", type=str, required=True,
                        help="Path to FLUX.1-Kontext-dev (or HuggingFace repo id)")
    parser.add_argument("--lora_path", type=str, required=True,
                        help="LoRA checkpoint folder (contains flux_adapter/ and vae_encoder_adapter/)")
    parser.add_argument("--prompt", type=str, default="Make this image more realistic and detailed.",
                        help="Text prompt used for every image")
    parser.add_argument("--process_size", type=int, default=1024,
                        help="Per-tile processing resolution (default: 1024, the training resolution)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for VAE latent sampling and diffusion noise")
    parser.add_argument("--align_method", type=str, default="adain",
                        choices=["wavelet", "adain", "nofix"], help="Color alignment method")
    parser.add_argument("--guidance_scale", type=float, default=1.0, help="Guidance scale")
    parser.add_argument("--mid_timestep", type=int, default=244,
                        help="Mid timestep, must match the training-time setting")

    parser.add_argument("--device", type=str, default="cuda:0", help="Inference/eval device")
    parser.add_argument("--weight_dtype", type=str, default="bf16",
                        choices=["fp32", "fp16", "bf16"], help="Weight data type")
    parser.add_argument("--metrics", type=str, nargs="+", default=FR_METRICS + NR_METRICS,
                        choices=FR_METRICS + NR_METRICS,
                        help=f"Metrics to compute (default: all). FR: {FR_METRICS}, NR: {NR_METRICS}")
    parser.add_argument("--output_csv", type=str, default=None,
                        help="Optional path to write per-image results as CSV")
    args = parser.parse_args()

    weight_dtype = DTYPE_MAP[args.weight_dtype]
    pipe = DualSRPipeline(
        args.flux_path, args.lora_path, args.prompt,
        device=args.device, weight_dtype=weight_dtype,
        guidance_scale=args.guidance_scale, mid_timestep=args.mid_timestep,
        seed=args.seed, process_size=args.process_size, align_method=args.align_method)

    pred_pairs = run_inference(pipe, args.input_dir, args.upscale, args.output_dir)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    eval_items = build_eval_items(pred_pairs, args.gt_dir)
    evaluate(eval_items, args.metrics, device, output_csv=args.output_csv)


if __name__ == "__main__":
    main()
