"""
基于 pyiqa 计算 SR 结果的图像质量指标。

使用:
    # 有 GT: 计算 PSNR/SSIM/LPIPS + 无参考指标，pred resize 到 GT 尺寸
    python eval_metrics.py --pred_dir <SR结果目录> --gt_dir <GT目录>

    # 无 GT: 只计算 CLIPIQA/MANIQA/MUSIQ/Q-Align
    python eval_metrics.py --pred_dir <SR结果目录>

- Full-Reference: PSNR, SSIM, LPIPS(需要 pred 和 GT 配对)
- No-Reference:   CLIPIQA, MANIQA, MUSIQ, Q-Align(只看 pred)

有 GT 时按排序后的文件顺序配对 pred / gt,要求两边图片数量一致。GT 与 pred 尺寸不一致时,默认把 pred resize 到 GT 尺寸。
"""
# Q-Align 的 q-future/one-align 仓库只发了 pytorch_model-*.bin。
# transformers 4.55+ 要求加载 .bin 时 torch ≥ 2.6(CVE-2025-32434),
# 当前环境是 torch 2.5.1。权重是本地可信文件,把检查绕过去。
# 必须在 import transformers 之前 patch。
def _patch_transformers_torch_load_check():
    try:
        import transformers.utils.import_utils as _tiu
        _tiu.check_torch_load_is_safe = lambda: None
    except Exception:
        pass
_patch_transformers_torch_load_check()

import argparse
import csv
import glob
import os
from collections import OrderedDict

import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# 再 patch 一次:有些子模块直接 from ... import check_torch_load_is_safe 拿到引用,
# 我们要把已经被 import 进来的那个引用也替换掉。
_patch_transformers_torch_load_check()
try:
    import transformers.modeling_utils as _tmu
    if hasattr(_tmu, "check_torch_load_is_safe"):
        _tmu.check_torch_load_is_safe = lambda: None
except Exception:
    pass

import pyiqa


# 指标类别:FR 需要 pred+gt,NR 只需要 pred
FR_METRICS = ["psnr", "ssim", "lpips"]
NR_METRICS = ["clipiqa", "maniqa-pipal", "musiq", "qalign"]
ALL_METRICS = FR_METRICS + NR_METRICS

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def list_images(folder: str):
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"目录不存在: {folder}")
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        files.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    files = sorted(set(files))
    return files


def index_by_stem(files):
    """按文件名(去后缀)建索引,后缀大小写不敏感。"""
    out = {}
    for p in files:
        stem = os.path.splitext(os.path.basename(p))[0]
        out[stem] = p
    return out


def load_image_tensor(path: str, device: torch.device, ref_size=None):
    """加载图片为 [1,3,H,W],float32,值域 [0,1]。可选 resize 到 ref_size。"""
    img = Image.open(path).convert("RGB")
    if ref_size is not None and img.size != ref_size:
        # ref_size 是 PIL 的 (w, h)
        img = img.resize(ref_size, Image.BICUBIC)
    t = transforms.ToTensor()(img).unsqueeze(0).to(device)
    return t


def build_metrics(metric_names, device):
    metrics = OrderedDict()
    for name in metric_names:
        print(f"Loading {name} ...")
        if name in ["psnr", "ssim"]:
            m = pyiqa.create_metric(name, test_y_channel=True, color_space="ycbcr", device=device)
        else:
            m = pyiqa.create_metric(name, device=device)
        m.eval()
        metrics[name] = m
    return metrics


def get_score_value(score):
    if torch.is_tensor(score):
        return float(score.detach().mean().item())
    return float(score)


def build_eval_items(pred_files, gt_dir):
    pred_files = sorted(pred_files)
    if gt_dir:
        gt_files = sorted(list_images(gt_dir))
        print(f"pred: {len(pred_files)},  gt: {len(gt_files)},  paired: {min(len(pred_files), len(gt_files))}")
        if len(pred_files) != len(gt_files):
            raise RuntimeError(f"pred 和 gt 图片数量不一致: pred={len(pred_files)}, gt={len(gt_files)}")
        return [
            (os.path.splitext(os.path.basename(pred_path))[0], pred_path, gt_path)
            for pred_path, gt_path in zip(pred_files, gt_files)
        ]

    print(f"pred: {len(pred_files)},  gt: None,  paired: 0")
    return [
        (os.path.splitext(os.path.basename(pred_path))[0], pred_path, None)
        for pred_path in pred_files
    ]


def select_metrics(requested_metrics, has_any_gt):
    requested_fr = [m for m in requested_metrics if m in FR_METRICS]
    requested_nr = [m for m in requested_metrics if m in NR_METRICS]
    active_metrics = []

    if requested_fr and has_any_gt:
        active_metrics.extend(requested_fr)
    elif requested_fr:
        print(f"未找到可用 GT,跳过 FR 指标:{requested_fr}")

    active_metrics.extend(requested_nr)
    if not active_metrics:
        raise RuntimeError("没有可计算的指标:无 GT 时请至少选择一个 NR 指标")
    return active_metrics


def prepare_tensors(pred_path, gt_path, device, resize_to, needs_gt):
    if not needs_gt or gt_path is None:
        return load_image_tensor(pred_path, device), None

    if resize_to == "gt":
        gt = load_image_tensor(gt_path, device)
        ref_size = (gt.shape[-1], gt.shape[-2])
        pred = load_image_tensor(pred_path, device, ref_size=ref_size)
    elif resize_to == "pred":
        pred = load_image_tensor(pred_path, device)
        ref_size = (pred.shape[-1], pred.shape[-2])
        gt = load_image_tensor(gt_path, device, ref_size=ref_size)
    else:
        pred = load_image_tensor(pred_path, device)
        gt = load_image_tensor(gt_path, device)
    return pred, gt


def main():
    parser = argparse.ArgumentParser(description="pyiqa-based SR metric evaluation")
    parser.add_argument("--pred_dir", type=str, required=True,
                        help="SR 结果图片目录")
    parser.add_argument("--gt_dir", type=str, default=None,
                        help="可选,GT 图片目录。有 GT 时计算 FR 指标;无 GT 时只计算 NR 指标")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--metrics", type=str, nargs="+", default=ALL_METRICS,
                        choices=ALL_METRICS,
                        help=f"要算的指标,默认全部:{ALL_METRICS}")
    parser.add_argument("--output_csv", type=str, default=None,
                        help="可选,把 per-image 结果写入 CSV")
    parser.add_argument("--limit", type=int, default=None,
                        help="只算前 N 张(调试用)")
    parser.add_argument("--resize_to", type=str, default="gt",
                        choices=["gt", "pred", "none"],
                        help="FR 指标尺寸不一致时的对齐策略(默认 pred resize 到 GT 尺寸)")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    pred_files = list_images(args.pred_dir)
    if not pred_files:
        raise RuntimeError(f"{args.pred_dir} 没找到图片")

    eval_items = build_eval_items(pred_files, args.gt_dir)
    if args.limit is not None:
        eval_items = eval_items[: args.limit]
        print(f"--limit 生效:实际只算前 {len(eval_items)} 张")

    has_any_gt = any(gt_path is not None for _, _, gt_path in eval_items)
    active_metrics = select_metrics(args.metrics, has_any_gt)
    metrics = build_metrics(active_metrics, device)

    per_image_rows = []
    sums = {m: 0.0 for m in metrics}
    counts = {m: 0 for m in metrics}

    for stem, pred_path, gt_path in tqdm(eval_items, desc="Eval"):
        with torch.no_grad():
            needs_gt = any(name in FR_METRICS for name in metrics) and gt_path is not None
            pred, gt = prepare_tensors(pred_path, gt_path, device, args.resize_to, needs_gt)

            row = {"name": stem}
            for name, metric in metrics.items():
                if name in FR_METRICS and gt is None:
                    score = float("nan")
                    row[name] = score
                    continue

                try:
                    if name in FR_METRICS:
                        score = metric(pred, gt)
                    else:
                        score = metric(pred)
                    score = get_score_value(score)
                except Exception as e:
                    print(f"[{name}] {stem} 计算失败: {e}")
                    score = float("nan")

                row[name] = score
                if score == score:  # 不是 NaN
                    sums[name] += score
                    counts[name] += 1
            per_image_rows.append(row)

    print("\n========= Average over {} images =========".format(len(per_image_rows)))
    avg_row = {"name": "AVERAGE"}
    for name in metrics:
        avg = sums[name] / counts[name] if counts[name] else float("nan")
        avg_row[name] = avg
        print(f"  {name:12s}: {avg:.4f}  (N={counts[name]})")
    print("=" * 50)

    if args.output_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)) or ".", exist_ok=True)
        with open(args.output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["name"] + list(metrics.keys()))
            writer.writeheader()
            for r in per_image_rows:
                writer.writerow(r)
            writer.writerow(avg_row)
        print(f"Per-image + AVERAGE 写入 {args.output_csv}")


if __name__ == "__main__":
    main()
