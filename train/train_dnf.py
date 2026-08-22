#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
import datetime
import random
import sys
if sys.version_info < (3, 8):
    import importlib_metadata
else:
    import importlib.metadata as importlib_metadata
old_metadata = importlib_metadata.metadata

def new_metadata(name):
    if name == 'wandb':
        name =  'byted-wandb'
    return old_metadata(name)

importlib_metadata.metadata = new_metadata

import sys
import argparse
import csv
import glob
import logging
import math
import os
from pathlib import Path
from typing import Callable
from omegaconf import OmegaConf
import torch
import transformers
import pyiqa
from PIL import Image
from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import (
    ProjectConfiguration,
    set_seed,
)
from tqdm.auto import tqdm
from torchvision import transforms
import torchvision.transforms.functional as TF
from torchvision.utils import save_image
import diffusers
from diffusers import (
    AutoencoderKL, FluxPipeline, FluxTransformer2DModel
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    free_memory,
)
from diffusers.utils.torch_utils import is_compiled_module
import torch.nn.functional as F
import warnings
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
from dataset.my_dataset import PairedCSVDataset
from diffusers.utils.import_utils import is_xformers_available
from peft import LoraConfig, PeftModel
import copy
# wandb is optional; harness usually sets WANDB_DISABLED=true. If it's not installed
# at all we fall back to a no-op stub so wandb.init/log calls are safe.
if os.environ.get("WANDB_DISABLED", "").lower() in ("1", "true", "yes"):
    class _WandbStub:
        def init(self, *args, **kwargs):
            return None
        def log(self, *args, **kwargs):
            return None
    wandb = _WandbStub()
else:
    try:
        import wandb
    except ImportError:
        class _WandbStub:
            def init(self, *args, **kwargs):
                return None
            def log(self, *args, **kwargs):
                return None
        wandb = _WandbStub()
warnings.filterwarnings("ignore")

logger = get_logger(__name__)

# Probability of dropping the per-sample CSV caption and falling back to fixed_prompt.
PROMPT_DROPOUT_PROB = 0.5


def _prepare_latent_image_ids(height, width, device, dtype):
    latent_image_ids = torch.zeros(height, width, 3)
    latent_image_ids[..., 1] = latent_image_ids[..., 1] + torch.arange(height)[:, None]
    latent_image_ids[..., 2] = latent_image_ids[..., 2] + torch.arange(width)[None, :]

    latent_image_id_height, latent_image_id_width, latent_image_id_channels = latent_image_ids.shape

    latent_image_ids = latent_image_ids.reshape(
        latent_image_id_height * latent_image_id_width, latent_image_id_channels
    )

    return latent_image_ids.to(device=device, dtype=dtype)

def encode_images(pixels: torch.Tensor, vae: torch.nn.Module, weight_dtype):
    pixel_latents = vae.encode(pixels.to(vae.dtype)).latent_dist.mode()
    pixel_latents = (pixel_latents - vae.config.shift_factor) * vae.config.scaling_factor
    return pixel_latents.to(weight_dtype)


@torch.no_grad()
def encode_images_mode(pixels: torch.Tensor, vae: torch.nn.Module, weight_dtype):
    pixel_latents = vae.encode(pixels.to(vae.dtype)).latent_dist.mode()
    pixel_latents = (pixel_latents - vae.config.shift_factor) * vae.config.scaling_factor
    return pixel_latents.to(weight_dtype)


def return_decay(step: int, decay_type: int) -> float:
    if decay_type == 0:
        return 0.0
    if decay_type == 1:
        return min(max(step, 0) * 0.001, 0.5)
    if decay_type == 2:
        return min(max(step - 75, 0) * 0.0075, 0.999)
    raise ValueError(f"Unsupported old_adapter_decay_type: {decay_type}")


def adapter_name_in_param(name: str, adapter_name: str) -> bool:
    return f".{adapter_name}." in name or name.endswith(f".{adapter_name}")


def adapter_params(transformer: torch.nn.Module, adapter_name: str):
    return {
        name: param
        for name, param in transformer.named_parameters()
        if "lora" in name.lower() and adapter_name_in_param(name, adapter_name)
    }


def paired_adapter_params(transformer: torch.nn.Module, src="flux_adapter", dst="old_flux_adapter"):
    src_params = adapter_params(transformer, src)
    dst_params = adapter_params(transformer, dst)
    pairs = []
    for src_name, src_param in src_params.items():
        dst_name = src_name.replace(f".{src}.", f".{dst}.")
        if dst_name not in dst_params:
            raise RuntimeError(f"Missing {dst} LoRA parameter for {src_name}")
        pairs.append((src_param, dst_params[dst_name]))
    if not pairs:
        raise RuntimeError(f"No paired LoRA parameters found for {src}->{dst}")
    return pairs


@torch.no_grad()
def copy_adapter_weights(transformer: torch.nn.Module, src="flux_adapter", dst="old_flux_adapter"):
    for src_param, dst_param in paired_adapter_params(transformer, src, dst):
        dst_param.data.copy_(src_param.detach().data)


@torch.no_grad()
def update_old_adapter(transformer: torch.nn.Module, step: int, decay_type: int,
                       src="flux_adapter", dst="old_flux_adapter") -> float:
    decay = return_decay(step, decay_type)
    for src_param, dst_param in paired_adapter_params(transformer, src, dst):
        dst_param.data.copy_(
            dst_param.detach().data * decay + src_param.detach().data * (1.0 - decay)
        )
    return decay


def set_trainable_adapter(transformer: torch.nn.Module, adapter_name="flux_adapter"):
    params = []
    for name, param in transformer.named_parameters():
        trainable = "lora" in name.lower() and adapter_name_in_param(name, adapter_name)
        param.requires_grad_(trainable)
        if trainable:
            params.append(param)
    if not params:
        raise RuntimeError(f"No trainable LoRA parameters found for adapter {adapter_name}")
    return params


def apply_adv_mode(advantage: torch.Tensor, adv_clip: float, adv_mode: str):
    clipped = advantage.detach().clamp(-adv_clip, adv_clip)
    if adv_mode == "positive_only":
        return clipped.clamp(0, adv_clip)
    if adv_mode == "negative_only":
        return clipped.clamp(-adv_clip, 0)
    if adv_mode == "one_only":
        return torch.where(clipped > 0, torch.ones_like(clipped), torch.zeros_like(clipped))
    if adv_mode == "binary":
        return torch.sign(clipped)
    if adv_mode == "all":
        return clipped
    raise ValueError(f"Unsupported adv_mode: {adv_mode}")


def gaussian_cdf(x: torch.Tensor):
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def normalize_reward_matrix(scores: torch.Tensor, eps: float, clip: float) -> torch.Tensor:
    mean = scores.mean(dim=1, keepdim=True)
    std = scores.std(dim=1, unbiased=False, keepdim=True)
    normalized = (scores - mean) / std.clamp_min(eps)
    return normalized.clamp(-clip, clip)


def sample_nft_sigmas(batch_size: int, args, schedule, device, dtype):
    sampling_type = str(args.timestep_sampling_type)
    if sampling_type == "logit_normal":
        normal = torch.randn(batch_size, device=device, dtype=torch.float32)
        normal = normal * float(args.timestep_sampling_std) + float(args.timestep_sampling_mean)
        sample_positions = normal.sigmoid()
    elif sampling_type == "uniform":
        sample_positions = torch.rand(batch_size, device=device, dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported timestep_sampling_type: {sampling_type}")
    indices = (sample_positions * len(schedule)).long().clamp(max=len(schedule) - 1)
    return schedule.to(device=device, dtype=dtype)[indices]


def _pack_latents(latents, batch_size, num_channels_latents, height, width):
    latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    latents = latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)

    return latents

def _unpack_latents(latents, height, width, vae_scale_factor):
    batch_size, _, channels = latents.shape

    height = 2 * (int(height) // (vae_scale_factor * 2))
    width = 2 * (int(width) // (vae_scale_factor * 2))

    latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)

    latents = latents.reshape(batch_size, channels // (2 * 2), height, width)

    return latents

def time_shift(mu: float, sigma: float, t: torch.Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)

def get_lin_function(
    x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15
) -> Callable[[float], float]:
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b

def get_schedule(
    num_steps: int,
    image_seq_len: int,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
    shift: bool = True,
) -> list[float]:
    timesteps = torch.linspace(1, 0, num_steps + 1)

    if shift:
        mu = get_lin_function(y1=base_shift, y2=max_shift)(image_seq_len)
        timesteps = time_shift(mu, 1.0, timesteps)

    return timesteps.tolist()

def get_flux_setting_timesteps(n=999):
    return get_schedule(
        n,
        (1024 // 8) * (1024 // 8) // 4,
        shift=True,
    )

def set_vae_encoder_lora(vae_encoder, rank):
    target_modules = [
        "conv1",
        "conv2",
        "conv_in",
        "conv_shortcut",
        "conv",
        "conv_out",
        "to_k",
        "to_q",
        "to_v",
        "to_out.0"
    ]
    vae_encoder_lora_config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        target_modules=target_modules,
        init_lora_weights="gaussian",
    )
    vae_encoder = PeftModel(vae_encoder, vae_encoder_lora_config, adapter_name="vae_encoder_adapter")
    vae_encoder.print_trainable_parameters()
    return vae_encoder

def set_flux_transformer_lora(flux_transformer, rank):
    target_modules = [
        "x_embedder",
        "attn.to_k",
        "attn.to_q",
        "attn.to_v",
        "attn.to_out.0",
        "attn.add_k_proj",
        "attn.add_q_proj",
        "attn.add_v_proj",
        "attn.to_add_out",
        "ff.net.0.proj",
        "ff.net.2",
        "ff_context.net.0.proj",
        "ff_context.net.2",
    ]
    transformer_lora_config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        target_modules=target_modules,
        init_lora_weights="gaussian",
    )
    flux_transformer = PeftModel(flux_transformer, transformer_lora_config, adapter_name="flux_adapter")
    flux_transformer.print_trainable_parameters()
    return flux_transformer


def _list_eval_images(folder):
    if folder is None or not os.path.isdir(folder):
        return []
    files = []
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        files.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    return sorted(set(files))


def _index_by_stem(files):
    out = {}
    for p in files:
        out[os.path.splitext(os.path.basename(p))[0]] = p
    return out


def _patch_transformers_torch_load_check():
    # eval_metrics.py applies the same patch — qalign weights are loaded as .bin
    # and transformers 4.55+ refuses without it on torch < 2.6.
    try:
        import transformers.utils.import_utils as _tiu
        _tiu.check_torch_load_is_safe = lambda: None
    except Exception:
        pass
    try:
        import transformers.modeling_utils as _tmu
        if hasattr(_tmu, "check_torch_load_is_safe"):
            _tmu.check_torch_load_is_safe = lambda: None
    except Exception:
        pass


def _build_eval_metric(name, device):
    _patch_transformers_torch_load_check()
    if name in ("psnr", "ssim"):
        metric = pyiqa.create_metric(
            name, test_y_channel=True, color_space="ycbcr", device=device
        )
    else:
        metric = pyiqa.create_metric(name, device=device)
    metric.eval()
    metric.requires_grad_(False)
    return metric


def validate_stage2_config(args):
    k = int(args.sample_batch_size)
    if k < 2:
        raise ValueError("sample_batch_size (rollout K) must be >= 2")
    if float(args.lambda_L1) != 2.0:
        raise ValueError("lambda_L1 must remain exactly 2 for DiffusionNFT Stage-2")
    if float(args.nft_beta) <= 0:
        raise ValueError("nft_beta must be > 0")
    if float(args.kl_beta) < 0:
        raise ValueError("kl_beta must be >= 0")
    if float(args.advantage_clip) <= 0:
        raise ValueError("advantage_clip must be > 0")
    if float(getattr(args, "cdf_temperature", args.advantage_clip)) <= 0:
        raise ValueError("cdf_temperature must be > 0")
    if str(args.adv_mode) not in {"positive_only", "negative_only", "one_only", "binary", "all"}:
        raise ValueError(f"Unsupported adv_mode: {args.adv_mode}")
    if float(args.reward_std_eps) <= 0 or float(args.reward_zscore_clip) <= 0:
        raise ValueError("reward_std_eps and reward_zscore_clip must be > 0")
    if float(args.adaptive_loss_eps) <= 0:
        raise ValueError("adaptive_loss_eps must be > 0")
    if int(args.old_adapter_decay_type) not in {0, 1, 2}:
        raise ValueError("old_adapter_decay_type must be one of 0, 1, 2")
    if int(args.loss_micro_batch_size) <= 0:
        raise ValueError("loss_micro_batch_size must be > 0")
    if str(args.timestep_sampling_type) not in {"logit_normal", "uniform"}:
        raise ValueError("timestep_sampling_type must be logit_normal or uniform")
    if str(args.timestep_sampling_type) == "logit_normal" and float(args.timestep_sampling_std) <= 0:
        raise ValueError("timestep_sampling_std must be > 0 for logit_normal")
    if str(args.anchor_mode) not in {"full", "disc", "none"}:
        raise ValueError("anchor_mode must be full, disc, or none")
    if not 0 <= int(args.mid_timestep) < 999:
        raise ValueError("mid_timestep must be in [0, 998]")
    reward_weights = [
        float(args.reward_w_clipiqa),
        float(args.reward_w_musiq),
        float(args.reward_w_maniqa_pipal),
        float(args.reward_w_lpips),
        float(args.reward_w_dists),
    ]
    if any(weight < 0 for weight in reward_weights) or sum(reward_weights) <= 0:
        raise ValueError("reward weights must be non-negative with at least one positive weight")


def parse_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--config",
        type=str,
        default="./configs/dnf_sr.yml",
        help="path to config",
    )
    args = parser.parse_args()

    return args.config


def _resolve_local_model_path(model_path):
    if os.path.isdir(model_path):
        return model_path
    if "/" not in model_path:
        return model_path
    cache_root = os.getenv(
        "HF_HUB_CACHE",
        os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"),
    )
    repo_cache = os.path.join(
        cache_root,
        "models--" + model_path.replace("/", "--"),
    )
    refs_main = os.path.join(repo_cache, "refs", "main")
    if os.path.isfile(refs_main):
        with open(refs_main, "r", encoding="utf-8") as handle:
            snapshot = handle.read().strip()
        snapshot_path = os.path.join(repo_cache, "snapshots", snapshot)
        if os.path.isdir(snapshot_path):
            return snapshot_path
    return model_path


def main():
    args = OmegaConf.load(parse_args())
    args.flux_path = _resolve_local_model_path(args.flux_path)
    validate_stage2_config(args)
    use_kl = float(args.kl_beta) > 0
    use_anchor = float(args.lambda_sft) > 0 and str(args.anchor_mode) != "none"
    use_full_anchor = use_anchor and str(args.anchor_mode) == "full"
    use_discriminator = use_anchor and str(args.anchor_mode) in {"full", "disc"}
    use_lpips_reward = float(args.reward_w_lpips) > 0
    use_dists_reward = float(args.reward_w_dists) > 0
    logging_dir = Path(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(
        project_dir=args.output_dir, logging_dir=logging_dir
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        project_config=accelerator_project_config,
    )

    # Disable AMP for MPS.
    if torch.backends.mps.is_available():
        accelerator.native_amp = False

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
            OmegaConf.save(args, os.path.join(args.output_dir, "cfg.yml"))
        track_name = 'NFTSR'
        time_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        wandb.init(project=track_name, name=args.model+time_str)



    # For mixed precision training we cast all non-trainable weights (vae, non-lora text_encoder and non-lora transformer) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Text-encoding pipeline kept resident so we can encode per-sample CSV captions
    # during training. The fixed prompt embeddings are cached up-front and reused
    # whenever the CSV caption is dropped.
    text_encoding_pipeline = FluxPipeline.from_pretrained(
        args.flux_path,
        transformer=None,
        vae=None,
        torch_dtype=weight_dtype,
        local_files_only=True,
    )
    text_encoding_pipeline = text_encoding_pipeline.to(accelerator.device)
    if text_encoding_pipeline.text_encoder is not None:
        text_encoding_pipeline.text_encoder.requires_grad_(False)
        text_encoding_pipeline.text_encoder.eval()
    if text_encoding_pipeline.text_encoder_2 is not None:
        text_encoding_pipeline.text_encoder_2.requires_grad_(False)
        text_encoding_pipeline.text_encoder_2.eval()

    with torch.no_grad():
        fixed_prompt_embeds, fixed_pooled_prompt_embeds, fixed_text_ids = text_encoding_pipeline.encode_prompt(
            args.fixed_prompt, prompt_2=None
        )
    free_memory()

    # Eval prompt encoded once and reused for every checkpoint eval.
    eval_enabled = bool(getattr(args, "eval_enabled", False)) and getattr(args, "eval_lr_dir", None)
    eval_prompt_embeds = eval_pooled_prompt_embeds = eval_text_ids = None
    if eval_enabled:
        eval_prompt_text = getattr(args, "eval_prompt", None) or args.fixed_prompt or ""
        with torch.no_grad():
            eval_prompt_embeds, eval_pooled_prompt_embeds, eval_text_ids = text_encoding_pipeline.encode_prompt(
                eval_prompt_text, prompt_2=None
            )

    @torch.no_grad()
    def encode_prompts(prompts):
        prompt_embeds, pooled_prompt_embeds, text_ids = text_encoding_pipeline.encode_prompt(
            prompts, prompt_2=None
        )
        return prompt_embeds, pooled_prompt_embeds, text_ids

    # mid-timestep
    flux_timesteps = get_flux_setting_timesteps()
    sigma_t = flux_timesteps[-(args.mid_timestep + 1)]
    logger.info(f"Current {args.model} mid-timestep = {args.mid_timestep}")

    # fixed vae
    fixed_vae = AutoencoderKL.from_pretrained(
        args.flux_path,
        subfolder="vae",
        local_files_only=True,
    )
    fixed_vae.requires_grad_(False)
    fixed_vae.eval()

    # lora_vae
    lora_vae = copy.deepcopy(fixed_vae)
    lora_vae.requires_grad_(False)
    del lora_vae.decoder
    free_memory()

    clipiqa = pyiqa.create_metric("clipiqa", device=accelerator.device)
    musiq = pyiqa.create_metric("musiq", device=accelerator.device)
    maniqa = pyiqa.create_metric("maniqa-pipal", device=accelerator.device)
    lpips = pyiqa.create_metric("lpips", device=accelerator.device) if use_lpips_reward else None
    dists = pyiqa.create_metric("dists", device=accelerator.device) if use_dists_reward else None
    for metric in (clipiqa, musiq, maniqa, lpips, dists):
        if metric is not None:
            metric.eval()
            metric.requires_grad_(False)

    if args.lora_path is None:
        raise ValueError("DiffusionNFT Stage-2 requires lora_path with Stage-1 adapters")

    flux_transformer = FluxTransformer2DModel.from_pretrained(
        args.flux_path,
        subfolder="transformer",
        torch_dtype=weight_dtype,
        local_files_only=True,
    )
    flux_transformer.requires_grad_(False)
    transformer_adapter_path = os.path.join(args.lora_path, "flux_adapter")
    flux_transformer = PeftModel.from_pretrained(
        flux_transformer,
        transformer_adapter_path,
        adapter_name="flux_adapter",
        is_trainable=True,
    )
    flux_transformer.load_adapter(
        transformer_adapter_path,
        adapter_name="old_flux_adapter",
        is_trainable=False,
    )
    flux_transformer.load_adapter(
        transformer_adapter_path,
        adapter_name="sft_adapter",
        is_trainable=False,
    )
    copy_adapter_weights(flux_transformer)
    current_adapter_params = set_trainable_adapter(flux_transformer, "flux_adapter")
    flux_transformer.set_adapter("flux_adapter")

    lora_vae.encoder = PeftModel.from_pretrained(
        lora_vae.encoder,
        os.path.join(args.lora_path, "vae_encoder_adapter"),
        adapter_name="vae_encoder_adapter",
        is_trainable=False,
    )
    lora_vae.encoder.requires_grad_(False)
    flux_transformer.train()

    # xformers
    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            flux_transformer.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError(
                "xformers is not available, please install it by running `pip install xformers`"
            )

    from dinov3_gan.dinov3_convnext_dists import DINOv3ConvNeXtDISTS
    net_dv3d = DINOv3ConvNeXtDISTS(dinov3_convnext_size=args.dinov3_convnext_size)
    net_dv3d.requires_grad_(False)
    net_dv3d.eval()

    net_disc = None
    if use_discriminator:
        from dinov3_gan.dinov3_convnext_disc import Dinov3ConvNeXtDiscriminator
        net_disc = Dinov3ConvNeXtDiscriminator(
            dinov3_convnext_size=args.dinov3_convnext_size,
            resolution=args.resolution,
        )

    fixed_vae.to(device=accelerator.device)
    lora_vae.to(device=accelerator.device)
    flux_transformer.to(device=accelerator.device)
    if net_dv3d is not None:
        net_dv3d.to(device=accelerator.device)
    if net_disc is not None:
        net_disc.to(device=accelerator.device)

    if args.gradient_checkpointing:
        flux_transformer.enable_gradient_checkpointing()

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    logger.info(
        f"Total vae_encoder training parameters: {sum(p.numel() for p in lora_vae.parameters() if p.requires_grad) / 1000000} M"
    )
    logger.info(
        f"Total flux_transformer training parameters: {sum(p.numel() for p in current_adapter_params) / 1000000} M"
    )
    if net_disc is not None:
        logger.info(
            f"Total disc training parameters: {sum(p.numel() for p in net_disc.parameters() if p.requires_grad) / 1000000} M"
        )
    sr_opt = current_adapter_params
    trainable_param_ids = {id(p) for p in flux_transformer.parameters() if p.requires_grad}
    optimizer_param_ids = {id(p) for p in sr_opt}
    if optimizer_param_ids != trainable_param_ids:
        raise RuntimeError("optimizer_sr parameters must exactly match current flux_adapter parameters")
    for frozen_adapter_name in ("old_flux_adapter", "sft_adapter"):
        if adapter_params(flux_transformer, frozen_adapter_name) and any(
            p.requires_grad for p in adapter_params(flux_transformer, frozen_adapter_name).values()
        ):
            raise RuntimeError(f"{frozen_adapter_name} must remain frozen")
    disc_opt = (
        list(filter(lambda p: p.requires_grad, net_disc.parameters()))
        if net_disc is not None
        else None
    )

    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
            )

        optimizer_class = bnb.optim.AdamW8bit
    else:
        optimizer_class = torch.optim.AdamW

    optimizer_sr = optimizer_class(
        sr_opt,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )
    optimizer_param_ids = {
        id(param) for group in optimizer_sr.param_groups for param in group["params"]
    }
    current_param_ids = {
        id(param) for param in adapter_params(flux_transformer, "flux_adapter").values()
    }
    if optimizer_param_ids != current_param_ids:
        raise RuntimeError("optimizer_sr must contain exactly the current flux_adapter parameters")

    optimizer_disc = None
    lr_scheduler_disc = None
    if net_disc is not None:
        disc_lr = float(getattr(args, "disc_learning_rate", args.learning_rate))
        optimizer_disc = optimizer_class(
            disc_opt,
            lr=disc_lr,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
        )
        logger.info(f"generator lr={args.learning_rate}, discriminator lr={disc_lr}")
    else:
        logger.info(f"generator lr={args.learning_rate}, discriminator disabled")

    train_dataset = PairedCSVDataset(args.dataset_txt_or_dir_paths, args.resolution)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.dataloader_num_workers,
    )

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps
    )
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler_sr = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer_sr,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    if optimizer_disc is not None:
        lr_scheduler_disc = get_scheduler(
            args.lr_scheduler,
            optimizer=optimizer_disc,
            num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
            num_training_steps=args.max_train_steps * accelerator.num_processes,
            num_cycles=args.lr_num_cycles,
            power=args.lr_power,
        )

    if net_disc is not None:
        (
            flux_transformer,
            net_disc,
            optimizer_sr,
            optimizer_disc,
            train_dataloader,
            lr_scheduler_sr,
            lr_scheduler_disc,
        ) = accelerator.prepare(
            flux_transformer,
            net_disc,
            optimizer_sr,
            optimizer_disc,
            train_dataloader,
            lr_scheduler_sr,
            lr_scheduler_disc,
        )
    else:
        (
            flux_transformer,
            optimizer_sr,
            train_dataloader,
            lr_scheduler_sr,
        ) = accelerator.prepare(
            flux_transformer,
            optimizer_sr,
            train_dataloader,
            lr_scheduler_sr,
        )

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps
    )
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # Train!
    total_batch_size = (
        args.train_batch_size
        * accelerator.num_processes
        * args.gradient_accumulation_steps
    )

    logger.info(f"***** Start training {args.model} *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(
        f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}"
    )
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the mos recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            # accelerator.print(f"Resuming from checkpoint {path}")
            # accelerator.load_state(os.path.join(args.output_dir, path))
            # global_step = int(path.split("-")[1])

            # initial_global_step = global_step
            # first_epoch = global_step // num_update_steps_per_epoch
            # TODO
            pass
    else:
        initial_global_step = 0

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    # latent image ids for RoPE.
    latent_image_ids = _prepare_latent_image_ids(
        (args.resolution // 8) // 2,
        (args.resolution // 8) // 2,
        accelerator.device,
        weight_dtype,
    )
    vae_scale_factor = 2 ** (len(fixed_vae.config.block_out_channels) - 1)

    # Eval helpers
    eval_pairs = []
    eval_latent_image_ids = latent_image_ids
    if eval_enabled:
        eval_lr_files = _list_eval_images(args.eval_lr_dir)
        eval_hr_files = _list_eval_images(getattr(args, "eval_hr_dir", None))
        hr_idx = _index_by_stem(eval_hr_files)
        for lr_p in eval_lr_files:
            stem = os.path.splitext(os.path.basename(lr_p))[0]
            hr_p = hr_idx.get(stem, None)
            eval_pairs.append((stem, lr_p, hr_p))
        if getattr(args, "eval_max_images", None):
            eval_pairs = eval_pairs[: int(args.eval_max_images)]
        eval_process_size = int(getattr(args, "eval_process_size", args.resolution))
        if eval_process_size != args.resolution:
            eval_latent_image_ids = _prepare_latent_image_ids(
                (eval_process_size // 8) // 2,
                (eval_process_size // 8) // 2,
                accelerator.device,
                weight_dtype,
            )
        if accelerator.is_main_process:
            logger.info(f"[Eval] {len(eval_pairs)} LR images, GT matched: "
                        f"{sum(1 for _, _, h in eval_pairs if h)}; "
                        f"process_size={eval_process_size}, upscale={getattr(args, 'eval_upscale', 8)}")

    # Holders so the inner closures can read whichever embeddings the current
    # batch is using (per-sample-encoded vs cached fixed-prompt).
    current_prompt_embeds = [None]
    current_pooled_prompt_embeds = [None]
    current_text_ids = [None]

    def flux_velocity(xt, cond, sigmas, adapter_name="flux_adapter"):
        bsz, channels, latent_h, latent_w = xt.shape
        packed_xt = _pack_latents(xt, bsz, channels, latent_h, latent_w)
        packed_cond = _pack_latents(cond, bsz, channels, latent_h, latent_w)
        dual_latents = torch.cat([packed_xt, packed_cond], dim=1)
        cond_image_ids = latent_image_ids.clone()
        cond_image_ids[..., 0] = 1
        dual_image_ids = torch.cat([latent_image_ids, cond_image_ids], dim=0)
        guidance = torch.ones((bsz,), device=xt.device, dtype=weight_dtype)
        ops_transformer = unwrap_model(flux_transformer)

        def restore_current_adapter():
            ops_transformer.set_adapter("flux_adapter")
            set_trainable_adapter(ops_transformer, "flux_adapter")

        def forward_transformer():
            return flux_transformer(
                hidden_states=dual_latents,
                timestep=sigmas.reshape(-1),
                guidance=guidance,
                pooled_projections=current_pooled_prompt_embeds[0],
                encoder_hidden_states=current_prompt_embeds[0],
                txt_ids=current_text_ids[0],
                img_ids=dual_image_ids,
                return_dict=False,
            )[0]

        if adapter_name == "base":
            if hasattr(ops_transformer, "disable_adapter"):
                try:
                    with ops_transformer.disable_adapter():
                        prediction = forward_transformer()
                finally:
                    restore_current_adapter()
            elif hasattr(ops_transformer, "disable_adapters") and hasattr(ops_transformer, "enable_adapters"):
                ops_transformer.disable_adapters()
                try:
                    prediction = forward_transformer()
                finally:
                    ops_transformer.enable_adapters()
                    restore_current_adapter()
            else:
                raise RuntimeError("Base prediction requires PEFT adapter disable support")
        else:
            ops_transformer.set_adapter(adapter_name)
            try:
                prediction = forward_transformer()
            finally:
                restore_current_adapter()

        prediction = prediction[:, :packed_xt.shape[1]]
        return _unpack_latents(
            prediction,
            height=latent_h * vae_scale_factor,
            width=latent_w * vae_scale_factor,
            vae_scale_factor=vae_scale_factor,
        )

    def decode_scaled_latents(scaled_latents):
        vae_latents = scaled_latents / fixed_vae.config.scaling_factor + fixed_vae.config.shift_factor
        return fixed_vae.decode(vae_latents.to(fixed_vae.dtype), return_dict=False)[0]

    def one_mid_timestep_pred(lq_latent_noise, lq_latent=None, return_dict=False,
                              adapter_name="flux_adapter"):
        if lq_latent is None:
            raise ValueError("FLUX dual-image prediction requires conditioning latents")
        sigmas = torch.full(
            (lq_latent_noise.shape[0],), sigma_t, device=lq_latent_noise.device, dtype=weight_dtype
        )
        model_pred = flux_velocity(lq_latent_noise, lq_latent, sigmas, adapter_name)
        scaled_x0 = lq_latent_noise - sigmas[:, None, None, None] * model_pred
        pred_img = decode_scaled_latents(scaled_x0)
        if return_dict:
            return {"latents": scaled_x0, "img": pred_img, "velocity": model_pred}
        return pred_img

    @torch.no_grad()
    def _eval_one_image(input_pil, process_size, upscale):
        """Mirror infer/infer_dual.py preprocessing + a single-tile forward."""
        ori_width, ori_height = input_pil.size
        rscale = upscale
        resize_flag = False

        if ori_width < process_size // rscale or ori_height < process_size // rscale:
            scale = (process_size // rscale) / min(ori_width, ori_height)
            input_pil = input_pil.resize((int(scale * ori_width), int(scale * ori_height)))
            resize_flag = True

        input_pil = input_pil.resize((input_pil.size[0] * rscale, input_pil.size[1] * rscale))
        new_width = input_pil.width - input_pil.width % 8
        new_height = input_pil.height - input_pil.height % 8
        input_pil = input_pil.resize((new_width, new_height), Image.LANCZOS)

        lq_img = TF.to_tensor(input_pil).unsqueeze(0).to(device=accelerator.device, dtype=weight_dtype) * 2 - 1
        bsz, c, h_pix, w_pix = lq_img.shape

        lq_latent = encode_images(lq_img, unwrap_model(lora_vae), weight_dtype)
        _, c_lat, h_lat, w_lat = lq_latent.shape
        gen = torch.Generator(device=lq_latent.device).manual_seed(123)
        noise = torch.empty_like(lq_latent).normal_(generator=gen)
        lq_latent_noise = (1 - sigma_t) * lq_latent + sigma_t * noise

        lq_latent_packed = _pack_latents(
            lq_latent, batch_size=bsz, num_channels_latents=c_lat, height=h_lat, width=w_lat,
        )
        lq_latent_noise_packed = _pack_latents(
            lq_latent_noise, batch_size=bsz, num_channels_latents=c_lat, height=h_lat, width=w_lat,
        )
        lq_latent_dual = torch.cat([lq_latent_noise_packed, lq_latent_packed], dim=1)
        latent_image_ids_edit = eval_latent_image_ids.clone()
        latent_image_ids_edit[..., 0] = 1
        latent_image_ids_dual = torch.cat([eval_latent_image_ids, latent_image_ids_edit], dim=0)

        guidance_vec = torch.full(
            (bsz,), float(getattr(args, "eval_guidance_scale", 1.0)),
            device=lq_latent.device, dtype=weight_dtype,
        )
        model_pred = flux_transformer(
            hidden_states=lq_latent_dual,
            timestep=torch.tensor([sigma_t], device=lq_latent.device),
            guidance=guidance_vec,
            pooled_projections=eval_pooled_prompt_embeds,
            encoder_hidden_states=eval_prompt_embeds,
            txt_ids=eval_text_ids,
            img_ids=latent_image_ids_dual,
            return_dict=False,
        )[0]
        model_pred = model_pred[:, :lq_latent_noise_packed.shape[1]]
        # Euler step from t_curr -> 0 (t_prev=0), starting from lq_latent_noise.
        lq_latent_pred = lq_latent_noise_packed + (0.0 - sigma_t) * model_pred
        lq_latent_pred = _unpack_latents(
            lq_latent_pred,
            height=h_pix, width=w_pix, vae_scale_factor=vae_scale_factor,
        )
        lq_latent_pred = (lq_latent_pred / fixed_vae.config.scaling_factor) + fixed_vae.config.shift_factor
        out = fixed_vae.decode(lq_latent_pred.to(fixed_vae.dtype), return_dict=False)[0]
        out = out * 0.5 + 0.5
        out = torch.clip(out, 0, 1).float()
        output_pil = transforms.ToPILImage()(out[0].cpu())

        align_method = str(getattr(args, "eval_align_method", "adain"))
        if align_method == "adain":
            from infer.wavelet_color_fix import adain_color_fix
            output_pil = adain_color_fix(target=output_pil, source=input_pil)
        elif align_method == "wavelet":
            from infer.wavelet_color_fix import wavelet_color_fix
            output_pil = wavelet_color_fix(target=output_pil, source=input_pil)

        if resize_flag:
            output_pil = output_pil.resize((int(upscale * ori_width), int(upscale * ori_height)))
        return output_pil

    fixed_prompt = args.fixed_prompt or ""

    def _build_prompt(csv_prompt):
        csv_prompt = (csv_prompt or "").strip()
        if random.random() < PROMPT_DROPOUT_PROB or not csv_prompt:
            return fixed_prompt
        if not fixed_prompt:
            return csv_prompt
        return f"{csv_prompt} {fixed_prompt}"

    def save_stage2_adapters(step):
        weight_path = os.path.join(args.output_dir, f"weight-{step}")
        os.makedirs(weight_path, exist_ok=True)
        current_transformer = unwrap_model(flux_transformer)
        current_transformer.set_adapter("flux_adapter")
        flux_state_dict = {
            k: v for k, v in current_transformer.state_dict().items()
            if ".flux_adapter." in k or k.endswith(".flux_adapter")
        }
        current_transformer.save_pretrained(
            weight_path,
            selected_adapters=["flux_adapter"],
            state_dict=flux_state_dict,
        )
        unwrap_model(lora_vae).encoder.save_pretrained(
            weight_path, selected_adapters=["vae_encoder_adapter"]
        )
        expected_paths = [
            os.path.join(weight_path, "flux_adapter"),
            os.path.join(weight_path, "vae_encoder_adapter"),
        ]
        if not all(os.path.isdir(path) for path in expected_paths):
            raise RuntimeError(f"PEFT adapter save layout mismatch under {weight_path}")
        logger.info(f"Saved current Stage-2 adapters to {weight_path}")

    rollout_k = int(args.sample_batch_size)
    micro_batch_size = int(args.loss_micro_batch_size)
    reward_metrics = [
        ("clipiqa", float(args.reward_w_clipiqa), clipiqa),
        ("musiq", float(args.reward_w_musiq), musiq),
        ("maniqa_pipal", float(args.reward_w_maniqa_pipal), maniqa),
    ]
    if use_lpips_reward:
        reward_metrics.append(("lpips", float(args.reward_w_lpips), lpips))
    if use_dists_reward:
        reward_metrics.append(("dists", float(args.reward_w_dists), dists))
    reward_weights = torch.tensor(
        [weight for _, weight, _ in reward_metrics],
        device=accelerator.device,
        dtype=torch.float32,
    )
    reward_weights = reward_weights / reward_weights.sum().clamp_min(1.0e-8)
    accumulation_models = (
        (flux_transformer, net_disc) if net_disc is not None else (flux_transformer,)
    )
    old_decay = return_decay(0, int(args.old_adapter_decay_type))

    for epoch in range(first_epoch, args.num_train_epochs):
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(*accumulation_models):
                lq_img, hq_img, prompts = batch
                lq_img = lq_img.to(accelerator.device)
                hq_img = hq_img.to(accelerator.device)
                batch_size = lq_img.shape[0]
                rollout_size = batch_size * rollout_k

                effective_prompts = [_build_prompt(prompt) for prompt in prompts]
                num_dropped = sum(
                    1 for prompt, effective in zip(prompts, effective_prompts)
                    if effective == fixed_prompt and (prompt or "").strip() != fixed_prompt
                )
                rollout_prompts = [
                    prompt for prompt in effective_prompts for _ in range(rollout_k)
                ]
                if all(prompt == fixed_prompt for prompt in rollout_prompts):
                    prompt_embeds = fixed_prompt_embeds.expand(rollout_size, -1, -1)
                    pooled_prompt_embeds = fixed_pooled_prompt_embeds.expand(rollout_size, -1)
                    text_ids = fixed_text_ids
                else:
                    prompt_embeds, pooled_prompt_embeds, text_ids = encode_prompts(rollout_prompts)
                current_prompt_embeds[0] = prompt_embeds
                current_pooled_prompt_embeds[0] = pooled_prompt_embeds
                current_text_ids[0] = text_ids

                with torch.no_grad():
                    rollout_lq_img = lq_img.repeat_interleave(rollout_k, dim=0)
                    rollout_hq_img = hq_img.repeat_interleave(rollout_k, dim=0)
                    rollout_lq_latent = encode_images(
                        rollout_lq_img, unwrap_model(lora_vae), weight_dtype
                    )
                    rollout_noise = torch.randn_like(rollout_lq_latent)
                    rollout_xt = (
                        (1.0 - sigma_t) * rollout_lq_latent + sigma_t * rollout_noise
                    )
                    flux_transformer.eval()
                    rollout_dict = one_mid_timestep_pred(
                        rollout_xt,
                        rollout_lq_latent,
                        return_dict=True,
                        adapter_name="old_flux_adapter",
                    )
                    rollout_img = rollout_dict["img"].detach()
                    rollout_img_01 = rollout_img.add(1).div(2).clamp(0, 1).float()
                    rollout_hq_01 = rollout_hq_img.add(1).div(2).clamp(0, 1).float()

                    reward_values = {
                        "clipiqa": clipiqa(rollout_img_01).reshape(batch_size, rollout_k),
                        "musiq": musiq(rollout_img_01).reshape(batch_size, rollout_k),
                        "maniqa_pipal": maniqa(rollout_img_01).reshape(batch_size, rollout_k),
                    }
                    if use_lpips_reward:
                        reward_values["lpips"] = -lpips(
                            rollout_img_01, rollout_hq_01
                        ).reshape(batch_size, rollout_k)
                    if use_dists_reward:
                        reward_values["dists"] = -dists(
                            rollout_img_01, rollout_hq_01
                        ).reshape(batch_size, rollout_k)
                    reward_components = torch.stack(
                        [reward_values[name] for name, _, _ in reward_metrics],
                        dim=0,
                    )
                    if not torch.isfinite(reward_components).all():
                        raise FloatingPointError("Non-finite reward component")
                    num_reward_components = len(reward_metrics)
                    normalized_components = normalize_reward_matrix(
                        reward_components.reshape(
                            num_reward_components * batch_size, rollout_k
                        ),
                        float(args.reward_std_eps),
                        float(args.reward_zscore_clip),
                    ).reshape(num_reward_components, batch_size, rollout_k)
                    combined_reward_matrix = (
                        normalized_components * reward_weights[:, None, None]
                    ).sum(dim=0)
                    advantage = combined_reward_matrix.reshape(rollout_size)
                    if not torch.isfinite(advantage).all():
                        raise FloatingPointError("Non-finite advantage")
                    combined_reward = combined_reward_matrix.reshape(rollout_size)

                total_D_loss = torch.zeros((), device=accelerator.device)
                if net_disc is not None:
                    optimizer_disc.zero_grad(set_to_none=True)
                    loss_D_fake = net_disc(
                        rollout_img.detach(), for_real=False
                    ) * args.lambda_GAN
                    loss_D_real = net_disc(hq_img, for_real=True) * args.lambda_GAN
                    total_D_loss = loss_D_fake + loss_D_real
                    accelerator.backward(total_D_loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(disc_opt, args.max_grad_norm)
                    optimizer_disc.step()
                    lr_scheduler_disc.step()

                optimizer_sr.zero_grad(set_to_none=True)
                flux_transformer.train()
                disc_requires_grad = None
                if net_disc is not None:
                    disc_requires_grad = [
                        parameter.requires_grad for parameter in net_disc.parameters()
                    ]
                    for parameter in net_disc.parameters():
                        parameter.requires_grad_(False)

                loss = torch.zeros((), device=accelerator.device)
                policy_loss_log = torch.zeros_like(loss)
                kl_loss_log = torch.zeros_like(loss)
                anchor_loss_log = torch.zeros_like(loss)
                l1_loss_log = torch.zeros_like(loss)
                dv3d_loss_log = torch.zeros_like(loss)
                disc_loss_log = torch.zeros_like(loss)
                current_img_for_save = None
                reward_probability_sum = torch.zeros_like(loss)
                reward_probability_square_sum = torch.zeros_like(loss)
                reward_probability_min = torch.full_like(loss, float("inf"))
                reward_probability_max = torch.full_like(loss, float("-inf"))
                cdf_temperature = float(getattr(args, "cdf_temperature", args.advantage_clip))

                for start in range(0, rollout_size, micro_batch_size):
                    end = min(start + micro_batch_size, rollout_size)
                    slice_size = end - start
                    slice_weight = slice_size / rollout_size
                    cond = rollout_lq_latent[start:end]
                    sigma = torch.full(
                        (slice_size,), sigma_t, device=cond.device, dtype=cond.dtype
                    )
                    sigma_view = sigma[:, None, None, None]
                    noise = torch.randn_like(cond)
                    xt = (1.0 - sigma_view) * cond + sigma_view * noise

                    current_prompt_embeds[0] = prompt_embeds[start:end]
                    current_pooled_prompt_embeds[0] = pooled_prompt_embeds[start:end]
                    with torch.no_grad():
                        old_velocity = flux_velocity(
                            xt, cond, sigma, "old_flux_adapter"
                        ).detach()

                    eps = float(args.adaptive_loss_eps)
                    clipped_advantage = apply_adv_mode(
                        advantage[start:end], float(args.advantage_clip), str(args.adv_mode)
                    )
                    reward_probability = gaussian_cdf(
                        clipped_advantage / max(cdf_temperature, eps)
                    ).clamp(0, 1)
                    if not torch.isfinite(reward_probability).all():
                        raise FloatingPointError("Non-finite reward probability")
                    reward_probability_sum += reward_probability.detach().sum()
                    reward_probability_square_sum += reward_probability.detach().square().sum()
                    reward_probability_min = torch.minimum(
                        reward_probability_min, reward_probability.detach().min()
                    )
                    reward_probability_max = torch.maximum(
                        reward_probability_max, reward_probability.detach().max()
                    )

                    nft_beta = float(args.nft_beta)
                    policy_scale = float(args.advantage_clip) / nft_beta
                    target_img = rollout_img[start:end].detach()

                    current_velocity = flux_velocity(xt, cond, sigma, "flux_adapter")
                    positive_velocity = (
                        nft_beta * current_velocity + (1.0 - nft_beta) * old_velocity
                    )
                    positive_x0 = xt - sigma_view * positive_velocity
                    positive_img = decode_scaled_latents(positive_x0)
                    if current_img_for_save is None:
                        current_img_for_save = positive_img.detach()
                    positive_l1 = F.l1_loss(
                        positive_img, target_img, reduction="none"
                    ).mean(dim=(1, 2, 3))
                    positive_dv3d = net_dv3d(positive_img, target_img)
                    positive_loss = (
                        float(args.lambda_L1) * positive_l1
                        + float(args.lambda_Dv3D) * positive_dv3d
                    )
                    positive_policy_loss = (
                        reward_probability * positive_loss * policy_scale
                    ).mean()
                    accelerator.backward(positive_policy_loss * slice_weight)
                    positive_policy_log = positive_policy_loss.detach()
                    del (
                        current_velocity,
                        positive_velocity,
                        positive_x0,
                        positive_img,
                        positive_l1,
                        positive_dv3d,
                        positive_loss,
                        positive_policy_loss,
                    )

                    current_velocity = flux_velocity(xt, cond, sigma, "flux_adapter")
                    negative_velocity = (
                        (1.0 + nft_beta) * old_velocity - nft_beta * current_velocity
                    )
                    negative_x0 = xt - sigma_view * negative_velocity
                    negative_img = decode_scaled_latents(negative_x0)
                    negative_l1 = F.l1_loss(
                        negative_img, target_img, reduction="none"
                    ).mean(dim=(1, 2, 3))
                    negative_dv3d = net_dv3d(negative_img, target_img)
                    negative_loss = (
                        float(args.lambda_L1) * negative_l1
                        + float(args.lambda_Dv3D) * negative_dv3d
                    )
                    negative_policy_loss = (
                        (1.0 - reward_probability) * negative_loss * policy_scale
                    ).mean()
                    accelerator.backward(negative_policy_loss * slice_weight)
                    negative_policy_log = negative_policy_loss.detach()
                    del (
                        current_velocity,
                        negative_velocity,
                        negative_x0,
                        negative_img,
                        negative_l1,
                        negative_dv3d,
                        negative_loss,
                        negative_policy_loss,
                    )

                    policy_loss = positive_policy_log + negative_policy_log
                    zero_loss = torch.zeros_like(policy_loss)
                    kl_loss = zero_loss
                    if use_kl:
                        current_velocity = flux_velocity(xt, cond, sigma, "flux_adapter")
                        with torch.no_grad():
                            sft_velocity = flux_velocity(
                                xt, cond, sigma, "sft_adapter"
                            ).detach()
                        kl_loss = (current_velocity - sft_velocity).square().mean()
                        accelerator.backward(
                            float(args.kl_beta) * kl_loss * slice_weight
                        )
                        kl_loss = kl_loss.detach()
                        del current_velocity, sft_velocity

                    l1_loss = zero_loss
                    dv3d_loss = zero_loss
                    disc_loss = zero_loss
                    anchor_loss = zero_loss
                    if use_anchor:
                        current_velocity = flux_velocity(xt, cond, sigma, "flux_adapter")
                        current_x0 = xt - sigma_view * current_velocity
                        current_img = decode_scaled_latents(current_x0)
                        if current_img_for_save is None:
                            current_img_for_save = current_img.detach()
                        if args.anchor_mode == "full":
                            hq_slice = rollout_hq_img[start:end]
                            l1_loss = F.l1_loss(current_img, hq_slice) * args.lambda_L1
                            dv3d_loss = net_dv3d(current_img, hq_slice) * args.lambda_Dv3D
                            disc_loss = net_disc(current_img, for_G=True) * args.lambda_GAN
                            anchor_loss = l1_loss + dv3d_loss + disc_loss
                        elif args.anchor_mode == "disc":
                            disc_loss = net_disc(current_img, for_G=True) * args.lambda_GAN
                            anchor_loss = disc_loss
                        accelerator.backward(
                            float(args.lambda_sft) * anchor_loss * slice_weight
                        )
                        l1_loss = l1_loss.detach()
                        dv3d_loss = dv3d_loss.detach()
                        disc_loss = disc_loss.detach()
                        anchor_loss = anchor_loss.detach()
                        del current_velocity, current_x0, current_img

                    micro_loss = policy_loss
                    if use_kl:
                        micro_loss = micro_loss + float(args.kl_beta) * kl_loss
                    if use_anchor:
                        micro_loss = micro_loss + float(args.lambda_sft) * anchor_loss
                    if not torch.isfinite(micro_loss):
                        raise FloatingPointError("Non-finite training loss")
                    loss = loss + micro_loss.detach() * slice_weight
                    policy_loss_log += policy_loss.detach() * slice_weight
                    kl_loss_log += kl_loss.detach() * slice_weight
                    anchor_loss_log += anchor_loss.detach() * slice_weight
                    l1_loss_log += l1_loss.detach() * slice_weight
                    dv3d_loss_log += dv3d_loss.detach() * slice_weight
                    disc_loss_log += disc_loss.detach() * slice_weight
                    del (
                        old_velocity,
                        target_img,
                        positive_policy_log,
                        negative_policy_log,
                        policy_loss,
                        micro_loss,
                        xt,
                        noise,
                        sigma,
                        sigma_view,
                        cond,
                    )

                if net_disc is not None:
                    for parameter, requires_grad in zip(
                        net_disc.parameters(), disc_requires_grad
                    ):
                        parameter.requires_grad_(requires_grad)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(sr_opt, args.max_grad_norm)
                optimizer_sr.step()
                lr_scheduler_sr.step()

            if accelerator.sync_gradients:
                global_step += 1
                old_decay = update_old_adapter(
                    unwrap_model(flux_transformer),
                    global_step,
                    int(args.old_adapter_decay_type),
                )
                progress_bar.update(1)

                if accelerator.is_main_process and global_step % args.save_img_steps == 0:
                    if current_img_for_save is None:
                        with torch.no_grad():
                            current_x0 = xt - sigma_view * current_velocity
                            current_img_for_save = decode_scaled_latents(
                                current_x0
                            ).detach()
                    img_path = os.path.join(args.output_dir, f"img-{global_step}.png")
                    save_imgs = torch.stack(
                        [rollout_lq_img[0], rollout_img[0], current_img_for_save[0], rollout_hq_img[0]],
                        dim=0,
                    ).add(1).div(2).clamp(0, 1)
                    save_image(save_imgs, img_path)
                    logger.info(f"img-{global_step}.png saved")

                checkpoint_step = global_step % args.checkpointing_steps == 0
                if checkpoint_step:
                    del (
                        rollout_lq_img,
                        rollout_hq_img,
                        rollout_lq_latent,
                        rollout_noise,
                        rollout_xt,
                        rollout_img,
                        rollout_img_01,
                        rollout_hq_01,
                        rollout_prompts,
                        prompt_embeds,
                        pooled_prompt_embeds,
                        text_ids,
                        reward_components,
                        normalized_components,
                        combined_reward_matrix,
                    )
                    free_memory()
                    accelerator.wait_for_everyone()
                    if (
                        accelerator.is_main_process
                        or accelerator.distributed_type == DistributedType.DEEPSPEED
                    ):
                        save_stage2_adapters(global_step)
                    accelerator.wait_for_everyone()

            reward_probability_mean = reward_probability_sum / rollout_size
            reward_probability_variance = (
                reward_probability_square_sum / rollout_size
                - reward_probability_mean.square()
            ).clamp_min(0)
            advantage_clip_fraction = (
                advantage.detach().abs() > float(args.advantage_clip)
            ).float().mean()
            logs = {
                "loss": loss.item(),
                "policy_loss": policy_loss_log.item(),
                "kl_loss": kl_loss_log.item(),
                "anchor_loss": anchor_loss_log.item(),
                "reward": combined_reward.mean().item(),
                "reward_clipiqa": reward_values["clipiqa"].mean().item(),
                "reward_musiq": reward_values["musiq"].mean().item(),
                "reward_maniqa_pipal": reward_values["maniqa_pipal"].mean().item(),
                "reward_lpips": (
                    reward_values["lpips"].mean().item()
                    if "lpips" in reward_values
                    else 0.0
                ),
                "reward_dists": (
                    reward_values["dists"].mean().item()
                    if "dists" in reward_values
                    else 0.0
                ),
                "advantage_min": advantage.min().item(),
                "advantage_max": advantage.max().item(),
                "advantage_std": advantage.std(unbiased=False).item(),
                "advantage_clip_fraction": advantage_clip_fraction.item(),
                "reward_probability_mean": reward_probability_mean.item(),
                "reward_probability_std": reward_probability_variance.sqrt().item(),
                "reward_probability_min": reward_probability_min.item(),
                "reward_probability_max": reward_probability_max.item(),
                "l1_loss": l1_loss_log.item(),
                "dv3d_loss": dv3d_loss_log.item(),
                "disc_loss": disc_loss_log.item(),
                "D_loss": total_D_loss.detach().item(),
                "old_adapter_decay": old_decay,
                "prompt_dropped": num_dropped,
                "lr": lr_scheduler_sr.get_last_lr()[0],
            }
            progress_bar.set_postfix(loss=f"{logs['loss']:.3f}", reward=f"{logs['reward']:.3f}")
            if accelerator.is_main_process:
                accelerator.log(logs, step=global_step)
                wandb.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_stage2_adapters(global_step)
    accelerator.wait_for_everyone()

    accelerator.end_training()


if __name__ == "__main__":
    main()
