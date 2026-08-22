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

warnings.filterwarnings("ignore")

logger = get_logger(__name__)

# Probability of dropping the per-sample CSV prompt and falling back to the fixed prompt.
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


def _pack_latents(latents, batch_size, num_channels_latents, height, width):
    latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    latents = latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)

    return latents

def _unpack_latents(latents, height, width, vae_scale_factor):
    batch_size, _, channels = latents.shape

    # VAE applies 8x compression on images but we must also account for packing which requires
    # latent height and width to be divisible by 2.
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
    # extra step for zero
    timesteps = torch.linspace(1, 0, num_steps + 1)

    # shifting the schedule to favor high timesteps for higher signal images
    if shift:
        # eastimate mu based on linear estimation between two points
        mu = get_lin_function(y1=base_shift, y2=max_shift)(image_seq_len)
        timesteps = time_shift(mu, 1.0, timesteps)

    return timesteps.tolist()

def get_flux_setting_timesteps(n=999):
    return get_schedule(
        n,
        (1024 // 8) * (1024 // 8) // 4,
        shift=True,
    )

def set_vae_encoder_lora(vae_encoder, rank, init_adapter_path=None):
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
    if init_adapter_path:
        vae_encoder = PeftModel.from_pretrained(
            vae_encoder,
            init_adapter_path,
            adapter_name="vae_encoder_adapter",
            is_trainable=True,
        )
    else:
        vae_encoder_lora_config = LoraConfig(
            r=rank,
            lora_alpha=rank,
            target_modules=target_modules,
            init_lora_weights="gaussian",
        )
        vae_encoder = PeftModel(vae_encoder, vae_encoder_lora_config, adapter_name="vae_encoder_adapter")
    vae_encoder.print_trainable_parameters()
    return vae_encoder

def set_flux_transformer_lora(flux_transformer, rank, init_adapter_path=None):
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
    if init_adapter_path:
        flux_transformer = PeftModel.from_pretrained(
            flux_transformer,
            init_adapter_path,
            adapter_name="flux_adapter",
            is_trainable=True,
        )
    else:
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


_EVAL_METRIC_CACHE = {}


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


def _build_eval_metrics(metric_names, device):
    _patch_transformers_torch_load_check()
    import pyiqa
    metrics = {}
    for name in metric_names:
        if name in _EVAL_METRIC_CACHE:
            metrics[name] = _EVAL_METRIC_CACHE[name]
            continue
        if name in ("psnr", "ssim"):
            m = pyiqa.create_metric(name, test_y_channel=True, color_space="ycbcr", device=device)
        else:
            m = pyiqa.create_metric(name, device=device)
        m.eval()
        _EVAL_METRIC_CACHE[name] = m
        metrics[name] = m
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--config",
        type=str,
        default="./configs/dual_sft.yml",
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

    # For mixed precision training we cast all non-trainable weights (vae, non-lora text_encoder and non-lora transformer) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Text-encoding pipeline kept resident so we can encode per-sample CSV prompts
    # during training. The fixed prompt embeddings are cached up-front and reused
    # whenever a prompt is dropped out.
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
        # diffusers' encode_prompt returns batched (prompt_embeds, pooled_prompt_embeds)
        # and a per-call text_ids tensor (shape [seq_len, 3]) shared across the batch.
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

    init_lora_path = getattr(args, "init_lora_path", None)
    vae_init_path = os.path.join(init_lora_path, "vae_encoder_adapter") if init_lora_path else None
    flux_init_path = os.path.join(init_lora_path, "flux_adapter") if init_lora_path else None

    # lora_vae
    lora_vae = copy.deepcopy(fixed_vae)
    lora_vae.requires_grad_(False)
    del lora_vae.decoder
    free_memory()
    lora_vae.encoder = set_vae_encoder_lora(lora_vae.encoder, args.vae_lora_rank, vae_init_path)
    lora_vae.train()

    # flux_transformer
    flux_transformer = FluxTransformer2DModel.from_pretrained(
        args.flux_path,
        subfolder="transformer",
        torch_dtype=weight_dtype,
        local_files_only=True,
    )
    flux_transformer.requires_grad_(False)
    flux_transformer = set_flux_transformer_lora(flux_transformer, args.flux_transformer_lora_rank, flux_init_path)
    flux_transformer.train()

    # xformers
    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            flux_transformer.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError(
                "xformers is not available, please install it by running `pip install xformers`"
            )

    # DINOv3-ConvNeXt DISTS Loss
    from dinov3_gan.dinov3_convnext_dists import DINOv3ConvNeXtDISTS
    net_dv3d = DINOv3ConvNeXtDISTS(dinov3_convnext_size=args.dinov3_convnext_size)

    # DINOv3-ConvNeXt Discrminator
    from dinov3_gan.dinov3_convnext_disc import Dinov3ConvNeXtDiscriminator
    net_disc = Dinov3ConvNeXtDiscriminator(dinov3_convnext_size=args.dinov3_convnext_size, resolution=args.resolution)

    fixed_vae.to(device=accelerator.device)
    lora_vae.to(device=accelerator.device)
    flux_transformer.to(device=accelerator.device)
    net_dv3d.to(device=accelerator.device)
    net_disc.to(device=accelerator.device)

    if args.gradient_checkpointing:
        lora_vae.enable_gradient_checkpointing()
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
        f"Total vae_encoder training parameters: {sum([p.numel() for p in lora_vae.parameters() if p.requires_grad]) / 1000000} M"
    )
    logger.info(
        f"Total flux_transformer training parameters: {sum([p.numel() for p in flux_transformer.parameters() if p.requires_grad]) / 1000000} M"
    )
    logger.info(
        f"Total disc training parameters: {sum([p.numel() for p in net_disc.parameters() if p.requires_grad]) / 1000000} M"
    )
    sr_opt = list(filter(lambda p: p.requires_grad, lora_vae.parameters())) + list(filter(lambda p: p.requires_grad, flux_transformer.parameters()))
    disc_opt = list(filter(lambda p: p.requires_grad, net_disc.parameters()))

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

    optimizer_disc = optimizer_class(
        disc_opt,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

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

    lr_scheduler_disc = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer_disc,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    (
        lora_vae,
        flux_transformer,
        net_disc,
        optimizer_sr,
        optimizer_disc,
        train_dataloader,
        lr_scheduler_sr,
        lr_scheduler_disc,
    ) = accelerator.prepare(
        lora_vae,
        flux_transformer,
        net_disc,
        optimizer_sr,
        optimizer_disc,
        train_dataloader,
        lr_scheduler_sr,
        lr_scheduler_disc,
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

    # Eval helpers: matched LR/HR list + reusable latent_image_ids tensor.
    eval_pairs = []
    eval_latent_image_ids = latent_image_ids
    if eval_enabled:
        eval_lr_files = _list_eval_images(args.eval_lr_dir)
        eval_hr_files = _list_eval_images(getattr(args, "eval_hr_dir", None))
        if len(eval_hr_files) != len(eval_lr_files):
            if accelerator.is_main_process and eval_hr_files:
                logger.warning(
                    f"[Eval] GT count ({len(eval_hr_files)}) != LR count "
                    f"({len(eval_lr_files)}); full-reference metrics will be skipped")
            eval_hr_files = [None] * len(eval_lr_files)
        for lr_p, hr_p in zip(eval_lr_files, eval_hr_files):
            stem = os.path.splitext(os.path.basename(lr_p))[0]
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
                        f"process_size={eval_process_size}, upscale={getattr(args, 'eval_upscale', 4)}")

    def one_mid_timestep_pred(lq_latent_noise, prompt_embeds, pooled_prompt_embeds, text_ids, lq_latent=None):
        bsz, c, h, w = lq_latent_noise.shape
        guidance_vec = torch.full(
            (bsz,),
            1.0,
            device=lq_latent.device,
            dtype=weight_dtype,
        )
        if lq_latent is not None:
            lq_latent = _pack_latents(
                lq_latent,
                batch_size=bsz,
                num_channels_latents=c,
                height=h,
                width=w,
            )
        lq_latent_noise = _pack_latents(
            lq_latent_noise,
            batch_size=bsz,
            num_channels_latents=c,
            height=h,
            width=w,
        )

        if lq_latent is not None:
            lq_latent_dual = torch.cat([lq_latent_noise, lq_latent], dim=1)
            latent_image_ids_edit = latent_image_ids.clone()
            latent_image_ids_edit[...,0]=1
            latent_image_ids_dual = torch.cat([latent_image_ids,latent_image_ids_edit],dim=0)
        else:
            lq_latent_dual = lq_latent_noise
            latent_image_ids_dual = latent_image_ids

        model_pred = flux_transformer(
            hidden_states=lq_latent_dual,
            timestep=torch.tensor([sigma_t], device=lq_latent.device),
            guidance=guidance_vec,
            pooled_projections=pooled_prompt_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=latent_image_ids_dual,
            return_dict=False,
        )[0]

        model_pred = model_pred[:, :lq_latent_noise.shape[1]]

        lq_latent_pred = lq_latent_noise - sigma_t * model_pred
        lq_latent_pred = _unpack_latents(
            lq_latent_pred,
            height=h * vae_scale_factor,
            width=w * vae_scale_factor,
            vae_scale_factor=vae_scale_factor,
        )
        lq_latent_pred = (lq_latent_pred / fixed_vae.config.scaling_factor) + fixed_vae.config.shift_factor
        pred_img = fixed_vae.decode(lq_latent_pred.to(fixed_vae.dtype), return_dict=False)[0]

        return pred_img

    @torch.no_grad()
    def _eval_one_image(input_pil, process_size, upscale):
        """Mirror eval_infer.py preprocessing, inference, and output sizing."""
        input_pil = input_pil.convert("RGB")
        ori_width, ori_height = input_pil.size
        eval_seed = int(getattr(args, "eval_seed", 42))

        if ori_width * upscale < process_size or ori_height * upscale < process_size:
            scale = (process_size / upscale) / min(ori_width, ori_height)
            input_pil = input_pil.resize(
                (round(scale * ori_width), round(scale * ori_height)), Image.LANCZOS)

        input_pil = input_pil.resize(
            (input_pil.width * upscale, input_pil.height * upscale), Image.LANCZOS)
        new_width = input_pil.width - input_pil.width % 8
        new_height = input_pil.height - input_pil.height % 8
        input_pil = input_pil.resize((new_width, new_height), Image.LANCZOS)

        lq_img = TF.to_tensor(input_pil).unsqueeze(0).to(
            device=accelerator.device, dtype=weight_dtype) * 2 - 1
        posterior = unwrap_model(lora_vae).encode(lq_img.to(unwrap_model(lora_vae).dtype)).latent_dist
        lq_latent = posterior.mode()
        lq_latent = (
            lq_latent - unwrap_model(lora_vae).config.shift_factor
        ) * unwrap_model(lora_vae).config.scaling_factor
        lq_latent = lq_latent.to(weight_dtype)

        noise_generator = torch.Generator(device=lq_latent.device).manual_seed(eval_seed)
        noise = torch.empty_like(lq_latent).normal_(generator=noise_generator)
        lq_latent_noise = (1 - sigma_t) * lq_latent + sigma_t * noise

        tile_size = process_size // 8
        tile_overlap = tile_size // 2
        _, c_lat, h_lat, w_lat = lq_latent.shape

        def _predict_tile(clean_tile, noise_tile):
            bsz, channels, height, width = clean_tile.shape
            clean_packed = _pack_latents(
                clean_tile, batch_size=bsz, num_channels_latents=channels,
                height=height, width=width)
            noise_packed = _pack_latents(
                noise_tile, batch_size=bsz, num_channels_latents=channels,
                height=height, width=width)
            latent_image_ids_edit = eval_latent_image_ids.clone()
            latent_image_ids_edit[..., 0] = 1
            model_pred = flux_transformer(
                hidden_states=torch.cat([noise_packed, clean_packed], dim=1),
                timestep=torch.tensor([sigma_t], device=clean_tile.device),
                guidance=torch.full(
                    (bsz,), float(getattr(args, "eval_guidance_scale", 1.0)),
                    device=clean_tile.device, dtype=weight_dtype),
                pooled_projections=eval_pooled_prompt_embeds,
                encoder_hidden_states=eval_prompt_embeds,
                txt_ids=eval_text_ids,
                img_ids=torch.cat([eval_latent_image_ids, latent_image_ids_edit], dim=0),
                return_dict=False,
            )[0]
            model_pred = model_pred[:, :noise_packed.shape[1]]
            return _unpack_latents(
                model_pred, height=height * vae_scale_factor,
                width=width * vae_scale_factor, vae_scale_factor=vae_scale_factor)

        if h_lat * w_lat <= tile_size * tile_size:
            model_pred = _predict_tile(lq_latent, lq_latent_noise)
        else:
            stride = tile_size - tile_overlap
            y_starts = list(range(0, max(h_lat - tile_size, 0) + 1, stride))
            x_starts = list(range(0, max(w_lat - tile_size, 0) + 1, stride))
            if not y_starts or y_starts[-1] != h_lat - tile_size:
                y_starts.append(h_lat - tile_size)
            if not x_starts or x_starts[-1] != w_lat - tile_size:
                x_starts.append(w_lat - tile_size)

            coords = torch.arange(tile_size, device=lq_latent.device, dtype=torch.float32)
            x_weights = torch.exp(
                -((coords - (tile_size - 1) / 2) ** 2) / (2 * 0.01 * tile_size ** 2))
            y_weights = torch.exp(
                -((coords - tile_size / 2) ** 2) / (2 * 0.01 * tile_size ** 2))
            weights = (y_weights[:, None] * x_weights[None, :]).to(weight_dtype)[None, None]
            model_pred = torch.zeros_like(lq_latent)
            contributors = torch.zeros_like(lq_latent)
            for y in y_starts:
                for x in x_starts:
                    pred_tile = _predict_tile(
                        lq_latent[:, :, y:y + tile_size, x:x + tile_size],
                        lq_latent_noise[:, :, y:y + tile_size, x:x + tile_size])
                    model_pred[:, :, y:y + tile_size, x:x + tile_size] += pred_tile * weights
                    contributors[:, :, y:y + tile_size, x:x + tile_size] += weights
            model_pred = model_pred / contributors

        lq_latent_pred = lq_latent_noise - sigma_t * model_pred
        lq_latent_pred = (
            lq_latent_pred / fixed_vae.config.scaling_factor
        ) + fixed_vae.config.shift_factor
        out = fixed_vae.decode(lq_latent_pred.to(fixed_vae.dtype), return_dict=False)[0]
        output_pil = transforms.ToPILImage()(torch.clip(out * 0.5 + 0.5, 0, 1)[0].float().cpu())

        align_method = str(getattr(args, "eval_align_method", "adain"))
        if align_method == "adain":
            from infer.wavelet_color_fix import adain_color_fix
            output_pil = adain_color_fix(target=output_pil, source=input_pil)
        elif align_method == "wavelet":
            from infer.wavelet_color_fix import wavelet_color_fix
            output_pil = wavelet_color_fix(target=output_pil, source=input_pil)

        target_size = (ori_width * upscale, ori_height * upscale)
        if output_pil.size != target_size:
            output_pil = output_pil.resize(target_size, Image.LANCZOS)
        return output_pil

    def _run_checkpoint_eval(step):
        """Render every LR image, then compute pyiqa metrics; main process only."""
        if not eval_enabled or not eval_pairs:
            return
        if not accelerator.is_main_process:
            return

        eval_dir = os.path.join(args.output_dir, "eval", f"step-{step}")
        os.makedirs(eval_dir, exist_ok=True)

        was_lora_vae_train = lora_vae.training
        was_flux_train = flux_transformer.training
        lora_vae.eval()
        flux_transformer.eval()

        try:
            process_size = int(getattr(args, "eval_process_size", args.resolution))
            upscale = int(getattr(args, "eval_upscale", 4))
            for stem, lr_p, _hr_p in tqdm(eval_pairs, desc=f"eval-step{step}", disable=False):
                try:
                    img = Image.open(lr_p).convert("RGB")
                    out_pil = _eval_one_image(img, process_size=process_size, upscale=upscale)
                    out_pil.save(os.path.join(eval_dir, stem + ".png"))
                except Exception as e:
                    logger.warning(f"[Eval] inference failed for {lr_p}: {e}")

            metric_names = list(getattr(args, "eval_metrics", ["psnr", "ssim", "lpips", "clipiqa", "musiq"]) or [])
            FR = {"psnr", "ssim", "lpips"}
            if not any(hr_p is not None for _, _, hr_p in eval_pairs):
                metric_names = [name for name in metric_names if name not in FR]
            try:
                metrics = _build_eval_metrics(metric_names, accelerator.device)
            except Exception as e:
                logger.warning(f"[Eval] failed to build pyiqa metrics: {e}")
                return

            pred_files = _list_eval_images(eval_dir)
            pred_idx = _index_by_stem(pred_files)
            sums = {m: 0.0 for m in metric_names}
            counts = {m: 0 for m in metric_names}
            per_image_rows = []
            resize_to = str(getattr(args, "eval_resize_to", "gt"))

            for stem, _lr_p, hr_p in eval_pairs:
                pred_p = pred_idx.get(stem, None)
                if pred_p is None:
                    continue
                row = {"name": stem}
                pred_pil = Image.open(pred_p).convert("RGB")
                gt_pil = Image.open(hr_p).convert("RGB") if hr_p else None
                if gt_pil is not None:
                    if resize_to == "gt" and pred_pil.size != gt_pil.size:
                        pred_pil = pred_pil.resize(gt_pil.size, Image.BICUBIC)
                    elif resize_to == "pred" and pred_pil.size != gt_pil.size:
                        gt_pil = gt_pil.resize(pred_pil.size, Image.BICUBIC)
                pred_t = transforms.ToTensor()(pred_pil).unsqueeze(0).to(accelerator.device)
                gt_t = transforms.ToTensor()(gt_pil).unsqueeze(0).to(accelerator.device) if gt_pil is not None else None
                for name, metric in metrics.items():
                    needs_gt = name in FR
                    if needs_gt and gt_t is None:
                        score = float("nan")
                    else:
                        try:
                            with torch.no_grad():
                                score = metric(pred_t, gt_t) if needs_gt else metric(pred_t)
                            score = float(score.item() if torch.is_tensor(score) else score)
                        except Exception as e:
                            logger.warning(f"[Eval] {name} failed for {stem}: {e}")
                            score = float("nan")
                    row[name] = score
                    if score == score:
                        sums[name] += score
                        counts[name] += 1
                per_image_rows.append(row)

            avg_row = {"name": "AVERAGE"}
            log_payload = {}
            for name in metric_names:
                avg = sums[name] / counts[name] if counts[name] else float("nan")
                avg_row[name] = avg
                log_payload[f"eval/{name}"] = avg
                logger.info(f"[Eval step={step}] {name:12s} {avg:.4f} (N={counts[name]})")

            csv_path = os.path.join(args.output_dir, "eval", f"metrics-step-{step}.csv")
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["name"] + metric_names)
                writer.writeheader()
                for r in per_image_rows:
                    writer.writerow(r)
                writer.writerow(avg_row)
            logger.info(f"[Eval] wrote {csv_path}")
            try:
                accelerator.log(log_payload, step=step)
            except Exception:
                pass
        finally:
            if was_lora_vae_train:
                lora_vae.train()
            if was_flux_train:
                flux_transformer.train()

    for epoch in range(first_epoch, args.num_train_epochs):
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(*[lora_vae, flux_transformer, net_disc]):
                # Prepare data
                lq_img, hq_img, prompts = batch
                lq_img = lq_img.to(accelerator.device)
                hq_img = hq_img.to(accelerator.device)

                # Per-sample prompt dropout: with probability PROMPT_DROPOUT_PROB,
                # drop the CSV prompt and keep only the fixed prompt; otherwise append
                # the fixed prompt after the CSV prompt so the fixed instruction is
                # always present in the conditioning text.
                # `prompts` from the default collate is a list[str] of length bsz.
                fixed_prompt = args.fixed_prompt or ""

                def _build_prompt(csv_prompt):
                    csv_prompt = (csv_prompt or "").strip()
                    if random.random() < PROMPT_DROPOUT_PROB or not csv_prompt:
                        return fixed_prompt
                    if not fixed_prompt:
                        return csv_prompt
                    return f"{csv_prompt} {fixed_prompt}"

                effective_prompts = [_build_prompt(p) for p in prompts]
                num_dropped = sum(
                    1 for p, e in zip(prompts, effective_prompts)
                    if e == fixed_prompt and (p or "").strip() != fixed_prompt
                )

                # If every sample in the batch is dropped, reuse the cached fixed embeddings.
                if all(p == fixed_prompt for p in effective_prompts):
                    bsz = len(effective_prompts)
                    prompt_embeds = fixed_prompt_embeds.expand(bsz, -1, -1)
                    pooled_prompt_embeds = fixed_pooled_prompt_embeds.expand(bsz, -1)
                    text_ids = fixed_text_ids
                else:
                    prompt_embeds, pooled_prompt_embeds, text_ids = encode_prompts(effective_prompts)

                hq_latent = encode_images(hq_img, fixed_vae, weight_dtype)
                noise = torch.randn_like(hq_latent)
                # pretrained_noisy_latent = (1 - sigma_t) * hq_latent + sigma_t * noise

                lq_latent = encode_images(lq_img, unwrap_model(lora_vae), weight_dtype)
                # LRR Loss: Latent Representation Refinement Loss
                loss_LRR = F.mse_loss(hq_latent, lq_latent, reduction="mean") * args.lambda_LRR

                lq_latent_noise = (1 - sigma_t) * lq_latent + sigma_t * noise

                # Onestep prediction at mid-timestep
                pred_img = one_mid_timestep_pred(lq_latent_noise, prompt_embeds, pooled_prompt_embeds, text_ids, lq_latent)

                # DINOv3-ConvNext DISTS Loss
                loss_Dv3D = net_dv3d(pred_img, hq_img) * args.lambda_Dv3D

                # L1 Loss
                loss_L1 = F.l1_loss(pred_img, hq_img, reduction="mean") * args.lambda_L1

                # Generator Loss (FLUX)
                loss_G = net_disc(pred_img, for_G=True) * args.lambda_GAN

                total_G_loss = loss_LRR + loss_Dv3D + loss_L1 + loss_G

                accelerator.backward(total_G_loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(sr_opt, args.max_grad_norm)

                optimizer_sr.step()
                lr_scheduler_sr.step()
                optimizer_sr.zero_grad()

                fake_img = pred_img.detach()
                # Fake images
                loss_D_fake = net_disc(fake_img, for_real=False) * args.lambda_GAN
                # Real images
                loss_D_real = net_disc(hq_img, for_real=True) * args.lambda_GAN

                total_D_loss = loss_D_real + loss_D_fake

                accelerator.backward(total_D_loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(disc_opt, args.max_grad_norm)

                optimizer_disc.step()
                lr_scheduler_disc.step()
                optimizer_disc.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                if (
                    accelerator.is_main_process
                    and global_step % args.save_img_steps == 0
                ):
                    img_path = os.path.join(args.output_dir, f"img-{global_step}.png")
                    save_imgs = (torch.stack([lq_img[0], pred_img[0], hq_img[0]], dim=0) + 1) / 2
                    save_image(save_imgs.detach(), img_path)
                    logger.info(f"img-{global_step}.png saved!")

                progress_bar.update(1)
                global_step += 1

                if (
                    accelerator.is_main_process
                    or accelerator.distributed_type == DistributedType.DEEPSPEED
                ):
                    if global_step % args.checkpointing_steps == 0:
                        weight_path = os.path.join(
                            args.output_dir, f"weight-{global_step}"
                        )
                        os.makedirs(weight_path, exist_ok=True)
                        unwrap_model(flux_transformer).save_pretrained(weight_path)
                        unwrap_model(lora_vae).encoder.save_pretrained(weight_path)
                        logger.info(f"Saved weight to {weight_path}")

                # Run checkpoint-time eval right after the save. Other ranks wait so they
                # don't race ahead onto the next training batch while rank-0 evaluates.
                if global_step > 0 and global_step % args.checkpointing_steps == 0:
                    accelerator.wait_for_everyone()
                    if eval_enabled and accelerator.is_main_process:
                        _run_checkpoint_eval(global_step)
                    accelerator.wait_for_everyone()

            logs = {
                "loss_LRR": loss_LRR.detach().item(),
                "loss_D_fake": loss_D_fake.detach().item(),
                "loss_D_real": loss_D_real.detach().item(),
                "loss_Dv3D": loss_Dv3D.detach().item(),
                "loss_L1": loss_L1.detach().item(),
                "prompt_dropped": num_dropped,
                "lr": lr_scheduler_sr.get_last_lr()[0],
            }
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break

    # Save the lora layers
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        weight_path = os.path.join(args.output_dir, f"weight-{global_step}")
        os.makedirs(weight_path, exist_ok=True)
        unwrap_model(flux_transformer).save_pretrained(weight_path)
        unwrap_model(lora_vae).encoder.save_pretrained(weight_path)
        logger.info(f"Saved weight to {weight_path}")

    accelerator.wait_for_everyone()
    if eval_enabled and accelerator.is_main_process:
        _run_checkpoint_eval(global_step)
    accelerator.wait_for_everyone()

    accelerator.end_training()


if __name__ == "__main__":
    main()
