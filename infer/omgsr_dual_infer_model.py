import sys
from typing import Callable
import torch
import os
import time
import torch
from peft import PeftModel
from diffusers import AutoencoderKL, FluxTransformer2DModel
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
from infer.vaehook import VAEHook
import math
import numpy as np

# 与 train/train_dual.py 对齐的推理:
# - 单步预测沿 sequence 维拼 [lq_latent, lq_latent](FLUX.1-Kontext-dev 双图输入风格)
# - 第二段 img_ids 的第 0 维(scale 轴)置 1,表示参考图
# - 取输出前一半作为速度场,做一步 Euler 更新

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

def _make_dual_img_ids(latent_image_ids: torch.Tensor) -> torch.Tensor:
    """复现训练里的 cat([latent_image_ids, latent_image_ids_edit], dim=0)"""
    latent_image_ids_edit = latent_image_ids.clone()
    latent_image_ids_edit[..., 0] = 1
    return torch.cat([latent_image_ids, latent_image_ids_edit], dim=0)


class OMGSR_Dual_Infer(torch.nn.Module):
    def __init__(self, flux_path, lora_path, device, weight_dtype=torch.bfloat16, mid_timestep=244, guidance_scale=1.0, seed=42):
        super().__init__()
        vae = AutoencoderKL.from_pretrained(
            flux_path,
            subfolder="vae",
        )
        flux_transformer = FluxTransformer2DModel.from_pretrained(
            flux_path,
            subfolder="transformer",
        )

        vae.requires_grad_(False)
        flux_transformer.requires_grad_(False)

        vae.to(device=device, dtype=weight_dtype)
        flux_transformer.to(dtype=weight_dtype, device=device)

        print("Loading adapers...")
        flux_transformer = PeftModel.from_pretrained(flux_transformer, os.path.join(lora_path, "flux_adapter"), is_trainable=False)
        vae.encoder = PeftModel.from_pretrained(vae.encoder, os.path.join(lora_path, "vae_encoder_adapter"), is_trainable=False)
        flux_transformer.merge_and_unload()
        vae.encoder.merge_and_unload()
        self.vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
        self.guidance_scale = guidance_scale
        self.mid_timestep = mid_timestep
        self.weight_dtype = weight_dtype

        flux_timesteps = get_flux_setting_timesteps()
        self.t_curr = flux_timesteps[-(self.mid_timestep + 1)]
        self.t_prev = flux_timesteps[-1]   # 0.0
        print(f"Current One mid-timestep settings: {mid_timestep}")
        vae.eval()
        flux_transformer.eval()
        self.vae = vae
        self.flux_transformer = flux_transformer
        self.device = device
        self.seed = seed

    def _init_tiled_vae(
            self,
            encoder_tile_size = 256,
            decoder_tile_size = 256,
            fast_decoder = False,
            fast_encoder = False,
            color_fix = False,
            vae_to_gpu = True):
        if not hasattr(self.vae.encoder, 'original_forward'):
            setattr(self.vae.encoder, 'original_forward', self.vae.encoder.forward)
        if not hasattr(self.vae.decoder, 'original_forward'):
            setattr(self.vae.decoder, 'original_forward', self.vae.decoder.forward)

        encoder = self.vae.encoder
        decoder = self.vae.decoder

        self.vae.encoder.forward = VAEHook(
            encoder, encoder_tile_size, is_decoder=False, fast_decoder=fast_decoder, fast_encoder=fast_encoder, color_fix=color_fix, to_gpu=vae_to_gpu)
        self.vae.decoder.forward = VAEHook(
            decoder, decoder_tile_size, is_decoder=True, fast_decoder=fast_decoder, fast_encoder=fast_encoder, color_fix=color_fix, to_gpu=vae_to_gpu)

    def _gaussian_weights(self, tile_width, tile_height, nbatches):
        from numpy import pi, exp, sqrt
        import numpy as np

        latent_width = tile_width
        latent_height = tile_height

        var = 0.01
        midpoint = (latent_width - 1) / 2
        x_probs = [exp(-(x-midpoint)*(x-midpoint)/(latent_width*latent_width)/(2*var)) / sqrt(2*pi*var) for x in range(latent_width)]
        midpoint = latent_height / 2
        y_probs = [exp(-(y-midpoint)*(y-midpoint)/(latent_height*latent_height)/(2*var)) / sqrt(2*pi*var) for y in range(latent_height)]

        weights = np.outer(y_probs, x_probs)
        return torch.tile(torch.tensor(weights, device=self.device), (nbatches, 16, 1, 1))

    def _run_dual_transformer(self, lq_latent_noise_packed, lq_latent_packed,
                              prompt_embeds, pooled_prompt_embeds, text_ids, latent_image_ids):
        """单次 transformer 调用,沿 seq 维拼接 [lq_latent_noise, lq_latent](与 train_dual.py 一致),返回前半段速度场"""
        bsz = lq_latent_packed.shape[0]
        guidance_vec = torch.full(
            (bsz,),
            self.guidance_scale,
            device=lq_latent_packed.device,
            dtype=self.flux_transformer.dtype,
        )

        lq_latent_dual = torch.cat([lq_latent_noise_packed, lq_latent_packed], dim=1)
        latent_image_ids_dual = _make_dual_img_ids(latent_image_ids)

        model_pred = self.flux_transformer(
            hidden_states=lq_latent_dual,
            timestep=torch.tensor([self.t_curr], device=lq_latent_packed.device),
            guidance=guidance_vec,
            pooled_projections=pooled_prompt_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=latent_image_ids_dual,
            return_dict=False,
        )[0]

        # 训练时取前半段作为对 lq_latent_noise 的速度预测
        return model_pred[:, :lq_latent_noise_packed.shape[1]]

    def _add_noise(self, lq_latent: torch.Tensor) -> torch.Tensor:
        """复现 train_dual.py 的 lq_latent_noise = (1-sigma_t)*lq_latent + sigma_t*noise"""
        gen = torch.Generator(device=lq_latent.device).manual_seed(self.seed)
        noise = torch.empty_like(lq_latent).normal_(generator=gen)
        return (1 - self.t_curr) * lq_latent + self.t_curr * noise

    def _forward_no_tile(self, lq_latent, prompt_embeds, pooled_prompt_embeds, text_ids, latent_image_ids):
        bsz, c, h, w = lq_latent.shape

        # 训练对齐:Euler 起点是 lq_latent_noise,不是 lq_latent
        lq_latent_noise = self._add_noise(lq_latent)

        lq_latent_packed = _pack_latents(
            lq_latent,
            batch_size=bsz,
            num_channels_latents=c,
            height=h,
            width=w,
        )
        lq_latent_noise_packed = _pack_latents(
            lq_latent_noise,
            batch_size=bsz,
            num_channels_latents=c,
            height=h,
            width=w,
        )

        model_pred = self._run_dual_transformer(
            lq_latent_noise_packed, lq_latent_packed,
            prompt_embeds, pooled_prompt_embeds, text_ids, latent_image_ids,
        )

        # 一步 Euler:t_curr -> t_prev (=0),起点是 lq_latent_noise(对齐训练)
        lq_latent_pred = lq_latent_noise_packed + (self.t_prev - self.t_curr) * model_pred

        lq_latent_pred = _unpack_latents(
            lq_latent_pred,
            height=h * self.vae_scale_factor,
            width=w * self.vae_scale_factor,
            vae_scale_factor=self.vae_scale_factor,
        )
        lq_latent_pred = (lq_latent_pred / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        pred_img = self.vae.decode(lq_latent_pred.to(self.vae.dtype), return_dict=False)[0]
        return pred_img

    def _forward_tile(self, lq_latent, prompt_embeds, pooled_prompt_embeds, text_ids, latent_image_ids, tile_size, tile_overlap):
        _, _, h, w = lq_latent.shape
        tile_size = min(tile_size, min(h, w))
        tile_weights = self._gaussian_weights(tile_size, tile_size, 1)

        # 整张图先采一次 noise(保证 tile 边界连续),再切 tile
        lq_latent_noise = self._add_noise(lq_latent)

        grid_rows = 0
        cur_x = 0
        while cur_x < lq_latent.size(-1):
            cur_x = max(grid_rows * tile_size-tile_overlap * grid_rows, 0)+tile_size
            grid_rows += 1

        grid_cols = 0
        cur_y = 0
        while cur_y < lq_latent.size(-2):
            cur_y = max(grid_cols * tile_size-tile_overlap * grid_cols, 0)+tile_size
            grid_cols += 1

        input_list = []
        noise_input_list = []
        noise_preds = []
        for row in range(grid_rows):
            for col in range(grid_cols):
                if col < grid_cols-1 or row < grid_rows-1:
                    ofs_x = max(row * tile_size-tile_overlap * row, 0)
                    ofs_y = max(col * tile_size-tile_overlap * col, 0)
                if row == grid_rows-1:
                    ofs_x = w - tile_size
                if col == grid_cols-1:
                    ofs_y = h - tile_size

                input_start_x = ofs_x
                input_end_x = ofs_x + tile_size
                input_start_y = ofs_y
                input_end_y = ofs_y + tile_size

                input_tile = lq_latent[:, :, input_start_y:input_end_y, input_start_x:input_end_x]
                noise_input_tile = lq_latent_noise[:, :, input_start_y:input_end_y, input_start_x:input_end_x]
                input_list.append(input_tile)
                noise_input_list.append(noise_input_tile)

                if len(input_list) == 1 or col == grid_cols-1:
                    input_list_t = torch.cat(input_list, dim=0)
                    noise_input_list_t = torch.cat(noise_input_list, dim=0)
                    bsz, c, ht, wt = input_list_t.shape
                    input_list_t_packed = _pack_latents(
                        input_list_t,
                        batch_size=bsz,
                        num_channels_latents=c,
                        height=ht,
                        width=wt,
                    )
                    noise_input_list_t_packed = _pack_latents(
                        noise_input_list_t,
                        batch_size=bsz,
                        num_channels_latents=c,
                        height=ht,
                        width=wt,
                    )

                    # 每个 tile 都送 [noisy_tile, clean_tile] 到 transformer(对齐训练)
                    model_out = self._run_dual_transformer(
                        noise_input_list_t_packed, input_list_t_packed,
                        prompt_embeds, pooled_prompt_embeds, text_ids, latent_image_ids,
                    )

                    model_out = _unpack_latents(
                        model_out,
                        height=ht * self.vae_scale_factor,
                        width=wt * self.vae_scale_factor,
                        vae_scale_factor=self.vae_scale_factor,
                    )
                    input_list = []
                    noise_input_list = []
                noise_preds.append(model_out)

        noise_pred = torch.zeros(lq_latent.shape, device=lq_latent.device)
        contributors = torch.zeros(lq_latent.shape, device=lq_latent.device)
        for row in range(grid_rows):
            for col in range(grid_cols):
                if col < grid_cols-1 or row < grid_rows-1:
                    ofs_x = max(row * tile_size-tile_overlap * row, 0)
                    ofs_y = max(col * tile_size-tile_overlap * col, 0)
                if row == grid_rows-1:
                    ofs_x = w - tile_size
                if col == grid_cols-1:
                    ofs_y = h - tile_size

                input_start_x = ofs_x
                input_end_x = ofs_x + tile_size
                input_start_y = ofs_y
                input_end_y = ofs_y + tile_size
                noise_pred[:, :, input_start_y:input_end_y, input_start_x:input_end_x] += noise_preds[row*grid_cols + col] * tile_weights
                contributors[:, :, input_start_y:input_end_y, input_start_x:input_end_x] += tile_weights

        noise_pred /= contributors
        model_pred = noise_pred
        # Euler 起点改为 lq_latent_noise(对齐训练)
        lq_latent_pred = lq_latent_noise + (self.t_prev - self.t_curr) * model_pred
        lq_latent_pred = (lq_latent_pred / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        pred_img = self.vae.decode(lq_latent_pred.to(self.vae.dtype), return_dict=False)[0]

        return pred_img

    def forward(self, lq_img, prompt_embeds, pooled_prompt_embeds, text_ids, latent_image_ids, tile_size, tile_overlap):
        torch.cuda.synchronize()
        start_time = time.time()
        lq_latent = encode_images(lq_img.to(self.vae.dtype), self.vae, self.weight_dtype)
        _, _, h, w = lq_latent.shape
        if h * w <= tile_size * tile_size:
            print(f"[Tiled Latent]: the input size is tiny and unnecessary to tile.")
            pred_img = self._forward_no_tile(lq_latent, prompt_embeds, pooled_prompt_embeds, text_ids, latent_image_ids)
        else:
            print(f"[Tiled Latent]: the input size is {lq_img.shape[-2]}x{lq_img.shape[-1]}, need to tiled")
            pred_img = self._forward_tile(lq_latent, prompt_embeds, pooled_prompt_embeds, text_ids, latent_image_ids, tile_size, tile_overlap)
        torch.cuda.synchronize()
        t = time.time() - start_time
        print(f"Inference time per image: {t}s")
        return pred_img, t
