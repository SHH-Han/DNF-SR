import os
import sys
import glob
import argparse
from PIL import Image
import torch
from torchvision import transforms
import torchvision.transforms.functional as F
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
from infer.wavelet_color_fix import adain_color_fix, wavelet_color_fix
from infer.omgsr_dual_infer_model import OMGSR_Dual_Infer
from diffusers.training_utils import free_memory
from diffusers import FluxPipeline

DTYPE_MAP = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def _prepare_latent_image_ids(height, width, device, dtype):
    latent_image_ids = torch.zeros(height, width, 3)
    latent_image_ids[..., 1] = latent_image_ids[..., 1] + torch.arange(height)[:, None]
    latent_image_ids[..., 2] = latent_image_ids[..., 2] + torch.arange(width)[None, :]
    h, w, c = latent_image_ids.shape
    latent_image_ids = latent_image_ids.reshape(h * w, c)
    return latent_image_ids.to(device=device, dtype=dtype)


def list_images(path):
    if os.path.isdir(path):
        files = []
        for ext in ("png", "jpg", "jpeg", "webp", "bmp"):
            files += glob.glob(os.path.join(path, f"*.{ext}"))
            files += glob.glob(os.path.join(path, f"*.{ext.upper()}"))
        return sorted(files)
    return [path]


class DualSRPipeline:
    """Loads the DNFSR model + a single prompt, then super-resolves images.

    The model's latent image-ids are built for a square process_size, so a whole
    image is processed in one shot only when it is exactly process_size x
    process_size; anything larger is split into process_size x process_size tiles
    (see OMGSR_Dual_Infer.forward). process_size defaults to the 1024 training res.
    """

    def __init__(self, flux_path, lora_path, prompt,
                 device="cuda:0", weight_dtype=torch.bfloat16,
                 guidance_scale=1.0, mid_timestep=244, seed=42,
                 process_size=1024, align_method="adain"):
        self.device = device
        self.weight_dtype = weight_dtype
        self.process_size = process_size
        self.align_method = align_method
        self.tile_size = process_size // 8
        self.tile_overlap = self.tile_size // 2

        self.omgsr = OMGSR_Dual_Infer(
            flux_path, lora_path, device=device, weight_dtype=weight_dtype,
            guidance_scale=guidance_scale, mid_timestep=mid_timestep, seed=seed)

        # Encode the single prompt once, then free the text encoder.
        text_encoding_pipeline = FluxPipeline.from_pretrained(
            flux_path, transformer=None, vae=None, torch_dtype=weight_dtype
        ).to(device)
        with torch.no_grad():
            self.prompt_embeds, self.pooled_prompt_embeds, self.text_ids = (
                text_encoding_pipeline.encode_prompt(prompt, prompt_2=None)
            )
        del text_encoding_pipeline
        free_memory()

        self.latent_image_ids = _prepare_latent_image_ids(
            (process_size // 8) // 2, (process_size // 8) // 2, device, weight_dtype)

    @torch.no_grad()
    def __call__(self, input_image, upscale):
        """Super-resolve one PIL image by `upscale`x. Returns (output_pil, seconds)."""
        input_image = input_image.convert("RGB")
        ori_width, ori_height = input_image.size
        ps = self.process_size

        # If the upscaled image's short side would be below process_size, first
        # enlarge the LR so that short_side * upscale == process_size, process at
        # that resolution, then shrink the result back to the true target size
        # (ori * upscale) at the end.
        if ori_width * upscale < ps or ori_height * upscale < ps:
            scale = (ps / upscale) / min(ori_width, ori_height)
            input_image = input_image.resize(
                (round(scale * ori_width), round(scale * ori_height)), Image.LANCZOS)

        # Upscale to the processing resolution and snap to a multiple of 8 (VAE stride).
        input_image = input_image.resize(
            (input_image.width * upscale, input_image.height * upscale), Image.LANCZOS)
        new_width = input_image.width - input_image.width % 8
        new_height = input_image.height - input_image.height % 8
        input_image = input_image.resize((new_width, new_height), Image.LANCZOS)

        lq_img = F.to_tensor(input_image).unsqueeze(0).to(
            device=self.device, dtype=self.weight_dtype) * 2 - 1
        output_image, elapsed = self.omgsr(
            lq_img, self.prompt_embeds, self.pooled_prompt_embeds, self.text_ids,
            self.latent_image_ids, self.tile_size, self.tile_overlap)

        output_image = torch.clip(output_image * 0.5 + 0.5, 0, 1).float()
        output_pil = transforms.ToPILImage()(output_image[0].cpu())

        if self.align_method == "adain":
            output_pil = adain_color_fix(target=output_pil, source=input_image)
        elif self.align_method == "wavelet":
            output_pil = wavelet_color_fix(target=output_pil, source=input_image)

        # Always emit at the true target size (ori * upscale).
        target = (ori_width * upscale, ori_height * upscale)
        if output_pil.size != target:
            output_pil = output_pil.resize(target, Image.LANCZOS)
        return output_pil, elapsed


def main(args):
    pipe = DualSRPipeline(
        args.flux_path, args.lora_path, args.prompt,
        device=args.device, weight_dtype=args.weight_dtype,
        guidance_scale=args.guidance_scale, mid_timestep=args.mid_timestep,
        seed=args.seed, process_size=args.process_size, align_method=args.align_method)

    image_names = list_images(args.input_image)
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"There are {len(image_names)} images, upscale={args.upscale}")

    total_time = 0.0
    for image_name in tqdm(image_names):
        output_pil, elapsed = pipe(Image.open(image_name), args.upscale)
        total_time += elapsed
        bname = os.path.splitext(os.path.basename(image_name))[0] + ".png"
        output_pil.save(os.path.join(args.output_dir, bname))

    print(f"Average inference time: {total_time / max(1, len(image_names))}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DNFSR inference (single prompt, single upscale factor)")

    parser.add_argument("--input_image", type=str, required=True,
                        help="Path to an input image, or a directory of images")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to write the super-resolved outputs")
    parser.add_argument("--flux_path", type=str, required=True,
                        help="Path to FLUX.1-Kontext-dev (or HuggingFace repo id)")
    parser.add_argument("--lora_path", type=str, required=True,
                        help="LoRA checkpoint folder (contains flux_adapter/ and vae_encoder_adapter/)")
    parser.add_argument("--prompt", type=str, default="Make this image more realistic and detailed.",
                        help="Text prompt used for every image")
    parser.add_argument("--upscale", type=int, default=4,
                        help="Upscaling factor")
    parser.add_argument("--process_size", type=int, default=1024,
                        help="Per-tile processing resolution (default: 1024, the training resolution)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for VAE latent sampling and diffusion noise")

    parser.add_argument("--device", type=str, default="cuda:0", help="Inference device")
    parser.add_argument("--align_method", type=str, default="adain",
                        choices=["wavelet", "adain", "nofix"], help="Color alignment method")
    parser.add_argument("--weight_dtype", type=str, default="bf16",
                        choices=["fp32", "fp16", "bf16"], help="Weight data type")
    parser.add_argument("--guidance_scale", type=float, default=1.0, help="Guidance scale")
    parser.add_argument("--mid_timestep", type=int, default=244,
                        help="Mid timestep, must match the training-time setting")

    args = parser.parse_args()
    args.weight_dtype = DTYPE_MAP[args.weight_dtype]
    main(args)
