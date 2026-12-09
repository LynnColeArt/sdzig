"""Local SD 1.5 oracle fixtures shared by the image workflow checks."""
import subprocess

import numpy as np
import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizerFast


def components(model, variant=None):
    variant_args = {"variant": variant} if variant else {}
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = CLIPTextConfig.from_pretrained(model / "text_encoder", local_files_only=True)
    cfg.hidden_act = "quick_gelu"
    return dict(
        text_encoder=CLIPTextModel.from_pretrained(model / "text_encoder", config=cfg, **variant_args),
        tokenizer=CLIPTokenizerFast.from_pretrained(model / "tokenizer", model_max_length=77),
        unet=UNet2DConditionModel.from_pretrained(model / "unet", **variant_args),
        vae=AutoencoderKL.from_pretrained(model / "vae", **variant_args),
        scheduler=DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                                steps_offset=1, clip_sample=False, set_alpha_to_one=False),
        safety_checker=None, feature_extractor=None, requires_safety_checker=False,
    )


def noise_draws(shape, seed, draws=2):
    raw = subprocess.check_output(["zig", "run", "-O", "ReleaseFast", "--dep", "sd",
                                   "-Mroot=tests/img2img_noise.zig", "-Msd=src/root.zig",
                                   "--", str(seed), str(np.prod(shape)), str(draws)])
    return np.frombuffer(raw, dtype=np.float32).reshape((draws, *shape)).copy()
