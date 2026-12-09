"""From the repo root: python tests/img2img_parity.py MODEL_DIR PLUGIN OUTPUT_DIR."""
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionImg2ImgPipeline, UNet2DConditionModel
from diffusers.models.autoencoders import vae as vae_module
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion_img2img as img_module
from PIL import Image
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizerFast

model, plugin, dest = map(Path, sys.argv[1:])
dest.mkdir(parents=True, exist_ok=True)
w, h, steps, seed = 128, 96, 4, 42
y, x = np.mgrid[:h, :w]
source = np.uint8(np.stack((2*x, 255*y/(h-1), 40+150*((x//20+y//18)%2)), axis=-1))
image = Image.fromarray(source)
image.save(dest / "source.ppm")
prompt = "a stained glass sunset"
tokenizer_path = model / "tokenizer" / "tokenizer.json"
native = {}
for backend in ("cpu", "4070"):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("SDZIG_"):
            del env[key]
    if backend == "4070":
        env["SDZIG_GPU_PLUGIN"] = str(plugin.resolve())
    for strength in (0, 0.25, 0.5, 1):
        path = dest / f"{backend}-{strength}.ppm"
        args = ["zig-out/bin/sdzig", "img2img", model, tokenizer_path, prompt,
                dest / "source.ppm", path, str(strength), str(steps), str(seed), "7.5", "blurry"]
        result = subprocess.run(args, env=env, stderr=subprocess.PIPE, text=True)
        (dest / f"{backend}-{strength}.log").write_text(result.stderr)
        result.check_returncode()
        assert result.stderr.count("[timing] unet step") == int(steps*strength)
        arr = np.asarray(Image.open(path))
        assert arr.shape == source.shape
        if strength == 0:
            assert np.array_equal(arr, source)
        native[backend, strength] = arr
torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
cfg = CLIPTextConfig.from_pretrained(model / "text_encoder", local_files_only=True)
cfg.hidden_act = "quick_gelu"
pipe = StableDiffusionImg2ImgPipeline(
    text_encoder=CLIPTextModel.from_pretrained(model / "text_encoder", config=cfg),
    tokenizer=CLIPTokenizerFast.from_pretrained(model / "tokenizer", model_max_length=77),
    unet=UNet2DConditionModel.from_pretrained(model / "unet"),
    vae=AutoencoderKL.from_pretrained(model / "vae"),
    scheduler=DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                            steps_offset=1, clip_sample=False, set_alpha_to_one=False),
    safety_checker=None, feature_extractor=None, requires_safety_checker=False,
).to("cuda")
pipe.set_progress_bar_config(disable=True)
shape = (1, 4, h//8, w//8)
raw = subprocess.check_output(["zig", "run", "-O", "ReleaseFast", "--dep", "sd",
                               "-Mroot=tests/img2img_noise.zig", "-Msd=src/root.zig",
                               "--", str(seed), str(np.prod(shape))])
samples = np.frombuffer(raw, dtype=np.float32).reshape((2, *shape)).copy()
def draw(index):
    def fixed(shape, *, device, dtype, **kwargs):
        assert tuple(shape) == tuple(samples[index].shape)
        return torch.from_numpy(samples[index]).to(device=device, dtype=dtype)
    return fixed
for strength in (0.25, 0.5, 1):
    with torch.inference_mode(), patch.object(vae_module, "randn_tensor", draw(0)) as _, \
            patch.object(img_module, "randn_tensor", draw(1)):
        ref = pipe(prompt, image=image, strength=strength, num_inference_steps=steps,
                   guidance_scale=7.5, negative_prompt="blurry").images[0]
    ref.save(dest / f"diffusers-{strength}.png")
    target = np.asarray(ref, dtype=float)
    for backend in ("cpu", "4070"):
        arr = native[backend, strength]
        corr = np.corrcoef(target.ravel(), arr.ravel())[0, 1]
        mae = np.abs(arr-target).mean()
        print(f"{backend:4} strength={strength} r={corr:.8f} RGB8_MAE={mae:.4f}", flush=True)
        assert corr > 0.999 and mae < 1.0
