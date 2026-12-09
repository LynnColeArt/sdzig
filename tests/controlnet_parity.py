"""From the repo root: python tests/controlnet_parity.py MODEL_DIR CONTROL_DIR PLUGIN OUTPUT_DIR."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
from PIL import Image, ImageDraw

from diffusers_fixture import components, noise_draws

model, control, plugin, dest = map(Path, sys.argv[1:])
dest.mkdir(parents=True, exist_ok=True)
w, h, steps, seed = 128, 96, 4, 42
hint = Image.new("RGB", (w, h))
pen = ImageDraw.Draw(hint)
pen.ellipse((30, 15, 96, 81), outline="white", width=2)
pen.line((0, 75, 128, 45), fill="white", width=2)
hint.save(dest / "hint.ppm")
prompt = "a stained glass sunset"
base_args = [model, model / "tokenizer" / "tokenizer.json", prompt]
options = [str(seed), "7.5", "blurry"]
for backend in ["cpu", "4070"]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SDZIG_")}
    if backend == "4070":
        env["SDZIG_GPU_PLUGIN"] = str(plugin.resolve())
    for scale in (0, 1):
        path = dest / f"control-{backend}-{scale}.ppm"
        with path.with_suffix(".log").open("w") as log:
            subprocess.run(["zig-out/bin/sdzig", "controlnet", *base_args, dest/"hint.ppm",
                            control, path, str(scale), str(steps), *options], check=True, stderr=log, env=env)
    text_path = dest / f"plain-{backend}.ppm"
    subprocess.run(["zig-out/bin/sdzig", *base_args, text_path, str(steps), str(w), str(h), *options],
                   env=env, check=True, stderr=subprocess.DEVNULL)
    assert text_path.read_bytes() == (dest / f"control-{backend}-0.ppm").read_bytes()
    assert text_path.read_bytes() != (dest / f"control-{backend}-1.ppm").read_bytes()
variant = {} if (control / "diffusion_pytorch_model.safetensors").exists() else {"variant": "fp16"}
pipe = StableDiffusionControlNetPipeline(controlnet=ControlNetModel.from_pretrained(control, **variant),
                                         **components(model)).to("cuda")
z = noise_draws((1, 4, h//8, w//8), seed)[0]
with torch.inference_mode():
    ref = pipe(prompt, image=hint, width=w, height=h, num_inference_steps=steps, latents=torch.from_numpy(z).cuda(),
               guidance_scale=7.5, negative_prompt="blurry", controlnet_conditioning_scale=1.0).images[0]
ref.save(dest / "control-diffusers.png")
for backend in ("cpu", "4070"):
    target = np.asarray(ref, dtype=float)
    arr = np.asarray(Image.open(dest / f"control-{backend}-1.ppm"))
    corr = np.corrcoef(arr.ravel(), target.ravel())[0, 1]
    mae = np.abs(arr-target).mean()
    print(f"{backend} r={corr:.8f} RGB8_MAE={mae:.4f}", flush=True)
    assert corr > 0.999 and mae < 1.0
