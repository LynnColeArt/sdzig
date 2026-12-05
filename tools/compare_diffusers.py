"""Compare a local SD 1.5 Diffusers checkpoint with the sdzig CLI on identical noise."""
import argparse
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sdzig", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    root = args.checkpoint.resolve()
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    prompt = "a photo of an astronaut riding a horse on mars"
    seed, guidance = 42, 7.5
    tokenizer_dir = root / "tokenizer"
    tokenizer = CLIPTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    encoder = CLIPTextModel.from_pretrained(root / "text_encoder", local_files_only=True).float().eval()
    if encoder.config.hidden_act != "quick_gelu":
        raise ValueError("Expected the published SD 1.5 QuickGELU text encoder configuration")
    pipe = StableDiffusionPipeline(
        unet=UNet2DConditionModel.from_pretrained(root / "unet", local_files_only=True).float(),
        vae=AutoencoderKL.from_pretrained(root / "vae", local_files_only=True).float(),
        text_encoder=encoder, tokenizer=tokenizer, safety_checker=None, feature_extractor=None,
        requires_safety_checker=False, scheduler=DDIMScheduler(
            beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", steps_offset=1,
            clip_sample=False, set_alpha_to_one=False, timestep_spacing="leading"))
    noise = torch.randn((1, 4, args.height // 8, args.width // 8),
                        generator=torch.Generator().manual_seed(seed))
    noise.numpy().tofile(output / "noise.f32")
    reference_latent = None

    def capture(_pipe, step, _time, state):
        nonlocal reference_latent
        if step == args.steps - 1:
            reference_latent = state["latents"].cpu().numpy().flatten()
        return state

    with torch.inference_mode():
        ids = tokenizer(prompt, return_tensors="pt", padding="max_length", max_length=77,
                        truncation=True).input_ids
        embedding = encoder(ids).last_hidden_state.numpy().flatten()
        reference = pipe(prompt=prompt, height=args.height, width=args.width, latents=noise,
                         num_inference_steps=args.steps, guidance_scale=guidance,
                         callback_on_step_end=capture).images[0]
    reference.save(output / "reference.png")
    vocab = tokenizer_dir / "tokenizer.json"
    if not vocab.exists():
        vocab = tokenizer_dir / "vocab.json"
    env = dict(os.environ, SDZIG_LOAD_INIT_LATENT=str(output / "noise.f32"),
               SDZIG_DBG_EMB=str(output / "embedding.f32"), SDZIG_DBG_LATENT=str(output / "latent.f32"))
    subprocess.run([args.sdzig.resolve(), root, vocab, prompt, output / "sdzig.ppm", str(args.steps),
                    str(args.width), str(args.height), str(seed), str(guidance)], check=True, env=env)
    actual = np.asarray(Image.open(output / "sdzig.ppm"))
    emb_error = np.abs(np.fromfile(output / "embedding.f32", "<f4") - embedding).max()
    latent_error = np.abs(np.fromfile(output / "latent.f32", "<f4") - reference_latent)
    corr = np.corrcoef(actual.ravel(), np.asarray(reference).ravel())[0, 1]
    print(f"Embedding max {emb_error:.7g}, latent mean {latent_error.mean():.7g}, "
          f"latent max {latent_error.max():.7g}, RGB correlation {corr:.7f}")
    if not (emb_error < 0.001 and np.all(np.isfinite(latent_error)) and corr > 0.98):
        raise SystemExit("Reference comparison outside tolerance")


if __name__ == "__main__":
    main()
