"""Extract the benchmark's SD 1.5 graph and match either or both DDIM boundaries."""

import argparse
import ast
import math
from pathlib import Path
import re


def replace_once(program, old, new):
    if program.count(old) != 1:
        raise ValueError(f"expected one {old!r} in the benchmark graph")
    return program.replace(old, new)


def align(log, boundaries):
    graph = re.search(
        r"(?ms)^# version: .*?^    return \{image = image, latent = latent\}\n\}",
        log,
    )
    if not graph:
        raise ValueError("missing SD 1.5 generation program in benchmark log")
    program = graph[0]
    schedule = re.search(r"(?m)^    custom_sigmas = (\[[^\n]+\])$", program)
    if not schedule:
        raise ValueError("expected a custom sigma schedule")
    sigmas = ast.literal_eval(schedule[1])
    if boundaries in ("start", "both"):
        # The denoiser divides its input by sqrt(1 + sigma^2).
        noise = "tensor::randn_like(base, rng = rng)"
        program = replace_once(
            program,
            f"add_noise(guided, base, {noise}, sigma = sigmas[0])",
            f"tensor::mul({noise}, {math.sqrt(1 + sigmas[0] ** 2)})",
        )
    if boundaries in ("end", "both"):
        # Diffusers set_alpha_to_one=False returns the normalized latent at t=0.
        alpha0 = 1 - 0.00085
        sigmas[-1] = math.sqrt((1 - alpha0) / alpha0)
        program = replace_once(program, schedule[0], f"    custom_sigmas = {sigmas}")
        program = replace_once(
            program,
            "unet_to_vae_latents(vae, latent)",
            f"unet_to_vae_latents(vae, tensor::mul(latent, {math.sqrt(alpha0)}))",
        )
    return program


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("boundaries", choices=("stock", "start", "end", "both"))
    args = parser.parse_args()
    print(align(args.log.read_text(), args.boundaries))
