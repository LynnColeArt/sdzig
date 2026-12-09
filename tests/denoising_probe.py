"""Screen causal forecasts of the CFG residual on the nine-channel SD 1.5 inpaint."""
import argparse
import csv
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, DPMSolverMultistepScheduler, StableDiffusionInpaintPipeline

from diffusers_fixture import components
from inpaint_parity import fixtures


CASES = [
    ("a bronze eagle statue", 73),
    ("a carved wooden owl", 211),
    ("a bronze eagle statue", 211),
    ("a carved wooden owl", 73),
]
FORECASTS = ("drop", "hold", "secant", "coarse_secant", "deferred")
METHODS = ("ddim8", "ddim7", "dpmpp7", *FORECASTS)
GUIDANCE_SCALE = 7.5
SKIPS = (4, 6)  # Zero-based, with a full evaluation between skips.


@torch.inference_mode()
def render(pipe, cfg, image, mask, prompt, seed, method, skips=SKIPS, local_errors=None, *, steps=None, negative_prompt="blurry"):
    """Use explicit steps for solver sweeps; skip indices are zero-based on that grid."""
    if steps is None:
        steps = {"reference": 40, "ddim7": 7, "dpmpp7": 7}.get(method, 8)
    if method in ("dpmpp", "dpmpp7"):
        scheduler = DPMSolverMultistepScheduler.from_config(
            cfg, timestep_spacing="trailing", algorithm_type="dpmsolver++", solver_order=2,
        )
    else:
        scheduler = DDIMScheduler.from_config(cfg, timestep_spacing="trailing")
    pipe.scheduler = scheduler
    scheduler.set_timesteps(steps)
    times = scheduler.timesteps.tolist()
    assert times[0] == 999
    log_snr = torch.logit(scheduler.alphas_cumprod.double())[times].tolist()
    alphas = scheduler.alphas_cumprod.double()
    # z=x/sqrt(alpha) takes steps of length sigma_next - sigma in DDIM.
    if method == "deferred":
        a = torch.cat((alphas[times], scheduler.final_alpha_cumprod.double().reshape(1)))
        sigma = ((1 - a) / a).sqrt().tolist()
    forward = pipe.unet.forward
    history = []
    batches = []

    def evaluate(sample, timestep, *, encoder_hidden_states, **kwargs):
        i = len(batches)
        if method in FORECASTS and i in skips:
            positive = forward(sample[1:], timestep, encoder_hidden_states=encoder_hidden_states[1:], **kwargs)[0]
            batches.append(1)
            delta = history[-1][1]
            if method == "drop":
                return (torch.cat((positive, positive)),)
            if method in ("secant", "coarse_secant"):
                earlier, previous = history
                change = previous[1] - earlier[1]
                if method == "coarse_secant":
                    change = F.interpolate(F.avg_pool2d(change, 2), scale_factor=2, mode="nearest")
                ratio = (log_snr[i] - log_snr[previous[0]]) / (log_snr[previous[0]] - log_snr[earlier[0]])
                delta = delta + ratio * change
            return (torch.cat((positive - delta, positive)),)
        result = forward(sample, timestep, encoder_hidden_states=encoder_hidden_states, **kwargs)
        batches.append(sample.shape[0])
        if method in FORECASTS or local_errors is not None:
            negative, positive = result[0].chunk(2)
            delta = positive - negative
            if local_errors is not None and history:
                # DDIM at eta=0 is affine in epsilon. This is the local latent
                # RMS error from holding the previous CFG residual on this step.
                a = alphas[times[i]]
                b = alphas[times[i + 1]] if i + 1 < steps else scheduler.final_alpha_cumprod
                gain = ((1 - b).sqrt() - (b / a).sqrt() * (1 - a).sqrt()).abs().item()
                local_errors[i] = (GUIDANCE_SCALE - 1) * gain * (delta - history[-1][1]).square().mean().sqrt()
            if method == "deferred" and i - 1 in skips:
                # Interpolate the missed residual between two measured endpoints.
                # Pay the missing z increment by adjusting this step's guidance.
                last, old_delta = history[-1]
                missed = i - 1
                fraction = (sigma[missed] - sigma[last]) / (sigma[i] - sigma[last])
                ratio = (sigma[i] - sigma[missed]) / (sigma[i + 1] - sigma[i])
                correction = (fraction * ratio) * (delta - old_delta)
                result = (torch.cat((negative - correction, positive)),)
            history.append((i, delta))
            del history[:-2]
        return result

    generator = torch.Generator(device="cuda").manual_seed(seed)
    with patch.object(pipe.unet, "forward", evaluate):
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = pipe(prompt=prompt, negative_prompt=negative_prompt, image=image, mask_image=mask,
                      height=512, width=512, strength=1.0, guidance_scale=GUIDANCE_SCALE,
                      num_inference_steps=steps, generator=generator).images[0]
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    expected = [1 if method in FORECASTS and i in skips else 2 for i in range(steps)]
    assert batches == expected
    return np.asarray(output, dtype=np.int16), sum(batches), seconds


def map_skips(pipe, cfg, image, mask, dest):
    """Pick a single hold step on two cases and lock it before two fresh cases."""
    selected = np.asarray(mask) >= 128
    calibration = CASES[:2]
    validation = [("a blue porcelain teapot", 487), ("a red fox in snow", 991)]
    worst = np.zeros(8)
    chosen = None
    with (dest / "single-skips.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("split", "prompt", "seed", "step", "local_latent_rms", "masked_mae_vs_ddim8"))
        for index, (prompt, seed) in enumerate(calibration + validation):
            if index == len(calibration):
                chosen = int(np.argmin(worst[1:])) + 1
                print(f"Locked step {chosen} for validation (zero-based)", flush=True)
            local = {}
            target, _, _ = render(pipe, cfg, image, mask, prompt, seed, "ddim8", local_errors=local)
            for i in range(1, 8) if chosen is None else (chosen,):
                rgb, count, _ = render(pipe, cfg, image, mask, prompt, seed, "hold", skips=(i,))
                assert count == 15
                mae = np.abs(rgb[selected] - target[selected]).mean()
                if chosen is None:
                    worst[i] = max(worst[i], mae)
                writer.writerow(("calibration" if chosen is None else "validation", prompt, seed, i,
                                 f"{local[i].item():.7f}", f"{mae:.5f}"))
            out.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--map-skips", action="store_true", help="Measure single-step interventions separately")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    image, mask = fixtures(args.dest, 512)
    selected = np.asarray(mask) >= 128
    pipe = StableDiffusionInpaintPipeline(**components(args.model, variant="fp16")).to("cuda", torch.float32)
    assert pipe.unet.config.in_channels == 9
    pipe.set_progress_bar_config(disable=True)
    cfg = DDIMScheduler.from_pretrained(args.model / "scheduler").config
    if args.map_skips:
        map_skips(pipe, cfg, image, mask, args.dest)
        return
    render(pipe, cfg, image, mask, *CASES[0], "hold")  # Warm both batch shapes.
    with (args.dest / "scores.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("prompt", "seed", "method", "branch_evals", "seconds", "mae_vs_ddim8", "mae_vs_ddim40"))
        for index, (prompt, seed) in enumerate(CASES):
            runs = {}
            for method in ("reference", *METHODS[index:], *METHODS[:index]):
                runs[method] = render(pipe, cfg, image, mask, prompt, seed, method)
            for method in METHODS:
                rgb, evaluations, seconds = runs[method]
                errors = [np.abs(rgb[selected] - runs[ref][0][selected]).mean() for ref in ("ddim8", "reference")]
                writer.writerow((prompt, seed, method, evaluations, f"{seconds:.4f}", *(f"{x:.5f}" for x in errors)))
            out.flush()
            print(f"Completed {prompt}, seed {seed}", flush=True)


if __name__ == "__main__":
    main()
