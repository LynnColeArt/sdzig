"""Run from the repository root. See --help for prerequisites and arguments."""
from collections import defaultdict
from contextlib import ExitStack
import argparse
import json
import re
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw


def fixtures(dest, size):
    image = Image.open(".ref/hd_eagle_512.png").convert("RGB").resize((size, size))
    mask = Image.new("L", (size, size))
    box = tuple(v * size // 512 for v in (95, 69, 413, 383))
    ImageDraw.Draw(mask).ellipse(box, fill=255)
    image.save(dest / "source.ppm")
    mask.save(dest / "mask.pgm")
    return image, mask


def native(args, backend):
    binary = args.dest / "bench"
    subprocess.run(["zig", "build-exe", "-O", "ReleaseFast", "--dep", "sd",
                    "-Mroot=tests/inpaint_bench.zig", "-Msd=src/root.zig", "-lc",
                    f"-femit-bin={binary}"], check=True)
    log = args.dest / f"sdzig-{backend}.log"
    with log.open("w") as output:
        subprocess.run([binary.resolve(), args.model, args.model/"tokenizer/vocab.json",
                        "cpu" if backend == "cpu" else args.plugin.resolve(),
                        args.dest/"source.ppm", args.dest/"mask.pgm", args.dest/f"sdzig-{backend}.ppm",
                        str(args.steps), str(args.strength), str(1+args.repeats)], stderr=output, check=True)


def timed_cuda_call(fn, spans, label):
    import torch

    def run(*args, **kwargs):
        key = label(*args, **kwargs) if callable(label) else label
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = fn(*args, **kwargs)
        end.record()
        spans[key].append((start, end))
        return result
    return run


def profile_cuda_stages(pipe, stack, events):
    for name, obj, attr in (("encode", pipe, "_encode_vae_image"),
                            ("unet", pipe.unet, "forward"), ("decode", pipe.vae, "decode")):
        stack.enter_context(patch.object(obj, attr, timed_cuda_call(getattr(obj, attr), events, name)))


def profile_unet(pipe, options):
    """Separate diagnostic pass. Accumulate CUDA event spans over both guidance branches."""
    import torch
    import torch.nn.functional as F

    spans = defaultdict(list)

    def attention_shape(query, key, value, *args, **kwargs):
        return f"attention q={query.shape[-2]} k={key.shape[-2]} width={query.shape[-1]}"

    def convolution_shape(module):
        def label(input):
            h, w = input.shape[-2:]
            return (f"conv3 {h}x{w} {module.in_channels}->{module.out_channels} "
                    f"stride={module.stride[0]} pad={module.padding[0]}")
        return label

    unet = pipe.unet.forward
    sdpa = timed_cuda_call(F.scaled_dot_product_attention, spans, attention_shape)

    def forward(*args, **kwargs):
        with patch.object(F, "scaled_dot_product_attention", sdpa):
            return unet(*args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(pipe.unet, "forward", forward))
        for name, module in pipe.unet.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                label = convolution_shape(module) if module.kernel_size == (3, 3) else f"conv{module.kernel_size[0]}"
            elif isinstance(module, torch.nn.Linear):
                label = "geglu_projection" if name.endswith("ff.net.0.proj") else "linear"
            else:
                continue
            stack.enter_context(patch.object(module, "forward", timed_cuda_call(module.forward, spans, label)))
        pipe(**options, generator=torch.Generator(device="cuda").manual_seed(73))
    torch.cuda.synchronize()
    results = {k: dict(calls=len(v), seconds=sum(a.elapsed_time(b) for a, b in v)/1000)
               for k, v in spans.items()}
    conv3 = [v for k, v in results.items() if k.startswith("conv3 ")]
    results["conv3"] = {field: sum(v[field] for v in conv3) for field in ("calls", "seconds")}
    return results


def reference(args, backend, image, mask):
    import torch
    from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline
    from diffusers.models.autoencoders import vae
    from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion_inpaint as inpaint
    from diffusers_fixture import components, noise_draws

    device = "cpu" if backend == "cpu" else "cuda"
    params = components(args.model, variant="fp16")
    params["scheduler"] = DDIMScheduler.from_pretrained(args.model/"scheduler")
    torch.set_num_threads(12)
    pipe = StableDiffusionInpaintPipeline(**params).to(device, torch.float32)
    assert pipe.unet.config.in_channels == 9
    pipe.set_progress_bar_config(disable=True)
    options = dict(prompt="a bronze eagle statue", negative_prompt="blurry", image=image, mask_image=mask,
                   height=args.size, width=args.size, num_inference_steps=args.steps,
                   strength=args.strength, guidance_scale=7.5)
    shape = (1, 4, args.size//8, args.size//8)
    # At strength one, only scheduler noise and masked-image posterior are
    # sampled. Partial strength samples the source-image posterior first.
    full = args.strength == 1
    draws = noise_draws(shape, 73, 2 if full else 3)
    def replay(indices):
        indices = iter(indices)
        def take(shape, *, device, dtype, **kwargs):
            sample = draws[next(indices)]
            assert tuple(shape) == sample.shape
            return torch.from_numpy(sample).to(device=device, dtype=dtype)
        return take

    with torch.inference_mode():
        with patch.object(inpaint, "randn_tensor", replay([0 if full else 1])), \
                patch.object(vae, "randn_tensor", replay([1] if full else [0, 2])):
            raw = pipe(**options).images[0]
        raw.save(args.dest/f"diffusers-{backend}.png")
        seconds = []
        stage_runs = []
        with ExitStack() as stack:
            events = {name: [] for name in ("encode", "unet", "decode")}
            if args.profile_stages and device == "cuda":
                profile_cuda_stages(pipe, stack, events)
            for _ in range(args.repeats):
                generator = torch.Generator(device=device).manual_seed(73)
                if device == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                result = pipe(**options, generator=generator).images[0]
                Image.composite(result, image, mask)
                if device == "cuda":
                    torch.cuda.synchronize()
                seconds.append(time.perf_counter() - start)
                if args.profile_stages and device == "cuda":
                    stage_runs.append({name: sum(a.elapsed_time(b) for a, b in spans)/1000
                                       for name, spans in events.items()})
                    for spans in events.values():
                        spans.clear()
        if stage_runs:
            (args.dest/"diffusers-4070-stages.json").write_text(json.dumps(stage_runs, indent=2))
        if args.profile_unet and device == "cuda":
            (args.dest/"diffusers-unet-ops.json").write_text(json.dumps(profile_unet(pipe, options), indent=2))
    (args.dest/f"diffusers-{backend}.json").write_text(json.dumps(seconds))


def native_stages(log):
    runs = []
    for image in re.split(r"^image_ms \d+$", log, flags=re.M)[:-1]:
        def timings(label):
            return [int(ms) / 1000 for ms in re.findall(r"^\[timing\] " + label + r": (\d+)ms$", image, re.M)]
        encode, unet, decode = timings("vae encode"), timings(r"unet step \d+"), timings("vae decode")
        if not (encode and unet and decode):
            raise ValueError("Missing native VAE or UNet timing in completed image")
        runs.append(dict(encode=sum(encode), unet=sum(unet), decode=sum(decode)))
    return runs[1:]  # Exclude warm-up, as for the image timer.


def report(args, backend, image, mask):
    ref = np.asarray(Image.open(args.dest/f"diffusers-{backend}.png"), dtype=np.float64)
    got = np.asarray(Image.open(args.dest/f"sdzig-{backend}.ppm"), dtype=np.float64)
    selected = np.asarray(mask) >= 128
    assert np.array_equal(got[~selected], np.asarray(image)[~selected])
    assert np.any(got[selected] != np.asarray(image)[selected])
    a, b = got[selected].ravel(), ref[selected].ravel()
    err = np.abs(a - b)
    log = (args.dest/f"sdzig-{backend}.log").read_text()
    native_ms = re.findall(r"^image_ms (\d+)$", log, re.M)
    times = dict(sdzig=[int(ms)/1000 for ms in native_ms[1:]],
                 diffusers=json.loads((args.dest/f"diffusers-{backend}.json").read_text()))
    assert all(len(t) == args.repeats for t in times.values())
    corr = np.corrcoef(a, b)[0, 1]
    result = dict(backend=backend, masked_pixels=int(selected.sum()), correlation=corr,
                  mae=err.mean(), p99=np.percentile(err, 99), max_error=err.max(),
                  seconds=times, median={k: np.median(v) for k, v in times.items()})
    if args.profile_stages and backend == "4070":
        runs = dict(sdzig=native_stages(log),
                    diffusers=json.loads((args.dest/"diffusers-4070-stages.json").read_text()))
        assert all(len(rows) == args.repeats for rows in runs.values())
        result["stage_median_seconds"] = {
            name: {k: np.median([row[k] for row in rows]) for k in ("encode", "unet", "decode")}
            for name, rows in runs.items()
        }
    print(json.dumps(result), flush=True)
    assert corr > 0.999 and err.mean() < 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark native and Diffusers FP32 nine-channel inpainting using local fp16 checkpoint weights.")
    for arg in ("model", "plugin", "dest"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--backend", choices=("cpu", "4070", "both"), default="both")
    parser.add_argument("--part", choices=("native", "reference", "report", "all"), default="all")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile-stages", action="store_true", help="Compare 4070 encode, UNet and decode times using native logs and Diffusers CUDA events.")
    parser.add_argument("--profile-unet", action="store_true", help="Record Diffusers UNet operation times by shape in a separate CUDA run.")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    image, mask = fixtures(args.dest, args.size)
    for backend in (("cpu", "4070") if args.backend == "both" else (args.backend,)):
        if args.part in ("native", "all"):
            native(args, backend)
        if args.part in ("reference", "all"):
            reference(args, backend, image, mask)
        if args.part in ("report", "all"):
            report(args, backend, image, mask)
