# sdzig verification

## Actamorph integration

The Linux x86_64 package exposes the Zig 0.16 module `sd`. An independent consumer compiled with `b.dependency("sdzig", ...).module("sd")` and ran against the real model on an NVIDIA GeForce RTX 4070. The studio repository is `cerebus`. Adding a studio feature, UI threading and plugin distribution remains application work.

## Numerical comparison

The reference used Diffusers 0.38.0, Transformers 5.9.0, the SD 1.5 weights, and the [published CLIP configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/main/text_encoder/config.json). The standard encoder uses causal attention and QuickGELU. The original local text-encoder configuration used GELU. It overstated parity. The corrected UNet also applies erf-based GELU at its GEGLU gates.

The prompt was “a photo of an astronaut riding a horse on mars”, with seed 42, guidance 7.5 and leading DDIM timesteps. Both implementations received the same raw f32 noise captured before sampling. Zig and PyTorch have different native PRNGs. RGB correlation is the Pearson coefficient across interleaved RGB8 values.

| Size, steps | sdzig backend | Final latent mean absolute error | Final latent maximum absolute error | RGB correlation with Diffusers |
|---|---|---:|---:|---:|
| 256×256, 25 | CPU | 0.008711 | 0.087114 | 0.9994180 |
| 256×256, 25 | OpenCL | 0.008872 | 0.08846 | 0.999395 |
| 72×88, 2 | CPU | 0.0000879 | 0.000398 | 0.9999994 |

Maximum embedding error on this prompt was 0.0000534. The rectangular case exercises odd latent dimensions (9×11) across three downsampling and upsampling stages. CPU and GPU produced RGB correlation 0.9999972 on the square case. The earlier statement that all intermediate decoder stages matched within 0.0002 was incorrect. A historical identical-latent capture had a final decoder output maximum error of 0.000205 and an intermediate maximum of 0.112.

[OpenCL output](.ref/verified_gpu_256.png) · [Diffusers output](.ref/verified_diffusers_256.png)

## Timing

On the local Ryzen 5 5600X and RTX 4070, the same 256×256 four-step guided request took **64.51 s on CPU** and **39.16 s with OpenCL** (1.65× speedup). Each backend ran in a fresh process, back-to-back with the same seed, checkpoint, 12-thread setting and final code. Times cover the first `text2img` call including lazy weight conversion and decode. They exclude context creation and plugin initialization. This is one local timing pair. The 25-step GPU correctness run executed 11,400 kernels.

## Lifecycle and samples

- All 44 unit tests passed from a clean Git export with Zig 0.16.0. The library, CLI, demo, validator and optional plugin built successfully.
- The real-weight consumer ran a 72×88 guided request twice, cancelled a third request, and generated again with changed negative conditioning. Repeated output was deterministic. Host allocation counts in bytes stayed flat after warmup and balanced after context destruction on both CPU and GPU. These measurements cover the tested sequence. Device allocations belong to the OpenCL driver and are outside the Zig counting allocator.
- The release GPU binary completed a 512×512 one-step smoke run and emitted a full RGB8 image. The longer reference comparison above used 256×256.
- The historical sample PNGs were rebuilt from their original P6 PPMs. The eagle and sunset PNGs are pixel-identical to their PPMs. The grid contains scaled previews of the four original PPMs. These are historical generations produced before the QuickGELU change.

## Replay the 256×256 comparison

Build the CLI with `zig build -Doptimize=ReleaseFast`, then supply the checkpoint and vocabulary paths from your installation. The fixture contains the 4×32×32 initial noise tensor used to generate the saved Diffusers image.

```sh
SDZIG_LOAD_INIT_LATENT=.ref/verified_init_256.f32 ./zig-out/bin/sdzig \
    /models/sd15 /models/sd15/tokenizer/vocab.json \
    'a photo of an astronaut riding a horse on mars' /tmp/sdzig.ppm 25 256 256 42 7.5
```

Compare the output with [the recorded reference image](.ref/verified_diffusers_256.png). The [historical reference driver](https://github.com/LynnColeArt/sdzig/blob/63ca9e8d535850c5788039618c94cf5f06fa933c/tools/compare_diffusers.py) records the procedure for independently regenerating reference outputs and measuring the metrics above.
