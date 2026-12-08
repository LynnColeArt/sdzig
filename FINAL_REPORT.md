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

### Resident decoder and shared guidance prefix, December 8

We reused the 256×256 four-step fixture, 12 host threads, ReleaseFast, RTX 4070 and FP32. Three processes per variant each generated two images from identical inputs. Times include generation through RGB8, with setup excluded. The previous GPU path used the convolution and attention plugin from `e9feec5`. The second variant added a resident final VAE decoder stage. The third also shared the prompt-independent UNet prefix and timestep projections between guidance branches.

| GPU path | First image, median | Second image, median | All three second images |
|---|---:|---:|---|
| Previous | 15.512 s | 10.433 s | 10.696, 9.974, 10.433 s |
| Resident decoder | 14.130 s | 9.212 s | 9.199, 9.212, 9.746 s |
| Resident decoder and shared prefix | 13.773 s | 8.891 s | 8.891, 8.996, 8.625 s |

Sharing the initial cross-attention query and the rest of the prefix saved 40 GPU launches across four guided steps compared with the resident decoder alone. The two guidance implementations yielded byte-identical four-step denoising latents and RGB images with the resident decoder. The new decoder uses parallel reductions for group normalization. Its four-step RGB output differed from the earlier OpenCL image by at most one level per channel. At 25 steps, the maximum channel difference from the previous OpenCL path was also one level and RGB correlation with the recorded Diffusers reference was 0.999356. These numerical checks cover the astronaut fixture.

### RTX 4070 attention experiment, December 8

On the Ryzen 5 5600X and RTX 4070, we timed two consecutive calls on one context per build. Both used ReleaseFast, 12 CPU threads, the same SD 1.5 weights, the astronaut prompt and initial noise below, 256×256 output, four DDIM steps and guidance 7.5. Timing covered the call through RGB8 generation, including lazy setup on the first call. The repeat used the same prompt. Each cell represents one observation.

| OpenCL build | First image | Repeat image |
|---|---:|---:|
| Before GPU attention (`b011593`) | 25.55 s | 19.87 s |
| GPU attention and VAE pointwise projections | 16.30 s | 11.62 s |

Against the previous build's four-step image, 99.85% of RGB channel values matched exactly and the largest difference was one level out of 255. At 25 steps, RGB correlation was 0.999356 against the saved Diffusers reference and 0.999996 against the saved OpenCL reference. The maximum channel difference from the saved OpenCL reference was two levels. These comparisons cover one prompt and seed.

### Earlier CPU and OpenCL comparison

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
