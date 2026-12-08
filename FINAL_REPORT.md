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

### Device-resident UNet self-attention, December 8

The OpenCL path reuses the same projection and attention kernels as the preceding build. It uploads the normalized rows once, keeps Q, K, V and the attention output on the GPU, and reads the final projection once. The existing CPU layer normalization and residual addition sit on either side of this subgraph.

| Fresh-process generation | Requested activation traffic | Blocking reads | Resident chains | Largest four-buffer workspace |
|---|---:|---:|---:|---:|
| 256×256, four steps, CFG 7.5 | 3.491 → 2.679 GiB | 1,995 → 1,499 | 124 | 5 MiB |
| 512×512, four steps, CFG 7.5 | 13.706 → 10.459 GiB | 1,995 → 1,499 | 124 | 20 MiB |
| 320×192, three steps, guidance 1 | 1.701 → 1.398 GiB | 793 → 601 | 48 | 4.6875 MiB |

On the astronaut fixture this saved 831.25 MiB (23.3%), including 498.75 MiB of uploads and 332.50 MiB of downloads. An instrumented plugin counted activation inputs and successful blocking reads. A separate allocation counter tracked the sizes of OpenCL buffers from creation through release, including cached weights. Peak live requested buffer space at 256×256 was 3,758,034,240 bytes before and 3,758,084,160 bytes after. Both paths released every tracked buffer at context teardown. Driver-private memory and physical PCIe transactions are outside these counts.

The three traced requests produced byte-identical FP32 final latents and RGB8 between the resident and individual-operation paths. The second case used the snowy tram prompt and seed 73, and the rectangular case used “waves breaking against basalt cliffs” and seed 193. The rectangular comparison exercised sampling without classifier-free guidance. The native integration test also compares both paths on a 72×88 request.

Using the four-step 256×256 benchmark with the previous plugin and the new one, three interleaved processes per variant gave first-image medians of 9.707 and 9.399 s. Warm medians were 4.885 and 4.760 s. Individual warm observations were 5.555, 4.820 and 4.885 s for the previous plugin and 5.266, 4.727 and 4.760 s for the new plugin.

A second test warmed both paths on one context, then alternated AB and BA order across six pairs. The warm medians were **4.871 s** for separate operations and **4.686 s** for resident attention (3.8% lower latency). Resident attention won all six pairs. Paired savings were 164, 215, 97, 172, 301 and 243 ms. The same four-step image hash appeared in all twelve timed calls. At 25 steps the astronaut RGB8 image also matched the saved output from the preceding build byte-for-byte.

In one profiled warm image, OpenCL execution events recorded 765 ms of 3×3 convolutions, 27 ms of 1×1 convolutions, 161 ms of dense projections, 226 ms of attention, 57 ms of GEGLU, 4 ms of decoder normalization and addition, and 200 ms of readbacks. The full call took 4.728 s. The 1.440 s event sum covers device execution of those commands. It excludes host work, queue gaps and input staging through buffer creation.

A companion 4.713 s warm run timed the host API calls. The host spent 1.759 s inside 1,435 blocking reads, while the device read commands themselves occupied 0.193 s. Blocking calls can wait for preceding kernels and driver work. Creating buffers took 0.205 s, releasing them took 0.094 s and submitting kernels took 0.271 s on the host. Host and device times overlap. The next residency experiment can measure how much of that waiting is removed by keeping the residual and normalization on-device through the following cross-attention query.

### Feed-forward data flow and temporary storage, December 8

We tested FP32 SD 1.5 at 256×256 with the astronaut prompt, saved starting noise, four DDIM steps, guidance 7.5, 12 Ryzen 5 5600X host threads and one RTX 4070. Every process generated two images on one context. The timer covered the public generation call through RGB8 and included lazy work on the first image. Each Zig GPU variant ran in three fresh processes on the same workstation. The previous build was `b48019a`.

| Cumulative change | Median first image | Median repeat | All three repeats |
|---|---:|---:|---|
| Previous OpenCL build | 13.272 s | 9.008 s | 9.209, 8.569, 9.008 s |
| CLIP projections share each weight load across eight tokens | 12.355 s | 7.332 s | 7.332, 7.718, 7.224 s |
| Keep GEGLU and its output projection on the GPU | 10.657 s | 5.808 s | 5.576, 6.317, 5.808 s |
| Reuse host temporaries between UNet blocks | 9.853 s | 5.034 s | 5.034, 5.058, 4.851 s |

The GEGLU kernel folds the two halves of the input projection and the gate into one producer. At each of the 16 feed-forward sites, this removes the download of eight values per token channel and the upload of four. Summing the actual SD 1.5 shapes over both guidance branches and four steps removes **1,108,869,120 bytes** of activation transfers per image. This count excludes weights and biases. Across the two-image processes, median Linux minor page faults fell from 3.52 million before temporary storage reuse to 2.84 million after. Peak process RSS for both variants was about 7.24 GiB.

The CLIP-only four-step RGB8 output matched the previous build byte-for-byte. Reusing block storage preserved the preceding GPU variant’s output byte-for-byte. Against the previous build, 99.897% of four-step channel values matched, and the maximum difference was one level out of 255. The OpenCL gate uses the device erf implementation. The host gate uses the project's existing polynomial approximation. At 25 steps, the new GPU output differed from the previous GPU fixture by at most one level (mean absolute difference 0.029). Against the recorded 25-step Diffusers image, RGB correlation was 0.999385 and mean absolute difference was 1.015 levels.

On a second prompt (“a red tram crossing a snowy bridge at dusk”), seed 73, four guided steps at 512×512, the first generation took 34.658 s in the previous build and 24.455 s in the new build using the pipeline’s internal total timer. This was one fresh process per build. The largest RGB8 difference was 1 and the mean was 0.0008 levels.

Fresh CPU and CUDA runs used the same four-step fixture. On CPU, the previous Zig build took 29.568 s first and 26.455 s warm. The revised build took 27.190 s and 24.382 s, with byte-identical CPU images. Diffusers 0.38.0 / PyTorch 2.12.0 took 41.688 s and 41.828 s on the same CPU with 12 threads. Each CPU build had one process and one warm observation. On the RTX 4070, Diffusers took 0.315 s warm with strict FP32 and 0.132 s warm with FP16 (median of three repeats each). CUDA was synchronized at each timing boundary. The new Zig image differed from the newly generated FP32 CUDA image by at most two RGB levels, mean 0.098.

In a separate single-image run, a counter at each plugin entry point summed requested input/output activation bytes and successful blocking readbacks. The instrumented image matched the production output. The first four-step image requested 2,117,267,456 bytes of uploads and 1,630,985,216 bytes of downloads across 1,995 calls (3.49 GiB combined). This is application-level payload and excludes model parameters, driver staging and physical bus transactions. Linear projections accounted for 1,379 MiB, convolutions 1,348 MiB, attention 575 MiB, feed-forward 176 MiB and the resident decoder stage 96 MiB. Keeping the normalized self-attention input, Q/K/V and attention output on-device until the output projection would remove an estimated 831 MiB on this fixture, accounting for the already shared first self-attention at each guidance step.

To repeat the two-image timing, build the plugin and run the benchmark in three fresh processes. Omit the last argument to measure CPU.

```sh
zig build -Dopencl=true
zig build benchmark -- /models/sd15 /models/sd15/tokenizer/tokenizer.json \
    .ref/verified_init_256.f32 "$PWD/zig-out/lib/libsdzig-opencl.so"
```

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
