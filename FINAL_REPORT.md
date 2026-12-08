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

### RTX 4070 tiled linear projections, December 8

The starting point was `69fc4e3`. Both builds generated FP32 SD 1.5 at 512×512 with the same seed-42 astronaut noise, CFG 7.5 and 20 DDIM steps. Kernel times come from OpenCL events in two separately profiled first images. End-to-end times use uninstrumented plugins.

**Kernel time.** The requested projection multiplies 256 token rows of 1,280 features by 1,280 output-channel weight rows. A sweep of workgroup layouts, tile widths and staging depths compared signed FP32 outputs with the generic kernel. On the requested shape the selected tile averaged 88.6 µs across 15 timed launches after three warm-ups. The generic kernel in that sweep averaged 413.7 µs. The selected workgroup has 8×8 lanes, computes a 32-token × 32-channel output tile, and loads 32 features at a time. It stages four FP32 values per vector load and executes four scalar fused multiply-adds in the original order. Each lane accumulates 16 output values. The store applies the original bias and residual operations.

| 256 tokens, 1,280→1,280 | Calls per image | Baseline GPU time (ms) | Tiled GPU time (ms) | Speedup |
|---|---:|---:|---:|---:|
| Plain token-major output | 1,000 | 376.941 | 88.656 | 4.25× |
| Add token-major residual | 400 | 151.068 | 39.643 | 3.81× |
| Add channel-major residual | 200 | 75.576 | 18.612 | 4.06× |
| All three outputs | 1,600 | 603.586 | 146.911 | 4.11× |

The plain projection averaged 376.9 → 88.7 µs per call in the full image. Across all 5,704 ordinary linear projections, including residual adds, GPU time fell from 2.679 s to 0.794 s. Of these, 5,640 used the tile. The 64 projections with 77 text tokens used the generic kernel. GEGLU has its own kernel and is excluded from these totals. [Measurements by shape and output layout](benchmarks/linear-shapes-4070.csv)

**512×512 image time.** The same ReleaseFast executable ran three plugin configurations. The middle configuration enabled the tile only for 256 tokens and 1,280 input and output channels, including its two residual layouts. The production configuration enabled it for aligned projections with at least 64 tokens and all three dimensions divisible by 32. Six fresh processes ran baseline, requested shape only, all eligible shapes, then the reverse order. Each process generated three images on one context with 12 host threads. The first image warmed the context and the next two contributed to the warm means. All 18 images had the same RGB8 hash.

| End-to-end timing (seconds) | Baseline | Requested shape only | All eligible shapes |
|---|---:|---:|---:|
| First images | 23.838, 23.551 | 23.190, 23.127 | 22.137, 22.452 |
| Warm image observations | 19.439, 19.347, 19.268, 19.495 | 18.948, 19.246, 18.700, 18.767 | 17.563, 17.879, 18.090, 17.220 |
| **Warm image mean** | **19.387** | **18.915** | **17.688** |
| Warm denoising mean | 13.903 | 13.388 | 12.110 |
| Warm VAE decode mean | 5.088 | 5.114 | 5.143 |

Tiling the requested shape alone saved 0.472 s per warm image. Enabling the tile across eligible shapes saved 1.699 s per image (8.76% lower latency, 1.10× speedup). These are small workstation samples. Strict-FP32 Diffusers previously measured 3.575 s on this fixture.

**Diffusers parity.** All four RGB8 renders and the 25-step final FP32 latent matched the preceding sdzig build byte-for-byte. RGB errors against the saved Diffusers outputs use the 0–255 scale.

| Fixture | RGB correlation | Mean absolute error | Maximum channel error |
|---|---:|---:|---:|
| 512², 20 steps, astronaut / 42 | 0.999989491 | 0.029627 | 2 |
| 256², 4 steps, astronaut / 42 | 0.999994668 | 0.097844 | 2 |
| 512×256, 8 steps, tram / 73, negative “fog” | 0.999990951 | 0.079404 | 5 |
| 256², 25 steps, historical astronaut / 42 | 0.999385097 | 1.014654 | 35 |

All 46 unit tests and the real-weight OpenCL consumer passed. The consumer checked biased and unbiased projections against a scalar FP32 FMA reference for both 64 tokens and a 65-token fallback. A direct comparison at the requested shape matched all 327,680 FP32 output elements for each of six combinations of output layout and bias, including nonzero initial residuals. An injected tiled launch rejection forced a retry through the generic kernel and reproduced the ordinary four-step render.

Reproduce the profile and the production timing from the repository root.

```sh
zig build -Dopencl=true
cc -std=c11 -O2 -fPIC -shared tests/profile_opencl.c -lOpenCL -o /tmp/sdzig-profile.so
zig build benchmark -- "$MODEL" "$MODEL/tokenizer/tokenizer.json" "$NOISE512" /tmp/sdzig-profile.so 512 20 1
zig build benchmark -- "$MODEL" "$MODEL/tokenizer/tokenizer.json" "$NOISE512" "$PWD/zig-out/lib/libsdzig-opencl.so" 512 20 3
```

Use the baseline plugin from `69fc4e3` for the original timing. For the restricted comparison, build a copy of the current plugin with the tiled-projection dispatch additionally requiring `pixels == 256 && in_c == 1280 && channels == 1280`. In the profile, group kernel events by the preceding `[opencl-shape]` record, retaining the layout field to distinguish the three output forms.

### RTX 4070 convolution and projection profile, December 8

A shape-tagged OpenCL event profile ranked all 68 convolution and projection shapes from a complete 512×512 SD 1.5 generation, including the UNet and VAE. Both profiles used seed 42, identical starting noise, the astronaut prompt, CFG 7.5, FP32 and 20 DDIM steps. The baseline was `4390a59`. Device times below sum successful kernel events measured from start to end. Image timing used the ordinary plugin in separate runs.

| Operation family | Calls per image | Baseline GPU time (s) | Optimized GPU time (s) |
|---|---:|---:|---:|
| 3×3 convolution, stride 1 | 1,933 | 8.878 | 2.891 |
| Linear projection, including projection with residual add | 5,704 | 2.683 | 2.678 |
| Fused value/gate projection and GEGLU | 640 | 1.092 | 1.090 |
| 1×1 CHW convolution | 567 | 0.366 | 0.366 |
| 3×3 convolution, stride 2 | 120 | 0.123 | 0.122 |

The most expensive individual shape by cumulative time was the 16×16, 1,280→1,280-channel 3×3 convolution. Its 280 launches fell from 1.021 s to 0.375 s (2.73×). The 64×64, 320→320 and 32×32, 640→640 convolutions were next at 0.844 s and 0.843 s. They fell to 0.178 s and 0.197 s. The most expensive ordinary linear projection used 256 token rows and 1,280→1,280 channels. It accumulated 0.377 s across 1,000 calls. The full ranking gives input extents, channel counts, strides, layouts, calls and device time for both builds. GEGLU widths include both projected halves before the gate. [Per-shape measurements](benchmarks/conv-shapes-4070.csv)

**Kernel change.** The general kernel loads a virtual im2col matrix in tiles, with one output per lane. The specialized stride-one kernel stages an 8×8 input tile plus its one-pixel border for four input channels at a time. A workgroup produces 32 output channels, with each lane reusing weights and input values for 32 output accumulators. Their FP32 fused multiply-adds follow the original input-channel and filter order. Several tile geometries were timed on the dominant UNet and VAE shapes. The selected kernel ran 1,311 times in the profiled image. The general kernel covers unsupported shapes, including the 8×8 UNet bottleneck, and retries resource-rejected tiled launches.

**512×512 image time.** Four fresh processes ran the same ReleaseFast benchmark with 12 host threads. Plugin order was optimized/baseline/baseline/optimized. Each process generated three images on one loaded context. The first image warmed the model and queue, and the next two contributed to the warm means. Timing covers the public generation call through host RGB8. All twelve images had the same hash.

| Uninstrumented timing (seconds) | Baseline | Optimized |
|---|---:|---:|
| First image, two processes | 31.028, 30.919 | 23.868, 24.229 |
| Warm image, four observations | 26.245, 25.948, 26.550, 26.070 | 19.553, 19.880, 19.605, 19.865 |
| **Warm image mean** | **26.203** | **19.726** |
| Warm denoising mean | 19.703 | 14.206 |
| Warm VAE decode mean | 6.054 | 5.098 |

Warm generation saved 6.478 s per image (24.72% lower latency, 1.33× speedup) on this fixture. The previously measured strict-FP32 Diffusers time was 3.575 s.

**Diffusers parity.** All four RGB8 reference renders and the 25-step final FP32 latent matched the preceding sdzig build byte-for-byte. Against the saved Diffusers outputs, errors in the following table use the 0–255 RGB8 scale.

| Fixture | RGB correlation | Mean absolute error | Maximum channel error |
|---|---:|---:|---:|
| 512², 20 steps, astronaut / 42 | 0.999989491 | 0.029627 | 2 |
| 256², 4 steps, astronaut / 42 | 0.999994668 | 0.097844 | 2 |
| 512×256, 8 steps, tram / 73, negative “fog” | 0.999990951 | 0.079404 | 5 |
| 256², 25 steps, historical astronaut / 42 | 0.999385097 | 1.014654 | 35 |

All 46 unit tests and the real-weight OpenCL consumer passed. The consumer also checks each output value against a scalar FP32 FMA reference for 16×24 and 16×23 inputs, covering multiple tiles, zero padding and the generic fallback. An injected resource error on the fifth tiled launch forced a generic retry and reproduced the ordinary four-step render.

To reproduce the shape profile, run from the repository root. Each `[opencl-shape]` record describes the following convolution or GEGLU event. Sum event nanoseconds by operation, dimensions and layout. To reproduce the generic baseline profile with the same profiler, use the benchmark executable built at `4390a59`, which supplies the original kernel source.

```sh
zig build -Dopencl=true
cc -std=c11 -O2 -fPIC -shared tests/profile_opencl.c -lOpenCL -o /tmp/sdzig-profile.so
zig build benchmark -- "$MODEL" "$MODEL/tokenizer/tokenizer.json" "$NOISE512" /tmp/sdzig-profile.so 512 20 1
```

For image latency, run the current benchmark with the original and optimized regular plugins in the order above, using `512 20 3` for each process.

### RTX 4070 prompt key/value reuse, December 8

The baseline is `8d9fbab`. The OpenCL plugin keeps the positive and negative prompts’ projected cross-attention keys and values in device memory across denoising steps and repeated generation calls. The cache holds 32 key/value pairs, one per module and conditioning embedding for this SD 1.5 fixture. Each new host projection gets a module-local revision. A recycled host allocation or a recomputed embedding therefore triggers a fresh device upload when needed. A full cache evicts the least recently used pair. The cache releases its buffers on backend teardown and recoverable resource failure. Older plugins still accept the host projections through their existing entry points.

**Uploads at 512×512.** Separate instrumented runs used FP32 SD 1.5, the seed-42 astronaut fixture, CFG 7.5, and 20 DDIM steps. The bytes measure successful OpenCL copy requests. The first-image total includes cold weights, text projections and VAE decode.

| Measurement | Upload K/V on use | Reuse device K/V |
|---|---:|---:|
| Steady guided step, K/V uploads | 64 | 0 |
| Steady guided step, total upload calls | 108 | 44 |
| Steady guided step, upload payload (MiB) | 14.878 | 0.215 |
| Steady guided step, blocking reads | 2 | 2 |
| First image, total upload calls | 3,055 | 1,839 |
| First image, upload payload (GiB) | 5.251 | 4.979 |
| First image, blocking reads | 139 | 139 |

The first step still fills the host projection cache and uploads 64 buffers (14.663 MiB of resident K/V). Each of the next 19 steps saves those 64 uploads, for 1,216 fewer calls and 278.599 MiB saved on the first image. The remaining 220.25 KiB per steady step comprises one latent and 43 timestep projections. A separate repeated-prompt, two-step 256² profile saw zero K/V uploads on either step of its second image.

**512×512 image time.** With profiling disabled, one context and queue generated one warm-up image followed by two cycles of upload/reuse/reuse/upload. This toggles only the prompt cache. Timing covers the public generation call through host RGB8 with 12 host threads. All nine RGB8 hashes matched.

| Same-context warm time (seconds) | Upload K/V on use | Reuse device K/V |
|---|---:|---:|
| Image observations in order within each mode | 26.404, 25.833, 25.792, 26.124 | 26.256, 25.700, 26.000, 26.026 |
| Image mean | 26.038 | 25.996 |
| Denoising mean | 19.576 | 19.532 |
| VAE decode mean | 6.059 | 6.053 |

The mean warm latency was 0.043 s (0.16%) lower with reuse in this small workstation sample. Reuse was 0.141 s faster on average in the first cycle and 0.055 s slower in the second. The measurements do not establish a repeatable image-time improvement. Separate fresh processes measured 30.255 → 31.097 s on the first image and 25.791 → 26.461 s on the repeat.

**Diffusers parity.** All four reference renders matched the previous sdzig build byte-for-byte. RGB errors are measured against the saved Diffusers outputs on the 0–255 scale.

| Fixture | RGB correlation | Mean absolute error | Maximum channel error |
|---|---:|---:|---:|
| 512², 20 steps, astronaut / 42 | 0.999989491 | 0.029627 | 2 |
| 256², 4 steps, astronaut / 42 | 0.999994668 | 0.097844 | 2 |
| 512×256, 8 steps, tram / 73, negative “fog” | 0.999990951 | 0.079404 | 5 |
| 256², 25 steps, historical astronaut / 42 | 0.999385097 | 1.014654 | 35 |

The 25-step final FP32 latent and a separate unguided RGB8 render matched the previous build. All 46 unit tests and the real-weight OpenCL consumer passed. The consumer compared full images with caching enabled and disabled on the same context after changing prompts, swapping guidance roles, using the same prompt on both branches and restoring the original pair. A one-time failure allocating the value buffer after the key had uploaded in the negative branch recovered the reference image. The current executable also reproduced the four-step fixture with the previous plugin.

Reproduce the paired timing from the repository root.

```sh
zig build -Dopencl=true
SDZIG_THREADS=12 SDZIG_BENCH_KV_ABBA=1 zig build benchmark -- \
  "$MODEL" "$MODEL/tokenizer/tokenizer.json" "$NOISE512" "$PWD/zig-out/lib/libsdzig-opencl.so" 512 20 9
```

For transfers, build `tests/profile_opencl.c` as a shared plugin at each revision and run the same fixture once with that revision’s executable. Sum `[opencl-copy-in]` payloads across the image and between consecutive UNet step timings.

### RTX 4070 up-block activations and upsampling, December 8

Compared with `80e2ce4`, each branch now keeps its middle-block output, twelve up-block outputs, three nearest-neighbor resizes and their convolutions on the device. The output head uses the host normalization order, its 1e-5 epsilon and the same SiLU rounding. The sampler receives one four-channel noise prediction per branch.

**Transfers at 512×512.** Both builds generated the same SD 1.5 astronaut image using the seed-42 initial noise, CFG 7.5, FP32 and 20 DDIM steps. Separate event-profiled runs counted successful OpenCL buffer copy-ins and blocking reads. Bytes measure requested payload. Each of steps 2–20 had the same counts within its build.

| Measurement | Previous up path | Resident up path | Saved |
|---|---:|---:|---:|
| Steady guided step, blocking reads | 36 | 2 | 34 |
| Steady guided step, readback (MiB) | 88.250 | 0.125 | 88.125 |
| Steady guided step, upload calls | 150 | 108 | 42 |
| Steady guided step, uploads (MiB) | 127.403 | 14.878 | 112.524 |
| First image, blocking reads | 819 | 139 | 680 |
| First image, upload calls | 3,889 | 3,055 | 834 |
| First image, uploads (GiB) | 7.449 | 5.251 | 2.198 |
| First image, readback (GiB) | 3.022 | 1.301 | 1.721 |

Each branch eliminates two middle-block reads, twelve up-block reads and three post-upsampling reads. The remaining two guided-step reads are 64 KiB each. The first image includes cold uploads, text projections and VAE decoding. Of the remaining 14.88 MiB of steady-step uploads, 64 prompt key/value copies account for 14.66 MiB. The other 44 copies carry the latent and timestep projections. On the second guided step the convolution kernel, which also handles linear projections, accumulated 542 ms on the device clock. The six nearest-neighbor resize launches together took 0.13 ms.

**512×512 image time.** Each uninstrumented time includes generation through host RGB8 with 12 host threads. The same-context run warmed the model and queue once, then alternated previous/resident/resident/previous up paths while keeping the down-to-up skips resident throughout. All five RGB8 hashes matched.

| Same-context warm timing (seconds) | Previous up path | Resident up path |
|---|---:|---:|
| Image observations | 28.285, 28.383 | 25.649, 26.239 |
| Image mean | 28.334 | 25.944 |
| Denoising mean | 21.940 | 19.459 |
| VAE decode mean | 5.986 | 6.088 |

The observed saving was 2.390 s per warm image (8.44% lower latency). A separate fresh process for each build measured 33.301 → 30.606 s for its first image and 29.010 → 26.560 s for its repeat. These are small workstation samples. The earlier strict-FP32 Diffusers run on this fixture measured 3.575 s warm.

**Diffusers parity.** The 512² 20-step render matched the previous sdzig output byte-for-byte. Against the archived strict-FP32 Diffusers render, RGB correlation was 0.999989491, mean absolute error 0.029627 and maximum channel error 2 on the 0–255 scale. The 256² four-step astronaut, 512×256 eight-step tram and 256² 25-step astronaut also matched the previous build byte-for-byte. Their maximum differences from their Diffusers references were 2, 5 and 35 respectively. The 25-step final FP32 latent and the unguided two-step render matched the previous build. All 46 unit tests and the real-weight OpenCL consumer passed, including an explicit up-path comparison on a 9×11 latent. A one-time injected resource failure during the negative branch's second resize forced a retry. Its final four-step image matched the ordinary output byte-for-byte. The current executable also reproduced that image with the previous revision’s plugin.

**Relevance of StudentProbe.** In the paper's distilled video models, selecting spatial attention blocks produced more drift than omitting a denoiser call at equal latency. For a future SD 1.5 sparsity or reuse experiment, compare the approximation with one fewer DDIM step on the 4070, using the same initial noise across held-out prompts and seeds. Record final RGB drift and full image time including the VAE. The present change keeps all denoiser calls and uses the original weights. [StudentProbe, sections 3 and 5](https://arxiv.org/html/2612.10628v1)

Run the same-context benchmark from the repository root.

```sh
zig build -Dopencl=true
SDZIG_THREADS=12 SDZIG_BENCH_UP_ABBA=1 zig build benchmark -- \
  "$MODEL" "$MODEL/tokenizer/tokenizer.json" "$NOISE512" "$PWD/zig-out/lib/libsdzig-opencl.so" 512 20 5
```

For the transfer comparison, compile `tests/profile_opencl.c` as a shared library with `-O2 -fPIC -shared -lOpenCL` at each revision and generate a single image with that revision's executable and profiler. Sum the `[opencl-copy-in]` and `[opencl-read]` records between consecutive UNet step timings.

### RTX 4070 down-to-up skip connections, December 8

The comparison starts at `f106b91`, which already keeps spatial and token residuals on device inside the transformer. The twelve channel-major tensors saved by each 512×512 conditioning branch comprise the initial convolution output, eight down-block outputs and three downsampling outputs. Together they occupy 25.3125 MiB per full stack, excluding temporaries. Both branches borrow the initial convolution from the common prefix. They keep their other eleven skips independently and run sequentially. The down and mid blocks consume device inputs directly. Each up block uploads its current activation, appends the saved channels in device memory, runs the existing FP32 residual and attention operations, and releases its skip. The current up-path activations and upsampling follow the preceding runtime's host boundaries.

**Transfers.** Two separately profiled first images used the same FP32 SD 1.5 weights, seed-42 noise, astronaut prompt, CFG 7.5 and 20 DDIM steps. The profiler counts successful host copies into OpenCL buffers and successful blocking reads. First-image totals include model uploads. The steady-step figures use the second step after the conditioning cache was populated.

| Measurement | Host skips | Device skips |
|---|---:|---:|
| Steady guided step, blocking reads | 59 | 36 |
| Steady guided step, host upload calls | 180 | 150 |
| Steady guided step, host uploads (MiB) | 223.67 | 127.40 |
| Steady guided step, readback (MiB) | 133.875 | 88.250 |
| First image, blocking reads | 1,279 | 819 |
| First image, host uploads (GiB) | 9.329 | 7.449 |
| First image, readback (GiB) | 3.913 | 3.022 |

Removing one shared read plus eleven reads per branch accounts for all **23** avoided reads per step. The first step fell from 123 to 100 reads. Each conditioning branch reads two middle-block outputs, twelve up-block outputs, three upsampling convolution outputs and the final noise prediction, accounting for the remaining 36 reads. Across the image this saved 460 blocking reads, 1.880 GiB of host uploads and 0.891 GiB of readbacks. Device-copy requests increased by 48 per step (120.000 MiB) to assemble the up-block inputs. All byte counts describe requested payload.

**512×512 image timing.** Times cover the public generation call through RGB8 on the RTX 4070 with 12 host threads and profiling disabled. Two warm observations from fresh processes, run in opposite orders, were 29.992, 30.172 s at the previous revision and 29.372, 29.322 s with device skips. A second comparison toggled skip residency on one loaded model and queue. It generated one warm-up image followed by host/device/device/host, with identical RGB8 hashes throughout.

| Same-context warm image (seconds) | Host skips | Device skips |
|---|---:|---:|
| Observations | 30.176, 30.449 | 29.036, 29.106 |
| Mean | 30.312 | 29.071 |

The observed same-context difference was 1.241 s per image (4.10% lower latency with device skips). The observations are a small workstation sample.

**Parity and recovery.** The 512² 20-step astronaut retained RGB correlation 0.999989491, mean absolute error 0.029627 and maximum difference of two RGB8 levels versus strict FP32 Diffusers. All four saved RGB8 renders matched the previous build byte-for-byte, including the 512×256 seed-73 tram and the 256² four- and 25-step fixtures. The historical 25-step final FP32 latent and a separate unguided render also matched. All 46 unit tests and the real-weight OpenCL consumer passed, including the host/device comparison on a 9×11 latent. Injecting an OpenCL resource failure during the third skip concatenation of the negative guidance branch forced a retry with host skips. Its image matched the ordinary path byte-for-byte.

The following commands reproduce the same-context timing.

```sh
zig build -Dopencl=true
SDZIG_THREADS=12 SDZIG_BENCH_SKIP_ABBA=1 zig build benchmark -- \
  "$MODEL" "$MODEL/tokenizer/tokenizer.json" "$NOISE512" "$PWD/zig-out/lib/libsdzig-opencl.so" 512 20 5
```

For transfer totals, build `tests/profile_opencl.c` against each revision's plugin source and run the same fixture once with its corresponding executable and profiling plugin. Sum the `[opencl-copy-in]`, `[opencl-read]` and `[opencl-device-copy]` records independently.

### RTX 4070 residuals retained from their producers, December 8

The baseline was `d8cecc1`. For each ResNet followed by spatial attention, the revised OpenCL path gives the transformer the device buffer that the ResNet produced. It performs group normalization, writes token rows, and carries the token residual through self-attention, cross-attention and the feed-forward projection. The first spatial skip, token skip and query are shared by both CFG branches. Each branch gets writable device-local copies of its two skips so that retrying a branch preserves its inputs. The transformer reads back its finished output. The text key/value cache and the UNet's long down-to-up skip connections are still host-resident.

**512×512 transfers.** Separate instrumented first images used the 20-step SD 1.5 FP32 DDIM astronaut fixture with identical seed-42 noise, CFG 7.5, 12 host threads, and the RTX 4070. Uploads count successful OpenCL buffer creations with `CL_MEM_COPY_HOST_PTR`, including weights and biases when first used. Readbacks count successful blocking buffer reads. Counts and sizes describe API requests.

| First image through RGB8 | Previous | Retained |
|---|---:|---:|
| Host uploads, calls | 11,265 | 4,485 |
| Host upload payload, GiB | 22.809 | 9.329 |
| Blocking reads, calls | 5,039 | 1,279 |
| Readback payload, GiB | 13.850 | 3.913 |

After the first step populated the model and text caches, a guided step uploaded 913.86 → 223.67 MiB in 527 → 180 calls. Blocking reads fell from 247 to 59 per steady step (311 to 123 on the first). The revised trace separately recorded 64 device-to-device skip copies and 176.25 MiB of local copy payload per guided step. The combined reduction in uploaded and downloaded host payload was 23.42 GiB per image. These savings include intervening projections and normalization intermediates.

**Image time.** Each build ran in two fresh processes with a first and repeat generation per context. The second pair ran in reverse order. Wall times cover the generation call through RGB8, with profiling disabled and file writes and plugin initialization outside the timer.

| Seconds | Previous | Retained |
|---|---:|---:|
| Mean first image | 50.60 | 35.76 |
| Warm image, both observations | 42.280, 48.218 | 31.105, 32.583 |
| Mean warm image | 45.25 | 31.84 |
| Median warm guided UNet step, 40 steps | 1.954 | 1.214 |

The mean warm call saved 13.41 s (29.6%).

**Numerics and recovery.** All four saved RGB8 renders matched the previous build byte-for-byte. Against strict FP32 Diffusers the 512² astronaut retained correlation 0.999989491, mean absolute error 0.029627 and a maximum difference of two RGB levels. The four-step 256² astronaut and rectangular seed-73 tram kept their maxima of two and five levels. The 25-step historical 256² fixture kept its maximum of 35 levels and its final FP32 latent matched the previous sdzig build byte-for-byte. A separate unguided two-step image also matched. All 46 unit tests and the real-weight consumer passed, including cancellation, reuse and an odd-sized latent. An injected out-of-resources error after the first branch-local copy exercised the fallback read of the spatial skip. The retried image matched the ordinary path byte-for-byte.

To reproduce the timing, use the benchmark command below with the production plugin for each revision. To reproduce the transfer totals, build the [profiling plugin](tests/profile_opencl.c) from the corresponding revision, substitute its absolute path, and use one generation. Sum the `[opencl-copy-in]`, `[opencl-read]`, and `[opencl-device-copy]` records separately. The preceding revision uses no branch-local device copies.

```sh
zig build -Dopencl=true
SDZIG_THREADS=12 zig build benchmark -- "$MODEL" "$MODEL/tokenizer/tokenizer.json" "$NOISE512" \
  "$PWD/zig-out/lib/libsdzig-opencl.so" 512 20 2
```

### RTX 4070 transformer output projection, December 8

The baseline was `d1cd17a`, including device-resident UNet residual blocks. Each spatial transformer now keeps the gated feed-forward activation and both output projections on the in-order queue. The feed-forward projection adds into a preloaded token residual. The spatial projection reads those rows, applies its bias and writes directly to channel-major positions, adding the spatial skip at the destination. This preserves the FP32 dot-product and addition order and removes the host transpose. Older plugins and resource-limited dispatches can use the previous path.

**512×512 image time.** Both variants ran SD 1.5 at FP32 on the RTX 4070 with 12 Ryzen 5 5600X host threads, the same seed-42 initial noise and astronaut prompt, CFG 7.5 and 20 DDIM steps. Two pairs of fresh processes ran in opposite orders. Each made a first call and a repeat call on the same context. The first pair overlapped with compilation on the host. The reverse-order pair ran after compilation finished. Times cover the public call through RGB8 with profiling off. Plugin initialization and writing the image are outside the timer.

| Seconds | Previous | Resident transformer output |
|---|---:|---:|
| First image | 51.909, 51.677 | 48.854, 47.031 |
| Warm image | 47.668, 46.075 | 42.397, 42.108 |
| Warm denoising loop | 41.034, 39.603 | 35.787, 35.541 |
| Warm guided UNet step, median over 40 steps | 2.005 | 1.766 |

Mean warm image time fell from 46.87 s to 42.25 s, saving 4.62 s (9.9%).

**Blocking reads and uploads.** Each of the 32 spatial transformer calls per guided step previously read both the feed-forward output and the spatial projection. The new path reads only the finished channel-major block. Separate profiling runs counted every successful blocking OpenCL buffer read through the first RGB8 image.

| 512×512, 20 steps | Previous | Resident transformer output |
|---|---:|---:|
| Blocking reads in the first guided step | 343 | 311 |
| Blocking reads per subsequent guided step | 279 | 247 |
| Blocking reads per image | 5,679 | 5,039 |
| Requested readback per image | 15.571 GiB | 13.850 GiB |

Each image eliminated 640 blocking reads and 1.721 GiB of requested readback. Moving the skips to the GPU costs uploads. The second guided step of a separate two-step trace requested 825.83 → 913.86 MiB of host copies into OpenCL buffers, an increase of 88.03 MiB against 88.125 MiB of readback saved per step. These figures count API payloads. They include copied biases and exclude driver staging. The benchmark therefore shows a reduction in synchronization and host layout work with little change in total transfer volume.

**Diffusers parity.** All four RGB8 renders matched the previous sdzig build byte-for-byte. The 512² 20-step image retained correlation 0.999989491, mean absolute difference 0.029627 and maximum difference of two RGB8 levels versus strict FP32 Diffusers. The 256² four-step astronaut, 512×256 eight-step tram (seed 73, negative prompt “fog”), and historical 256² 25-step astronaut retained their prior maximum differences of 2, 5 and 35, respectively. The 25-step final FP32 latent also matched the preceding sdzig build byte-for-byte. The real-weight native consumer compares the two paths on a 9×11 latent. All 46 unit tests and the consumer passed.

For reproduction, build the [OpenCL profiling plugin](tests/profile_opencl.c) for each source revision. Pass the plugin, `512 20 1` and the same initial noise to the benchmark as in the residual-block section. Count `[opencl-read]` records for the image. To reproduce the upload measurement, build the current profiler wrapper against each revision's plugin source and sum `[opencl-copy-in]` bytes between the step 0 and step 1 timing lines of a `512 2 1` run.

### RTX 4070 device-resident UNet residual blocks, December 8

The baseline was `8177e3d`, with tiled spatial attention enabled. Both builds used SD 1.5, FP32, identical saved initial noise, the astronaut prompt, seed 42, CFG 7.5 and 12 Ryzen 5 5600X threads. For the 512×512, 20-step DDIM workload, the plugin now uploads the block input and projected timestep, applies both GroupNorm–SiLU pairs directly before their convolutions, runs the optional shortcut and residual addition, and reads only the block output. The remaining host read passes that output to the next UNet operation.

**Blocking reads.** The profiling plugin counted each successful blocking OpenCL buffer read and its requested size during one complete first image per build. The first guided step also builds the conditioning key/value cache. All 20 steps saved the same 71 reads and 148.75 MiB each.

| 512×512, 20 steps | Previous | Resident |
|---|---:|---:|
| Blocking reads in the first guided step | 414 | 343 |
| Blocking reads per subsequent guided step | 350 | 279 |
| Blocking reads through the first RGB8 image | 7,099 | 5,679 |
| Requested readback through that image | 18.48 GiB | 15.57 GiB |

Each guided step executes 43 residual blocks, of which 28 have a projected shortcut. An identity block eliminates the first convolution's intermediate read. A projected block also eliminates the shortcut read. The trace measured a combined 16.82 ms of device time for the 86 normalization and SiLU calls per step, averaged over 20 steps. The profiler waits for kernel events. Image times below use the production plugin with profiling disabled.

**Image time.** Each build ran in two fresh processes, with a first and repeat generation on the same context. Timing covers the public generation call through RGB8, including lazy model work on the first image. Context creation, plugin initialization and writing the output file are outside the timer.

| 512×512, 20 steps | Previous | Resident |
|---|---:|---:|
| First image, seconds | 64.853, 62.452 | 51.597, 50.902 |
| Warm image, seconds | 61.737, 57.848 | 47.379, 46.700 |
| Warm denoising loop, seconds | 55.286, 51.574 | 40.863, 40.219 |
| Warm guided UNet step, median of 40, ms | 2,619.0 | 2,010.5 |

Mean warm time fell from 59.79 to 47.04 s, saving 12.75 s (21.3%). On the 256×256 four-step fixture, one process per build gave two warm times of 4.743, 4.741 s before and 4.158, 4.138 s after. Separate first-image traces on that fixture recorded 1,499 and 1,215 blocking reads.

**Diffusers parity.** All four RGB8 renders were byte-identical to the corresponding baseline. The maximum RGB8 differences from Diffusers were 2 for the four-step 256² astronaut, 2 for the 20-step 512² astronaut, 5 for the eight-step 512×256 tram with seed 73 and negative prompt “fog”, and 35 for the 25-step 256² historical fixture. Their Pearson correlations were 0.999994668, 0.999989491, 0.99999095 and 0.999385097, respectively. The 25-step final FP32 latent also matched the previous build byte-for-byte.

An initial tree-reduction kernel changed the 512² maximum RGB8 difference from 2 to 3. The shipped kernel follows the host's FP32 group summation order and SiLU exponential, with contraction disabled and correctly rounded division and square root. The resident path passed the odd-sized, two-step consumer comparison against the previous path.

To reproduce the read count, build `tests/profile_opencl.c` as shown in the tiled-attention section and run the benchmark with `512 20 1`. For the baseline, compile the same wrapper against `src/gpu/opencl.c` from `8177e3d`. The benchmark accepts either plugin by absolute path. The following command totals all successful blocking read requests in a single-image log.

```sh
awk '/^\[opencl-read\]/ { reads++; bytes += $2 } END { printf "%d reads, %.0f bytes\n", reads, bytes }' profile.log
```

### RTX 4070 guided UNet profile and tiled FP32 self-attention, December 8

We profiled SD 1.5 on the Ryzen 5 5600X and RTX 4070 using the preceding matched DDIM fixture (512×512, CFG 7.5, astronaut prompt, seed 42). The baseline was `7e85caf`. For stable-diffusion.cpp we used the same pinned upstream binaries and replaced the final decode in its matched graph with `return {latent = latent}`. We warmed the graph on one context and profiled its next generation. This excludes VAE work and model upload. Its conditioning-cache hits remain in the request. sdzig kernel times below are OpenCL event END minus START, averaged over the two steps of a warm two-step generation. The UNet runs the same shape and guidance path at all 20 timesteps. Uninstrumented intervals from full 20-step images are reported separately.

**Where the time went.** The baseline sdzig step took about 3.14 s wall time. Its GPU kernels accounted for 1.33 s. Attention was the largest kernel family at 735 ms, including 628 ms in nine 4,096-token self-attention calls. The next family was 3×3 convolution at 389 ms, followed by dense projections at 133 ms. Another trace timed host calls. Residual-block group normalization with SiLU took 506 ms on the CPU, transformer output transpose plus residual addition took 223 ms, and blocking reads took 308 ms even after explicitly waiting for each preceding GPU kernel. Host call totals include host-side overhead. The step wall clock is the end-to-end measure.

**What upstream does differently.** Nsight Systems captured stable-diffusion.cpp CUDA's second 20-step generation using the CUDA profiler API. Per guided step it spent 77.5 ms in all GPU kernels, including 8.71 ms in fused attention and 28.1 ms in its largest kernel, FP16 3×3 implicit-GEMM convolution. The trace also showed tensor-core GEMMs and GPU group normalization. The upstream graph can batch the positive and negative predictions and operate on device tensors between layers. sdzig shares the branch-independent prefix and then runs two conditioned passes. Its OpenCL plugin keeps selected subgraphs on device and its host code handles normalization, residuals and layout changes. Upstream's default weight handling uses mixed precision. [Upstream CFG implementation](https://github.com/leejet/stable-diffusion.cpp/blob/682da3a5331d58b9b2a42e5374cfef77227441b7/src/dgl/ops/predictor.cpp)

The Vulkan backend's graph timestamps measured **7.90 ms** for all fused attention operations per guided step. At 4,096 tokens it issued **five** fused operations of 16 heads each (two guidance branches of eight heads), taking **6.13 ms** combined. sdzig's nine eight-head operations include the shared first self-attention. Vulkan reported 37.07 ms for convolution, 1.90 ms for group normalization and 0.94 ms for SiLU across the graph. The Vulkan capture used `GGML_VK_PERF_LOGGER=1` and `GGML_VK_PERF_LOGGER_FREQUENCY=1` on the warmed latent-only graph. Vulkan times cover ggml operations, CUDA times cover device kernels, and neither set of timestamps includes the whole request wall time.

**The change.** sdzig's original kernel assigned a workgroup to a single query and head. The new OpenCL kernel computes 16 queries per workgroup, transposes a 32-key tile in local memory, reuses its keys and values across queries, and updates each row's softmax denominator and weighted value sum as it scans the tiles. Its dot products, exponentials and accumulators use FP32. The kernel requires 15,008 bytes of workgroup memory and uses the existing input and output buffers. The dispatcher selects 40-wide heads and equal query/key counts of at least 2,048 in multiples of 32. Other shapes use the existing row kernel. Both resident and standalone attention use this dispatcher.

An isolated 4,096-token, eight-head benchmark included the plugin's input and output transfers. Six repeats after the initial call gave a median of 78.3 ms for the original kernel and 17.0 ms for tiled attention. A separate prototype transposed keys in advance and preserved the original accumulation order. It produced byte-identical attention output and took 28.1 ms. The tiled implementation's maximum absolute error against the original kernel was 8.5e-7 on the same random FP32 tensors.

The tiled implementation brought the nine largest attention calls from 628.16 to **106.55 ms per guided step** (5.90×). Across all attention shapes the total fell from 735.21 to **214.60 ms** (3.43×). All OpenCL kernels combined fell from 1,328.15 to 803.56 ms.

**Whole-image timing.** Two back-to-back A/B comparisons used opposite orders. Each process generated a first and repeat image on one context. The first comparison ran a prototype of the same kernel, and the reversed comparison ran the library build. Their 512² RGB outputs agreed byte-for-byte for each variant. The table gives both warm observations, excluding instrumentation and disk writes. Denoising includes guidance, DDIM and the negative text embedding. The separate per-step timer surrounds the guided UNet.

| Warm 512², 20 DDIM steps | Original | Tiled FP32 |
|---|---:|---:|
| Public generation through RGB8, seconds | 68.602, 67.742 | 58.047, 57.581 |
| Denoising loop, seconds | 62.254, 61.431 | 51.734, 51.277 |
| Individual UNet step, median of 40, ms | 3,078.5 | 2,562.5 |

Measured this way, the change saved 10.36 s per warm image (15.2% lower latency) and 16.7% of denoising-loop time. The matched upstream Vulkan image remained substantially faster at 2.017 s with default weights, and the previously measured strict FP32 Diffusers image took 3.575 s. Stage-specific GPU times and end-to-end wall times answer different questions.

**Diffusers parity.** We used identical initial noise within each comparison. The first three rows use strict FP32 Diffusers CUDA, the last uses the saved 25-step Diffusers fixture. The tram image used an explicit negative prompt (“fog”). All cases used guidance 7.5. RGB correlation is Pearson correlation across interleaved channels. Absolute differences are in RGB8 levels.

| Resolution, steps, prompt / seed | Correlation, original → revised | Mean absolute difference vs Diffusers, original → revised | Maximum vs Diffusers, original → revised | Maximum revised vs original |
|---|---:|---:|---:|---:|
| 256², 4, astronaut / 42 | 0.99999467 → 0.99999467 | 0.09784 → 0.09784 | 2 → 2 | 0 |
| 512², 20, astronaut / 42 | 0.99998946 → 0.99998949 | 0.02972 → 0.02963 | 2 → 2 | 1 |
| 512×256, 8, tram / 73 | 0.99999095 → 0.99999095 | 0.07937 → 0.07940 | 5 → 5 | 1 |
| 256², 25, historical astronaut / 42 | 0.99938510 → 0.99938510 | 1.01465 → 1.01465 | 35 → 35 | 0 |

A trial also tiled the 1,024-token sequence at 256². On the historical 25-step fixture this moved RGB correlation from 0.99938510 to 0.99937150 and latent mean absolute error from 0.008923 to 0.009040. We kept the original kernel for shorter sequences. The revised build reproduced both baseline 256² images and the 25-step final latent byte-for-byte. The native integration check compares a 2,048-token tile path, a 2,049-token fallback and short cross-attention with CPU attention, including logits above the naive FP32 exponential range. All 46 unit tests and the real-weight OpenCL consumer passed.

The [profile data](benchmarks/unet-4070-kernels.csv) records per-operation calls and time per guided step. The OpenCL event profiler can be built separately from the normal plugin. From the repository root, run the commands below with the same model and initial noise used by the 512² fixture. Use the regular plugin for wall-clock timing. The profiling plugin waits for each event and logs the kernel name, global launch dimensions and device nanoseconds. Sum entries between the warm `unet weights` line and `unet step 0`, then between successive step lines.

```sh
cc -std=c11 -O2 -fPIC -shared tests/profile_opencl.c -lOpenCL -o /tmp/sdzig-profile.so
zig build benchmark -- "$MODEL" "$MODEL/tokenizer/tokenizer.json" /tmp/noise512.f32 \
  /tmp/sdzig-profile.so 512 2 2 > /tmp/sdzig-profile.log 2>&1
```

### stable-diffusion.cpp and Diffusers, December 8

On the RTX 4070, the fastest stable-diffusion.cpp backend tested was Vulkan. With default weight handling it took **0.183 s** warm at 256×256 and four steps, and **1.918 s** at 512×512 and 20 steps. sdzig OpenCL took **4.838 s** and **69.126 s**, respectively. At 512×512 the two warm sdzig calls spent 62.5–62.9 s in guided denoising and 5.9–6.1 s in the VAE. The corresponding stable-diffusion.cpp Vulkan calls spent 1.76–1.77 s sampling and about 0.15 s decoding.

CPU ranking depends on the thread count. At 12 threads sdzig won the four-step test. Using six threads, the physical-core count on this Ryzen 5 5600X and the upstream default, stable-diffusion.cpp fell to **14.008 s** while sdzig took **24.951 s**. Comparing the best settings tested for each gives stable-diffusion.cpp a 1.75× speed advantage.

Both native runtimes used the same SD 1.5 component files (FP16 UNet and CLIP, FP32 VAE), the astronaut prompt, an empty negative prompt, CFG 7.5, seed 42 and the same denoising timestep indices. The C++ driver used the CPU MT19937 generator and supplied its exact Gaussian draws to sdzig. Upstream kept its normal kernel selection and conditioning cache. Its `f32` option requests conversion for eligible weights and allows mixed-precision kernels. sdzig uses FP32. Diffusers 0.38.0 / PyTorch 2.12.0 used explicit dtypes, synchronized CUDA timing and the same 512×512 noise. The earlier 256×256 Diffusers measurements below were **0.315 s** warm in strict FP32 and **0.132 s** in FP16.

Each row used one process and one context with a repeated prompt. Times in seconds include the public generation call through host RGB8, including lazy loads on the first image. Context creation, PPM/PNG writes and comparison are outside the timer. First-image measurements used existing system/driver caches. CPU rows used the official Linux Vulkan distribution's Haswell CPU backend. GPU runs used the official Vulkan release and the Linux amd64 CUDA container binaries, both identifying upstream revision `682da3a`. sdzig ran at `98bba15` with Zig 0.16.0 ReleaseFast. [Upstream source](https://github.com/leejet/stable-diffusion.cpp/tree/682da3a5331d58b9b2a42e5374cfef77227441b7)

| Runtime | Size | First (s) | Warm observations (s) | Warm median (s) |
|---|---:|---:|---|---:|
| sdzig CPU, 12 threads | 256² | 26.874 | 24.146, 24.966, 24.451 | **24.451** |
| stable-diffusion.cpp CPU, 12 threads, default weights | 256² | 39.556 | 35.882, 36.926, 33.626 | **35.882** |
| stable-diffusion.cpp CPU, 12 threads, f32 weights requested | 256² | 41.321 | 38.664, 35.981, 34.180 | **35.981** |
| sdzig CPU, 6 threads | 256² | 27.124 | 24.951, 24.968, 24.782 | **24.951** |
| stable-diffusion.cpp CPU, 6 threads, default weights | 256² | 15.369 | 14.340, 14.008, 13.667 | **14.008** |
| sdzig OpenCL | 256² | 9.406 | 4.838, 4.896, 4.827 | **4.838** |
| stable-diffusion.cpp Vulkan, default weights | 256² | 1.505 | 0.184, 0.183, 0.178 | **0.183** |
| stable-diffusion.cpp Vulkan, f32 weights requested | 256² | 1.781 | 0.223, 0.209, 0.211 | **0.211** |
| stable-diffusion.cpp CUDA, default weights | 256² | 1.471 | 0.218, 0.215, 0.215 | **0.215** |
| stable-diffusion.cpp CUDA, f32 weights requested | 256² | 1.700 | 0.253, 0.239, 0.241 | **0.241** |
| sdzig OpenCL | 512² | 73.693 | 69.027, 69.224 | **69.126** |
| stable-diffusion.cpp Vulkan, default weights | 512² | 3.243 | 1.916, 1.920 | **1.918** |
| stable-diffusion.cpp Vulkan, f32 weights requested | 512² | 3.732 | 2.045, 2.091 | **2.068** |
| stable-diffusion.cpp CUDA, default weights | 512² | 3.400 | 2.005, 2.005 | **2.005** |
| stable-diffusion.cpp CUDA, f32 weights requested | 512² | 3.688 | 2.228, 2.192 | **2.210** |
| Diffusers CUDA, FP32 (TF32 disabled) | 512² | 3.737 | 3.592, 3.558 | **3.575** |
| Diffusers CUDA, FP16 | 512² | 1.669 | 1.186, 1.166 | **1.176** |

#### Why the four-step renders diverged

At 256×256 the raw noise returned by the upstream graph matched the sdzig input byte for byte. The first UNet instead saw differently **scaled** noise. Diffusers initializes its DDIM latent to unit Gaussian noise. Upstream starts in sigma space with `sigma × noise` and scales the model input by `1 / sqrt(1 + sigma²)`. At the first of our four leading timesteps (751) the first UNet input is consequently **0.971741 × noise**. Starting its sigma-space latent at `sqrt(1 + sigma²) × noise` matches the Diffusers input. The four-step schedule also ends differently. The public upstream image options require terminal sigma zero, while the Diffusers configuration uses the first training alpha product, 0.99915. Matching that endpoint uses sigma 0.0291672 and converts the final sigma-space latent to DDIM normalization before decoding.

Only the listed boundaries changed in these upstream Vulkan graph replays. Correlations and mean absolute channel differences use the actual full-resolution RGB8 data and strict FP32 Diffusers as the reference. The 256×256 four-step image is a numerical stress fixture. The 512×512 case shows the same prompt at normal SD 1.5 resolution.

| Runtime or modification | 256², four steps, RGB correlation | Mean absolute channel difference (0–255) |
|---|---:|---:|
| sdzig OpenCL | 0.999995 | 0.098 |
| stable-diffusion.cpp, stock boundaries | 0.464320 | 69.775 |
| Match only the starting scale | 0.997770 | 3.774 |
| Match only the final step | 0.464197 | 69.790 |
| Match both | 0.997780 | 3.769 |

The reverse experiment kept the Diffusers model and kernels fixed and applied the upstream starting and ending conventions in Diffusers. Its image reached **0.992092** correlation with the stock upstream image. In this experiment the two Diffusers latent trajectories had already fallen to 0.8223 correlation after the first guided step. Smaller residual differences persist with matching boundaries. Supplying the exact Diffusers positive and negative embeddings to the aligned graph yielded 0.998155 RGB correlation. Decoding the exact Diffusers final latent with the upstream VAE yielded 0.999983. These checks locate most of the remaining error before decoding. They do not isolate an individual UNet kernel.

At 512×512 and 20 steps the starting multiplier is 0.995914. Stock Vulkan reached 0.963951 correlation with Diffusers. Matching both boundaries raised it to **0.986768**, with a mean absolute error of 2.381 channel levels. sdzig reached **0.999989**, with mean error 0.030. The comparisons cover one prompt and seed.

![Outputs from Diffusers, sdzig and the stable-diffusion.cpp boundary experiments](benchmarks/ddim-boundaries.png)

#### Timing the matched DDIM graph

Replaying the matched graph through the upstream DGL API preserves the GPU speed advantage. It uses the same persistent-context and host RGB8 timing boundaries. These observations come from separate processes from the public image API runs above.

| Vulkan weight setting | Size and steps | First (s) | Warm observations (s) | Warm median (s) |
|---|---|---:|---|---:|
| Default | 256², 4 | 1.551 | 0.189, 0.186, 0.191 | **0.189** |
| f32 requested | 256², 4 | 1.775 | 0.204, 0.200, 0.197 | **0.200** |
| Default | 512², 20 | 3.380 | 2.019, 2.014 | **2.017** |
| f32 requested | 512², 20 | 3.672 | 2.094, 2.064 | **2.079** |

To replay on Linux, point `SDCPP_SRC` at the pinned source, `SDCPP_LIB` at the matching extracted backend libraries and `MODEL` at the Diffusers-style SD 1.5 model directory. Build on a system compatible with the upstream binary's runtime libraries. The compiler only needs its public header and the header-only RNG. Loading dynamic backends from their own directory also works for CUDA and CPU. Use the device name reported by the driver.

```sh
repo="$PWD"
g++ -std=c++17 -O2 -I"$SDCPP_SRC/include" -I"$SDCPP_SRC/src" \
  "$repo/tests/bench_sdcpp.cpp" -L"$SDCPP_LIB" -lstable-diffusion \
  -Wl,--allow-shlib-undefined -o /tmp/bench_sdcpp
(
  cd "$SDCPP_LIB" || exit 1
  export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  /tmp/bench_sdcpp --write-noise 256 /tmp/noise.f32
  /tmp/bench_sdcpp "$MODEL" Vulkan0 f32 256 4 4 /tmp/upstream.ppm > /tmp/sdcpp.log 2>&1
  python3 "$repo/tests/sdcpp_ddim_graph.py" /tmp/sdcpp.log both > /tmp/aligned.dgl
  /tmp/bench_sdcpp --graph /tmp/aligned.dgl 256 4 /tmp/aligned.ppm
)
zig build -Dopencl=true
zig build benchmark -- "$MODEL" "$MODEL/tokenizer/tokenizer.json" /tmp/noise.f32 \
  "$repo/zig-out/lib/libsdzig-opencl.so" 256 4 4 /tmp/sdzig.ppm
```

The graph extractor accepts `stock`, `start`, `end` and `both`. Use backend `CPU` for the C++ driver and `cpu` in place of the Zig plugin path for CPU tests. Both benchmark runners default to 12 threads and accept `SDZIG_THREADS=6` for the physical-core comparison. For 512², regenerate the noise at size 512 and use 20 steps and three images.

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
