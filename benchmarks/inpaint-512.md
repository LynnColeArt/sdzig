# Nine-channel SD 1.5 inpainting at 512×512

sdzig and Diffusers rendered the same source and elliptical mask with the dedicated SD 1.5 inpainting checkpoint. The mask selects 78,857 pixels (30.1% of the image). The table scores only those pixels against the raw Diffusers output on the corresponding device. sdzig returned all 183,287 protected pixels byte-for-byte on both backends.

| Device | sdzig warm | Diffusers warm | sdzig / Diffusers | Masked RGB correlation | Masked RGB8 MAE | 99th percentile / maximum error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ryzen 5 5600X | 302.612 s | 115.292 s | 2.62× | 0.99999277 | 0.0299 | 1 / 4 |
| RTX 4070 | 15.613 s | 1.792 s | 8.71× | 0.99999040 | 0.0409 | 1 / 4 |

RGB8 errors are absolute differences in channel values on a 0–255 scale. The comparison image composites the same protected source pixels into the Diffusers preview. The error map uses the largest of the three channel differences at each selected pixel.

![Inpainting outputs and masked error maps](inpaint-512-comparison.png)

## Timing protocol

Each runtime reused one model instance per backend. Times are wall-clock medians of three consecutive images after one warm-up. They include prompt encoding, the masked-image VAE encode, eight DDIM steps, VAE decode, RGB8 conversion and compositing. Model loading, file I/O and the parity calculations were outside the timed region. CUDA was synchronized for timing. The CPU timings used 12 configured threads. The 4070 used OpenCL in sdzig and CUDA in Diffusers. Each runtime timed its own normal seeded RNG.

- Ryzen 5 5600X — sdzig 302.612, 308.750, 299.741 s. Diffusers 115.292, 115.411, 110.335 s.

- RTX 4070 — sdzig 15.916, 15.563, 15.613 s. Diffusers 1.842, 1.792, 1.784 s.

## Reproduction

- Use `stable-diffusion-v1-5/stable-diffusion-inpainting` at revision `8a4288a76071f7280aedbdb3253bdb9e9d5d84bb`. The harness loads the published FP16 safetensors for CLIP, UNet and VAE and executes both runtimes in FP32. Download the component configs, tokenizer, scheduler and weights under their Diffusers directory names. [Checkpoint files](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting/tree/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb)
- The source is the tracked eagle fixture. The mask is an ellipse with bounding box (95, 69) through (413, 383). The prompt is “a bronze eagle statue” with negative prompt “blurry”, strength 1.0, CFG 7.5 and seed 73. For numerical comparisons the driver replays the same scheduler and posterior Gaussian draws in Diffusers. It runs each implementation’s own encoders, denoiser, scheduler and decoder. [Source image](../.ref/hd_eagle_512.png)
- Measured with Zig 0.16.0, Diffusers 0.38.0, PyTorch 2.12.0+cu130, Transformers 4.57.0 and NVIDIA driver 580.196.11. TF32 was disabled. The default command below tests both backends. A second RTX 4070 check using `--size 128 --strength 0.5 --steps 4 --backend 4070` exercised the partial-strength path and gave masked correlation 0.99999912.

```sh
zig build -Dopencl=true
python tests/inpaint_parity.py /models/sd15-inpainting \
    "$PWD/zig-out/lib/libsdzig-opencl.so" /tmp/sdzig-inpaint-results
```

## RTX 4070 decoder optimization

The original 15.613 s image spent 4.902 s in eight UNet forwards and 5.263 s in VAE decode. Its timer grouped the remaining 5.448 s of encode and other work. A fresh baseline with an explicit encode timer gave the following breakdown on the same 512×512 masked eagle fixture.

| Median warm seconds | sdzig before | sdzig after | Diffusers |
| --- | ---: | ---: | ---: |
| VAE encode, masked image | 4.366 | 4.239 | 0.086 |
| UNet, eight denoising steps | 4.684 | 4.671 | 1.345 |
| VAE decode | 5.085 | 0.610 | 0.149 |
| **Complete image** | **14.952** | **10.288** | **1.663** |

Decode had the largest initial gap at 4.936 s. The OpenCL decoder now keeps feature maps on the 4070 from the end of the middle block through all four up blocks, the final group norm and SiLU, and the RGB convolution. A separate OpenCL trace counted 24 blocking reads requesting 1,235 MiB after the middle block before this change, and one 3 MiB RGB read afterward. Across the full decode, the counts fell from 35 to 12. These byte counts come from the read requests at the OpenCL API.

Decode was 8.34× faster. Warm full-image latency fell 4.664 s (31.2%), from 14.970, 14.881, 14.952 s to 10.052, 10.288, 10.371 s. Diffusers took 1.663, 1.661, 1.679 s. Each row uses the median of three runs after one warm-up. Native stage timers include host work and transfers. Diffusers uses CUDA events around the masked-image encode, each UNet forward and the VAE decode. The complete-image wall timer also covers text encoding, scheduler work, compositing and runtime overhead.

Across the 78,857 edited pixels, masked RGB correlation with Diffusers went from 0.99999040 to 0.99999314 and RGB8 MAE went from 0.0409 to 0.0281. The 99th-percentile and maximum channel errors remained 1 and 4. Before and after sdzig differed by at most one level. All 183,287 protected pixels matched the input exactly.

To repeat the stage comparison, append `--backend 4070 --profile-stages` to the command above.

## RTX 4070 encoder optimization

The OpenCL path keeps the RGB input convolution, the four encoder down blocks and all three stride-two convolutions on the device. The downsamplers use the unpadded input directly and supply zeroes at the right and bottom edges. The first read returns the 512×64×64 feature map for the encoder middle block.

| Warm median, 512×512 | sdzig before | sdzig after | Diffusers |
| --- | ---: | ---: | ---: |
| Masked-image VAE encode | 4.343 s | 0.520 s | 0.084 s |
| Complete eight-step inpaint | 10.403 s | 6.379 s | 1.682 s |

The baseline includes the optimized decoder. The same strength-one fixture and timing protocol gave an **8.35× faster encode** and a **38.7% reduction in image time**. The three warm image times were 10.384, 10.403 and 10.472 s before, 6.316, 6.379 and 6.512 s after, and 1.713, 1.649 and 1.682 s in Diffusers. The optimized UNet took 4.690 s for eight forwards and VAE decode took 0.626 s.

| OpenCL blocking read scope, one traced image | Reads before → after | Requested MiB before → after |
| --- | ---: | ---: |
| Input convolution through final down block | 22 → 1 | 1,208 → 8 |
| Full VAE encode, including quant convolution | 33 → 12 | 1,280.25 → 80.25 |
| Complete image | 125 → 104 | 1,378.98 → 178.98 |

The counts come from separate runs using `tests/profile_opencl.c`. The traced output matched the timed output byte-for-byte. Across 78,857 masked pixels, RGB correlation with the fresh Diffusers render improved from 0.99999314 to **0.99999933**. RGB8 mean absolute error fell from 0.02813 to **0.00291**, the 99th percentile from 1 to **0**, and the maximum from 4 to **1**. All 183,287 protected pixels matched the source exactly. The Diffusers run used Transformers 5.9.0 and reproduced the earlier reference PNG byte-for-byte.

## RTX 4070 UNet attention optimization

On the same FP32 512×512 fixture, attention accounted for 1.356 s of the original UNet gap across eight denoising steps. The largest individual shape gap was 0.619 s at 1,024 spatial tokens and 80 features per head. At that shape sdzig previously assigned one query to each workgroup. The new kernel shares 32 keys and values across 32 queries, keeps the running softmax in FP32, and reuses each loaded value across eight query accumulators per lane. The 4,096-token kernel also uses this tile. Both fit within 25 KiB of workgroup memory by reusing the key storage for values.

| Time for eight steps | sdzig before | sdzig after | Diffusers |
| --- | ---: | ---: | ---: |
| Self-attention, 1,024 tokens × 80 features/head | 0.657 s | 0.067 s | 0.038 s |
| Self-attention, 4,096 tokens × 40 features/head | 0.891 s | 0.701 s | 0.354 s |
| All self- and cross-attention, excluding projections | 1.773 s | 0.994 s | 0.417 s |
| All 3×3 convolutions | 1.106 s | 1.114 s | 0.474 s |
| **UNet** | **4.683 s** | **3.989 s** | **1.320 s** |
| **Complete image** | **6.312 s** | **5.627 s** | **1.636 s** |

The first four rows are diagnostic measurements from a warm image. They sum OpenCL kernel events or CUDA event spans around PyTorch operations. Diffusers batches the two guidance branches. At 1,024 tokens the totals cover 80 OpenCL launches or 40 batched CUDA attention calls. The final two rows are independently timed medians from three warm images. Warm sdzig UNet times were 4.628, 4.683, 4.745 s before and 3.989, 3.990, 3.979 s after. Full-image times were 6.272, 6.312, 6.431 s before and 5.604, 5.635, 5.627 s after.

With matched noise, masked RGB correlation against Diffusers changed from 0.99999933 to 0.99999932 and RGB8 mean absolute error from 0.00291 to 0.00295. Of 236,571 masked channel values, 699 differed by one and the rest matched exactly. All 183,287 protected pixels matched the source. Repeated warm renders and the OpenCL trace produced identical output.

To reproduce the CUDA breakdown, append `--backend 4070 --profile-stages --profile-unet` to the reproduction command. This writes `diffusers-unet-ops.json` from a separate diagnostic image after the timed images. For OpenCL, build `tests/profile_opencl.c` as a shared library, pass its absolute path to the same benchmark executable, and request two images. For the second image, sum the `[opencl]` kernel events between `[timing] unet weights` and `[timing] unet step 7`. Each `[opencl-attention]` line identifies the next attention kernel's query count, key count, head count and width.

## RTX 4070 UNet 3×3 convolutions

The largest of 21 measured shape gaps was the stride-one 8×8 convolution with 1,280 input and output channels. Across eight steps it took 216.7 ms in sdzig and 86.1 ms in Diffusers. With only 64 output positions, the spatial tiling used at larger resolutions leaves little parallel work. Splitting the input channels into 32 groups lets the GPU compute partial sums concurrently. A second kernel combines the sums and adds the bias. Both kernels use FP32 and share a reusable 10 MiB device buffer. [Full shape ranking with call counts](inpaint-unet-conv3-4070.csv)

| Across eight steps | sdzig before | sdzig after | Diffusers |
| --- | ---: | ---: | ---: |
| 8×8, 1,280 → 1,280, stride 1 | 216.7 ms | **43.8 ms** | 86.1 ms |
| 8×8, 2,560 → 1,280, stride 1 | 123.2 ms | **23.5 ms** | 47.7 ms |
| All UNet 3×3 convolutions | 1.103 s | **0.829 s** | 0.489 s |
| UNet denoising | 3.882 s | **3.586 s** | 1.319 s |
| Complete 512×512 inpaint | 5.466 s | **5.197 s** | 1.647 s |

Enabling only the largest-gap shape gave **3.711 s** for the UNet and **5.319 s** per image over five warm renders. The shipped version also handles the second-ranked shape, which has the same output dimensions. Compared with baseline commit `ef20a9a`, UNet time fell 7.6% and image time fell 4.9%. The largest remaining convolution gap is the 16×16, 1,280 → 1,280 shape at 149.6 ms versus 82.9 ms.

The baseline and shipped times are medians of ten warm images per version. Four processes ran in before/after/after/before order, with one warm-up and five measured images each. Diffusers times are medians of three warm renders. Kernel totals come from separate diagnostic images and include both the partial-sum kernel and the reduction. At the top shape, sdzig ran 176 convolutions and Diffusers ran 88 with both guidance branches batched. The `--profile-unet` report records CUDA convolution timings by input dimensions, channels, stride and padding. The OpenCL trace identifies the corresponding events with `[opencl-shape] conv`.

On the matched-noise fixture, masked RGB correlation changed from 0.99999932 to **0.99999930** and RGB8 mean absolute error from 0.00295 to **0.00303**. Of 236,571 masked channel values, 716 differed from Diffusers by one level and the rest matched exactly. The 99th percentile was zero, and all 183,287 protected pixels matched the source. The traced and timed sdzig outputs were byte-identical.

## RTX 4070 16×16 channel splitting

For the stride-one 16×16 UNet 3×3 convolution with 1,280 input and output channels, the new path divides the input into eight groups of 160 channels. Each workgroup computes an 8×8 spatial tile for 64 output channels. The reduction sums the eight partial results and adds the bias. Both kernels use FP32 and reuse the 10 MiB scratch buffer allocated for the 8×8 convolutions.

| 512×512 inpaint, eight DDIM steps | sdzig before (`737f30e`) | sdzig after | Diffusers FP32 |
| --- | ---: | ---: | ---: |
| Target convolution, summed GPU time | 149.3 ms | **69.2 ms** | 80.7 ms |
| UNet denoising, warm median | 3.651 s | **3.589 s** | 1.368 s |
| Complete inpaint, warm median | 5.289 s | **5.237 s** | 1.731 s |

Separate warm traces counted 112 sdzig convolutions or 56 Diffusers calls with both guidance branches batched. The new kernels spent 67.9 ms computing partial sums and 1.3 ms reducing them. For whole-image timing, we ran four processes in before/after/after/before order, each with one warm-up and five measured images. Diffusers times are medians of five warm renders. A separate single-process check kept the model loaded and alternated which path ran first in eight warm pairs. The split path was faster in all eight pairs, with median paired savings of 84.5 ms in the UNet and 105 ms per complete inpaint.

On the same dedicated SD 1.5 inpainting checkpoint and matched-noise fixture (seed 73, strength 1), masked RGB correlation with Diffusers changed from 0.999999303 to **0.999999299**. RGB8 mean absolute error changed from 0.003027 to **0.003043**. Of 236,571 masked channel values, 720 differed by one level (previously 716) and the rest matched exactly. All 183,287 protected pixels matched the source exactly.

## RTX 4070 UNet re-profile and 4,096-token self-attention

On the eight-step eagle inpaint, attention accounted for 1.032 s of sdzig GPU time and 0.447 s in Diffusers. The largest single gap was self-attention at 4,096 queries, 4,096 keys and head width 40. It took 737.5 ms in sdzig versus 374.7 ms in Diffusers, a 362.8 ms gap. For comparison, all 3×3 convolutions together were 240.1 ms behind. The fused GEGLU kernel was at most 326.3 ms behind, using only the Diffusers projection time as a lower bound on its full GEGLU time.

The new FP32 kernel computes 64 queries per workgroup, streaming 32 keys and values at a time. Each lane reuses its query and key values across a 4×8 block of dot products, then reuses probabilities and value features across a 4×10 block of outputs. It tracks the softmax maximum per query, rounds the denominator when rescaling it, and accumulates probabilities in the original key order. The tile uses 29.7 KiB of workgroup memory.

| RTX 4070, eight DDIM steps | sdzig before (`0be2f3d`) | sdzig after | Diffusers FP32 |
| --- | ---: | ---: | ---: |
| 4,096-token self-attention, summed GPU time | 737.5 ms | **215.0 ms** | 374.7 ms |
| All UNet attention, summed GPU time | 1.032 s | **0.507 s** | 0.447 s |
| UNet denoising, warm median | 3.841 s | **3.288 s** | 1.454 s |
| Complete 512×512 inpaint, warm median | 5.610 s | **5.093 s** | 1.810 s |

The attention rows use separate warm traces. At 4,096 tokens, sdzig shares the first self-attention result across guidance branches and ran 72 single-branch kernels. Diffusers ran 40 calls with both branches batched. The UNet and image rows use profiler-free sdzig timing with one model kept loaded. After warming each path, a diagnostic plugin toggled only the new kernel, reversing the order in each successive pair. The new kernel was faster in all eight pairs. Median paired savings were **560 ms for the UNet** (range 381–616 ms) and **519 ms per inpaint** (range 254–676 ms). Each path's output matched its standalone build byte-for-byte. The final standalone build took 5.154, 5.122 and 5.166 s on three warm renders. Diffusers times are medians of five warm images.

Both final renders matched their pre-optimization sdzig RGB8 outputs byte-for-byte. Each case uses the same source image, mask, scheduler and matched Gaussian draws in Diffusers. All 183,287 protected pixels matched the source on both renders.

| Masked region against Diffusers, before and after | RGB correlation | Mean absolute error (RGB8) | 99th percentile | Maximum |
| --- | ---: | ---: | ---: | ---: |
| “a bronze eagle statue”, seed 73 | 0.999999299 | 0.003043 | 0 | 1 |
| “a carved wooden owl”, seed 211 | 0.999958972 | 0.144870 | 2 | 14 |

An earlier version summed the denominator independently in four lanes. It saved another 5.5 ms across eight steps, but raised mean error on the owl to 0.151849 and its maximum to 15. Keeping the original reduction order recovered all baseline pixels on both fixtures.
