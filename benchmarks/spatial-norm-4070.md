# RTX 4070 spatial normalization and workload validation

## Spatial GroupNorm on the biplane

The baseline is `f975f47`. The new path uses one workgroup per channel group to compute the FP32 mean and centered variance with the spatial transformer's 1e-5 epsilon. A second kernel reads neighboring CHW pixels, applies the per-channel affine transform and transposes 16×16 tiles into contiguous token rows. It reuses the existing 256-byte statistics buffer on the in-order OpenCL queue. The smaller shapes and resource-failure fallback use the previous ordered kernel.

The spatial operation fell from **73.7 to 8.2 ms** per image across all 372 native calls, including the 24 small calls on the ordered kernel. Fresh Diffusers CUDA events around the corresponding 192 batched GroupNorm calls measured **5.4 ms**. Each figure is the median of three warm traces. Injecting a resource failure on all 348 new transpose launches after their statistics kernels succeeded recovered the original native RGB bytes.

Two loaded processes each warmed both variants and rendered six pairs. Within each process the order reversed between pairs. Both variants used the same SD 1.5 nine-channel checkpoint, 512×512 source, mask, feathering, prompts, 12-step DPM-Solver++ schedule, CFG 7.5 and seed-4069 CUDA noise draws. Time includes RGB output and feathering, with disk output outside the timer.

| Median across warm images | Before | After | Median saving within pairs |
| --- | ---: | ---: | ---: |
| Image | 4.954 s | 4.895 s | 48 ms |
| UNet | 3.330 s | 3.280 s | 56 ms |

Image time improved in 10 of 12 pairs, ranging from a 21 ms loss to a 118 ms saving. UNet time improved in all 12. Relative to the preceding native render, 488 pixels changed by at most one level per channel. Against saved Diffusers B, edited-region correlation was 0.99999604 and mean absolute RGB8 channel error was 0.02825. The 99th-percentile and maximum errors were one and eight. All 146,880 protected pixels retained their source RGB. [Individual paired timings](workload-pairs-4070.csv)

## Accumulated changes across workloads

The earlier endpoint is `a6f9edd`, immediately before the pointwise projection and residual-normalization changes. The later endpoint is `efd2265`, which includes those changes and spatial normalization. Each case used one warmup per mode and four alternating pairs in one loaded context. The second seed reversed the starting order. For every case we checked that the diagnostic switch reproduced the RGB bytes of each corresponding standalone plugin. Every Diffusers case had one warmup and three timed renders. Native and CUDA comparisons used FP32, TF32 disabled in the CUDA oracle, trailing second-order DPM-Solver++, 12 steps and guidance 7.5. Each implementation evaluated its own model. Native replayed the CUDA standard-normal draws.

- The biplane used the selected source and feathered mask above. The seed-4069 CUDA rerun reproduced saved B exactly.
- The owl used the 512×512 eagle source and binary ellipse from the dedicated inpainting parity fixture, the prompt “a carved wooden owl” and negative prompt “blurry.”
- The lighthouse used the four-channel SD 1.5 text-to-image model at 384×256, the prompt “a photograph of a white lighthouse on a rocky coast at dawn” and negative prompt “blurry.”

Inpainting scores cover editable pixels. We checked protected pixels separately against the source. Lighthouse scores cover the entire image. RGB errors use the 0–255 scale. The case-level data include baseline and optimized scores, p99 and maximum errors. [Case-level measurements](workload-parity-4070.csv)

| Case | Before | After | Paired saving | Diffusers | Optimized RGB correlation |
| --- | ---: | ---: | ---: | ---: | ---: |
| biplane-4069 | 5.439 s | 4.925 s | 520.5 ms | 2.312 s | 0.99999604 |
| biplane-7121 | 5.457 s | 4.909 s | 571.5 ms | 2.292 s | 0.99999868 |
| owl-4069 | 5.487 s | 4.886 s | 552 ms | 2.296 s | 0.99999390 |
| owl-7121 | 5.361 s | 4.893 s | 454.5 ms | 2.354 s | 0.99999354 |
| lighthouse-4069 | 4.809 s | 4.660 s | 135 ms | 0.992 s | 0.99999267 |
| lighthouse-7121 | 4.617 s | 4.511 s | 105 ms | 0.998 s | 0.99997288 |

The accumulated changes won all 24 pairs in this six-case sweep. In every inpainting case, every protected pixel of both native variants matched the source. Across the six optimized renders, RGB correlation ranged from 0.99997288 to 0.99999868. The largest error was 19 channel levels in the second lighthouse render, which also had the largest baseline error.

## Remaining gap on the biplane

Native OpenCL profiling used an in-order queue with profiling enabled. The diagnostic retained events until image completion and then collected timestamps. No per-launch waits were added. The CUDA run used a separate PyTorch CPU/CUDA activity trace and merged overlapping GPU activity intervals. Frame wall time includes prompt encoding, VAE encode, denoising, decode and RGB compositing. Both diagnostics reproduced their uninstrumented outputs.

| Warm diagnostic | sdzig OpenCL | Diffusers CUDA |
| --- | ---: | ---: |
| Frame wall time | 5.058 s | 2.331 s |
| GPU kernels | 2.885 s | 2.300 s |
| Explicit device copies and reads | 89 ms | 0.4 ms memcpy, 0.9 ms memset |

The native values are medians of three traces. Diffusers has one activity trace and three uninstrumented renders with a 2.322 s median. The OpenCL queue recorded 13,866 commands per measured image. Between the first and last command, 1.777 s elapsed outside recorded device execution. For 1.615 s of those gaps, the next recorded command had yet to reach its OpenCL *queued* timestamp. Another 0.266 s elapsed outside the first-to-last event span. Buffer initialization and other uninstrumented driver activity may occupy part of these intervals. The 48 blocking reads occupied 0.313 s on the calling thread, overlapping device execution. OpenCL buffer creation occupied 0.028 s of host wall time. The host measurements overlap the device spans. [Per-trace timings in milliseconds](biplane-queue-4070.csv)

### Calling-thread cost

A separate CPU-time sampler took 14,424 instruction-pointer samples on the calling thread over three warm images. Of those samples, 50.5% were inside `clReleaseMemObject`, 17.3% were inside kernel enqueue, and 6.3% were inside buffer reads. A further 23.9% were outside the six instrumented OpenCL calls, including host UNet preparation, the text encoder and VAE work. Worker-thread CPU is excluded from these percentages.

Direct timing confirmed that **5,626 buffer releases took 2.413 s of host wall time per image**. Kernel enqueue calls took 0.921 s and the 48 blocking reads took 0.304 s in this follow-up. The frame itself took 4.928 s. Those API calls can wait for work already running on the GPU. Buffer lifetime and reuse are the next experiment. A paired comparison can establish whether retaining temporary buffers across their last use reduces both the gaps between commands and end-to-end image time.

## Reusing UNet temporary buffers

On the RTX 4070, the seed-4069 biplane saved **441 ms per image** across 12 warm pairs. The baseline was `086e158`. Both modes used the same 512×512 nine-channel inpainting setup, feathering and 12-step DPM-Solver++ schedule described above. Each of two processes warmed both modes, then alternated baseline-first and reuse-first for six pairs. The timing plugin switched only buffer acquisition and return. The release plugin reproduced the saved native RGB bytes.

| Warm timing | Allocate and release | Reuse | Median saving within pairs |
| --- | ---: | ---: | ---: |
| Whole image | 4.946 s | 4.518 s | 441 ms (8.8%) |
| UNet, sum of 12 step timers | 3.307 s | 2.901 s | 412 ms (12.5%) |

Reuse won every pair for both metrics. Image savings ranged from 299 to 507 ms. Every result matched the previous native image byte for byte. Against saved Diffusers B the edited region had RGB correlation 0.99999604, mean absolute channel error 0.02825, 99th-percentile error 1 and maximum error 8 on the 0–255 scale. All 146,880 protected pixels matched the source exactly. [Individual timings and hashes](workload-pairs-4070.csv)

The largest UNet release sites in the baseline were transformer prefix and branch cleanup. The OpenCL backend now retains idle read/write buffers from those paths and the residual blocks. A request takes one buffer of the exact size out of the pool. Its owner can return it after queuing its last use because subsequent uses follow on the same in-order queue. A prefix keeps its buffers until its final branch finishes submitting work. An output passed to a skip owner stays live until that owner releases it.

| Median of three separate warm traces | Allocate and release | Reuse |
| --- | ---: | ---: |
| Buffer releases per image | 5,626 | 2,602 |
| Calling-thread wall time in buffer release | 2.451 s | 2.097 s |
| Gaps between recorded GPU commands | 1.745 s | 1.301 s |
| Portion of those gaps before the next command was queued | 1.580 s | 1.143 s |
| Recorded GPU kernel execution | 2.885 s | 2.906 s |
| Recorded commands / blocking reads | 13,866 / 48 | 13,866 / 48 |

The trace puts the gain in earlier command submission. Device kernel execution changed by 21 ms, while the pre-queue portion of the gaps shrank by 436 ms. Host API wall times overlap device execution. Each warm image reused 3,024 buffers and made 1,404 fresh allocations at the instrumented UNet allocation sites. Peak idle buffer capacity was 63.75 MiB, with a peak count of 17. This first experiment capped each backend at 64 MiB and 32 idle buffers. The pool empties on resident resource failure and backend shutdown. [Individual queue traces](biplane-queue-4070.csv)

As a second geometry check, two 384×256 lighthouse text-to-image renders at seed 7121 reproduced the prior native RGB bytes. The OpenCL release build, 52 unit tests and the real-weight GPU consumer with ControlNet passed. A separate device check exercised both pool limits, verified exclusive loans and queued write/read ordering, and forced the resource-failure handler while a borrowed buffer remained live.

## Pool capacity on the 4070

The 64 MiB limit released 876 buffers per warm image when the idle pool filled. Those releases occupied 762 ms of calling-thread time in a separate three-frame trace. We repeated the biplane with a 96 MiB cap. The larger pool held at most 92.81 MiB of idle buffers and 26 objects on this workload. Idle capacity increased by 29.06 MiB over the 64 MiB run.

| Warm biplane measurement | Original allocator | 96 MiB pool |
| --- | ---: | ---: |
| Median paired-run image time | 4.912 s | 4.397 s |
| Median paired-run UNet time | 3.300 s | 2.805 s |
| Buffer releases per traced image | 5,626 | 1,774 |
| Host wall time in buffer release | 2.451 s | 1.654 s |
| Time between commands before the next command was queued | 1.580 s | 1.070 s |
| Recorded GPU kernel time | 2.885 s | 2.921 s |

The larger pool saved a median **507 ms per image (10.3%)** and **488 ms in the UNet (14.8%)** within pairs. The image saving ranged from 394 to 561 ms, with a win in all 12 pairs. The original allocator timings in this table come from the new paired run, and the original allocator trace medians are the same as in the preceding table. Command and blocking-read counts remained 13,866 and 48. The warm pool served 3,852 of 4,428 UNet temporary-buffer requests. The 64 MiB and 96 MiB standalone and paired native images shared the same RGB bytes.

To choose the default, we also compared the two limits directly. Six alternating pairs in one context kept separate warm buffer pools while sharing weights. The 96 MiB cap won five image pairs, saving a median 39 ms (range −14 to 162 ms), and won all six UNet pairs, saving a median 67 ms. An exploratory four-pair run starting each image with an empty pool gave a 46 ms median image saving. The default is 96 MiB per backend with a 32-buffer cap. In the raw timings, `reuse96` compares the original allocator with the new default and `cap` compares 64 with 96 MiB. [Paired images and UNet timings](workload-pairs-4070.csv) · [Queue traces](biplane-queue-4070.csv)
