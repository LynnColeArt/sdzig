# Reusing UNet upsampling buffers on the RTX 4070

The [previous benchmark](biplane-concat-resnet-4070.md) measured a 16.08 ms queue gap before skip concatenation and a 3.3655 s warm image (3.366 s rounded). The control here was that same commit, `937bd5d`. The workload was the seed-4069, 512×512 SD 1.5 nine-channel inpainting biplane, with 12 trailing DPM-Solver++ steps, guidance 7.5, both prompts, the same source, masks, feathering and replayed noise.

## What held up concatenation

Three upsampling stages per guidance branch give 72 transitions per image. For each transition we measured the positive interval from completion of the last upsampling convolution kernel until the first concatenation copy was queued. Median late submission was 15.17 ms over three warm control traces. Releasing the input activation overlapped 6.38 ms and releasing the enlarged intermediate overlapped 7.51 ms. We estimated overlap using host timestamps around each enqueue to align the clocks in 100 ms windows.

The first trial returned both buffers to the general pool. This eliminated the target gap, but the 40 slots filled up. The pool rejected 48 other returns per image, and the following concatenation-to-ResNet gap rose to 8.79 ms. Allowing more storage brought that gap below a millisecond but took 153.125 MiB of idle storage.

Instead, the UNet now borrows the existing concatenation buffer for nearest-neighbor resize. The previous ResNet consumes its contents before the resize overwrites them. The convolution reads the enlarged tensor before the next concatenation. The in-order queue guarantees this ordering. The original activation returns to the exact-size pool at its pre-resize dimensions. The convolution output stays live until concatenation.

The pool now has 43 slots and the same 144 MiB cap. Peak idle storage rose from 139.06 to 143.13 MiB, excluding live tensors and the existing 15 MiB concatenation buffer. These are requested sizes. The resize never grows that buffer. It uses separate storage when the buffer is absent, too small or aliases the input. Older plugins and the VAE decoder retain the original resize entry point.

## Queue profile

The initial control after an idle period ran unusually quickly, measuring a 12.56 ms target gap. We repeated the control after the sizing trials for a sustained-load comparison. Both variants ran one warmup followed by three traced images. Wall-clock speed is evaluated separately with interleaved pairs.

| Median per warm image | Original | Reuse |
| --- | ---: | ---: |
| Late upsampling-to-concatenation transitions | 72 / 72 | 0 / 72 |
| Late submission at these transitions | 15.17 ms | 0.00 ms |
| Last convolution end to first copy start | 29.48 ms | 0.09 ms |
| Concatenation to ResNet late submission | 1.21 ms | 0.75 ms |
| Whole-image late submission | 78.28 ms | 69.18 ms |
| Whole-image elapsed time between commands | 120.33 ms | 97.88 ms |
| OpenCL memory object releases | 635 | 491 |
| Commands / blocking reads | 14,442 / 31 | 14,442 / 31 |

All 144 targeted releases disappeared. The whole queue recovered 9.10 ms of late submission as some other intervals grew, including a 2.37 ms increase before VAE decoder resizes. The host spends more time waiting at the existing blocking reads because fewer buffer releases wait for queued work. Host wait times overlap GPU work and cannot be added to the queue gaps. [Per-frame measurements by resolution](biplane-upsample-reuse-queue-4070.csv)

## Paired biplane time

Four processes each warmed both OpenCL plugins, then ran six pairs alternating which variant went first. Each plugin retained its own weights, buffers and queue. A diagnostic switch in the shared Zig executable restored immediate release of the resize input for the original plugin. Timers include generation and final RGB compositing. Plugin selection, file writes and profiling were outside the timed work.

| Warm median over 24 pairs | Original | Reuse | Median saving within pairs |
| --- | ---: | ---: | ---: |
| Whole image | 3,353.5 ms | 3,348.5 ms | 8.5 ms (0.25%) |
| UNet, sum of 12 step timers | 2,632.5 ms | 2,627 ms | 8 ms (0.30%) |

The optimized median was 17.5 ms below the rounded 3.366 s reference and 17 ms below the unrounded result. The fresh control itself was 12 ms faster than the previous run. Taking the median of the 24 individual differences gives an 8.5 ms saving, whereas subtracting the two column medians gives 5 ms.

Reuse won 15 pairs, tied once and lost eight. Individual results ranged from 17 ms slower to 46 ms faster. Each of the four processes had a positive median saving (12.5, 8, 11 and 14 ms). The image-time effect is small relative to run-to-run variation. [Individual paired timings and hashes](biplane-upsample-reuse-pairs-4070.csv)

## Diffusers B parity

All 48 timed renders and eight warmups reproduced the previous native RGB hash (`d2c628a6e2f5e706`). Both saved outputs matched the previous native image byte for byte. Across the 115,264 editable pixels, RGB correlation with the saved Diffusers B image was 0.99999604. Mean absolute channel error was 0.02825 on the 0–255 scale, with a 99th percentile of 1 and a maximum of 8. All 146,880 protected pixels matched the source.

All 53 unit tests and the real-weight OpenCL consumer passed, including ControlNet and independent fallback checks for concatenation and resize on a 9×11 latent. The production executable also reproduced the native bytes with the previous plugin.

One diagnostic forced a resource error between concatenation copies. It checked 1,248 activation returns across two generations for exact sizes and duplicate ownership. The first image borrowed scratch for 69 resizes and allocated three temporaries. The warm image borrowed it for all 72. Another diagnostic forced a resource error after enqueueing a resize into shared storage, before its convolution. The backend cleared the scratch and pool, and the guidance pass retried. Both recovered images and their following renders matched the previous native bytes.
