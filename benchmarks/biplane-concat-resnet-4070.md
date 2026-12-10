# Recycling UNet skip inputs on the RTX 4070

The [previous benchmark](biplane-encoder-4070.md) measured a 23.25 ms delay between skip concatenations and the next ResNet, summed over one 3.400 s warm image. The control here is the same build, `965e16c`. The workload is the seed-4069, 512×512 SD 1.5 nine-channel inpainting biplane, with 12 trailing DPM-Solver++ steps, guidance 7.5, the same two prompts, source, masks, feathering and replayed noise.

## Where the time went

There are 12 up-block concatenations in each of two guidance branches at each step. For each of those 288 transitions we measured the positive difference between the queued timestamp of the first ResNet kernel and the end of the second concatenation copy. The control submitted late at all 288 transitions. In the median of three warm traces, 15.70 ms of the 22.60 ms gap overlapped the host releasing the just-copied activation. Another 4.19 ms overlapped ResNet setup and 2.51 ms overlapped kernel submission. Host attribution is approximate. We aligned clocks using the entry and return times of enqueue calls in 100 ms windows.

The plugin now accepts owned activations back into its exact-size pool. After the two device copies, a later kernel on the same in-order queue can safely overwrite the previous activation. The branch also returns its 11 owned saved skips after use. The first skip remains shared across guidance branches and the concatenation destination stays separate. Plugins without the optional callback still release inputs immediately.

An [earlier pooling trial](biplane-skip-reuse-4070.md) accepted only 144 of 552 inputs per image. This time device convolutions also draw their outputs from the pool, and a sizing trace with room for 64 buffers and 192 MiB peaked at 40 idle buffers and 139.06 MiB. The final cap went from 32 buffers and 96 MiB to 40 and 144 MiB. This bounds idle storage, excluding active tensors and the separate concatenation scratch. It is not a measurement of total device memory. Excess buffers are released and resource recovery clears the cache.

## Queue measurements

Each build ran one warmup and three profiled images. All medians are per image. Elapsed time includes dispatch delay after the command was queued.

| Warm median | Original | Reuse |
| --- | ---: | ---: |
| Concatenation to ResNet, late submissions | 288 / 288 | 54 / 288 |
| Concatenation to ResNet, late time | 22.60 ms | 1.69 ms |
| Portion overlapping activation release | 15.70 ms | 0.00 ms |
| Last copy end to first ResNet kernel start | 46.38 ms | 4.49 ms |
| Prompt branch to next concatenation, late time | 12.14 ms | 0.00 ms |
| Upsampling convolution to concatenation, late time | 13.27 ms | 16.08 ms |
| Whole-image late time | 134.60 ms | 82.80 ms |
| Whole-image elapsed time between commands | 241.22 ms | 130.65 ms |
| OpenCL memory object releases | 1,235 | 635 |
| GPU commands / blocking reads | 14,442 / 31 | 14,442 / 31 |

Reuse removed 20.91 ms (92.5%) from the measured transition and 51.80 ms across the queue. All 552 inputs fit on every warm frame. The largest remaining late interval was immediately before concatenation, after the upsampling convolution. [Per-frame measurements by resolution](biplane-concat-resnet-queue-4070.csv)

## Paired biplane time

Each of four processes loaded the model once, warmed the original and optimized OpenCL plugins separately, then ran six pairs alternating which plugin went first. Each plugin retained its own queue, weights and scratch buffers. Both used the same Zig executable, with the original plugin exercising the immediate-release fallback. The timer covers generation through final composited RGB. Switching plugins and saving the image were outside the timer. Event tracing was disabled.

| Warm median over 24 pairs | Original | Reuse | Median saving within pairs |
| --- | ---: | ---: | ---: |
| Whole image | 3,416 ms | 3,365.5 ms | 52.5 ms (1.54%) |
| UNet, sum of 12 step timers | 2,691 ms | 2,640.5 ms | 50 ms (1.86%) |
| VAE encode | 264 ms | 264.5 ms | 0 ms |

Reuse won all 24 image pairs, saving 20–83 ms. The four processes had median savings of 50.5, 40.5, 54.5 and 57.5 ms. Pairwise savings are computed before taking the median, so they can differ from the difference of the two column medians. Compared with the historical 3.400 s, the new control was 16 ms slower and the optimized build was 34.5 ms faster. [Individual paired timings and hashes](biplane-concat-resnet-pairs-4070.csv)

## Diffusers B parity

All 48 timed images and eight warmups reproduced the prior native RGB hash (`d2c628a6e2f5e706`). The saved outputs of both paths matched the previous native PPM byte for byte. Across 115,264 editable pixels, comparison with the saved Diffusers B image gave RGB correlation 0.99999604 and mean absolute channel error 0.02825 on the 0–255 scale. The 99th-percentile error was 1 and the maximum was 8. All 146,880 protected pixels matched the source.

A diagnostic plugin injected `CL_OUT_OF_RESOURCES` after the first copy of the eighth scratch concatenation. Recovery cleared a pool containing 31 idle buffers and retried with owned storage. The recovered image and the following render both matched the previous native bytes. For all 1,104 returns, the diagnostic checked the OpenCL allocation size and rejected duplicate idle handles or the borrowed scratch handle. All 53 unit tests passed. The real-weight OpenCL consumer passed with ControlNet, cancellation, and a comparison against immediate release on an odd 9×11 latent.
