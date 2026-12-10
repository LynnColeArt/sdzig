# RTX 4070 queue gap before the prompt-dependent transformer branch

The baseline was `983a341`. The workload was the seed-4069 512×512 SD 1.5 nine-channel inpainting biplane, using 12-step trailing DPM-Solver++, guidance 7.5, both prompt encodings, the saved masks and the same replayed noise. The previous baseline measured 3.436 s per warm image and 60.1 ms of late submission between the ResNet and prompt-dependent branch. [Previous benchmark](biplane-vae-mid-4070.md)

## What held up the queue

Each of the 16 cross-attention modules checked its cached keys and values by hashing the full 77 × 768 FP32 CLIP embedding with FNV-1a. Both guidance branches made this check at every denoising step, even on cache hits. That meant 384 hashes over 86.6 MiB per image. The optimized UNet fingerprints the active rows once at the start of each conditioned pass, then passes the embedding and fingerprint together to each module. Each module still owns its own projections, checks the content hash and shape, and tracks its own revision. With 24 hashes, the same workload scans 5.4 MiB.

We collected OpenCL queued, start and end timestamps for one warmup followed by three traced images per path. The target was the 372 adjacent transitions from the final command of a device ResNet prefix to the first command of the prompt branch. We summed positive differences between the next command's queued time and the preceding command's end. The 12 second guidance branches that reuse the first prefix enter from a different command and are outside that count. Separately, host timestamps bracketed the embedding hash itself. Calibrating the host and device clocks against enqueue intervals in 100 ms windows let us estimate how much hashing coincided with the target queue gap.

| Per-image median of three warm traces | Hash per block | Hash per branch |
| --- | ---: | ---: |
| Late submission at the target boundary | 63.0 ms | 14.2 ms |
| Time inside the hash overlapping that gap | 45.4 ms | 0.0 ms |
| Elapsed time from prior command end to next command start at that boundary | 93.6 ms | 30.8 ms |
| Elapsed host time inside all embedding hashes | 80.3 ms | 5.0 ms |
| Late submission across the entire image | 241.4 ms | 183.3 ms |
| Recorded GPU commands / blocking reads | 14,444 / 34 | 14,444 / 34 |

The targeted gap fell by 48.7 ms (77.4%). In the optimized trace, about 12.1 ms of the remaining gap overlapped device-buffer release at the skip-release call and 2.0 ms overlapped submission of a buffer copy. [Per-frame timings and counts](biplane-prompt-hash-queue-4070.csv)

## Paired biplane time

Four processes each loaded the model once, warmed both modes and ran six pairs alternating which mode went first. A benchmark-only switch selected where to hash. Both modes used the same FNV-1a key, K/V cache and OpenCL plugin. Profiling was disabled for the timed pairs. Image time covers generation and feathering through the final RGB bytes, with disk writes outside the timer.

| Warm median | Hash per block | Hash per branch | Median saving within pairs |
| --- | ---: | ---: | ---: |
| Whole image | 3,292 ms | 3,246.5 ms | 46 ms (1.4%) |
| UNet, sum of 12 step timers | 2,580 ms | 2,532.5 ms | 39.5 ms (1.5%) |

The optimized path won all 24 image pairs, saving between 11 and 83 ms. Its median was about 190 ms below the historical 3.436 s. The current control also ran faster than that historical measurement, so the attributable improvement is the 46 ms paired saving. [Individual paired timings and hashes](biplane-prompt-hash-pairs-4070.csv)

## Diffusers B parity

All 48 timed renders reproduced the prior native biplane bytes (RGB Wyhash `d2c628a6e2f5e706`). Against the saved Diffusers B render, masked-region RGB correlation was 0.99999604 and mean absolute channel error was 0.02825 on the 0–255 scale. The 99th-percentile channel error was 1 and the maximum was 8. All 146,880 protected pixels matched the source.

The production binary reproduced the same RGB bytes on its first and repeat renders. All 53 unit tests passed, including the check for mutated embedding storage and inactive trailing rows. The real-weight CPU and OpenCL integration consumers passed, including guided prediction checks on CPU and ControlNet and prompt-cache tests on the GPU.
