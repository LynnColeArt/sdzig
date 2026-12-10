# Reusing the UNet up-block skip buffer on the RTX 4070

The workload was the seed-4069, 512×512 nine-channel SD 1.5 inpainting biplane with 12-step trailing DPM-Solver++, guidance 7.5, both prompt encodings, and replayed CUDA noise. The baseline was commit `be1ff89`, previously measured at 3.247 s warm with 12.1 ms of late submission overlapping skip-buffer releases. [Previous benchmark](biplane-prompt-hash-4070.md)

## Identifying the released buffer

The previous trace identified the release call by line number. This trace tagged the actual OpenCL memory object produced by concatenating the current up-block activation and its saved down-block skip. Across three warm baseline frames, the tagged object accounted for 13.3 ms of late submission at the ResNet-to-prompt-branch boundary. Releases of other skip objects accounted for 0.0 ms there.

All 12 up-block ResNets concatenate inputs once per guidance branch per step, or 288 times per image. Each input to the concatenation has its own lifetime. Only its destination is needed as scratch. The backend now keeps one destination that grows to the largest request, 15 MiB on this workload. Each ResNet enqueues its reads before the next up block overwrites the buffer on the same in-order queue. Both paths issue the same two device copies, in channel order. The backend releases the scratch on shutdown or resource recovery. Older plugins and recoverable scratch failures use the original owned allocation.

## Queue profile

Each variant ran a warmup followed by three traced images. For consecutive commands on the queue we summed the positive interval between the previous command's end and the next command's queued time. At the 372 transitions from a device ResNet prefix to the prompt-dependent transformer branch, we intersected those intervals with host-side release calls. Enqueue entry and exit timestamps constrained the host-to-device clock offset in 100 ms windows.

| Warm median per image | Original | Reused concatenation |
| --- | ---: | ---: |
| Release time overlapping late submission at the target boundary | 13.3 ms | 0.0 ms |
| All late submission at that boundary | 15.5 ms | 0.0 ms |
| Prior command end to next command start at that boundary | 46.4 ms | 0.45 ms |
| Whole-image late submission | 197.5 ms | 153.8 ms |
| Concatenation allocations / releases | 288 / 288 | 0 / 0 |
| All OpenCL memory-object release calls | 1,530 | 1,242 |
| Recorded GPU commands / blocking reads | 14,444 / 34 | 14,444 / 34 |

The warm trace observed 288 reuses per image and zero late submissions at the targeted transitions in each of three renders. Whole-image late submission fell by 43.7 ms. [Per-frame timings and counts](biplane-skip-reuse-queue-4070.csv)

## Paired biplane time

Four processes each loaded the model once, warmed both paths, and ran six pairs alternating which mode ran first. The benchmark switch selected either an owned concatenation per block or the reusable destination. Image time includes generation and compositing through the final RGB bytes. File writes and event tracing were outside the paired timer.

| Warm median over 24 pairs | Original | Reused concatenation | Median saving within pairs |
| --- | ---: | ---: | ---: |
| Whole image | 3,422 ms | 3,394.5 ms | 24 ms (0.7%) |
| UNet, sum of 12 step timers | 2,674 ms | 2,651 ms | 23 ms (0.9%) |

Reuse won 19 of 24 image pairs. Individual changes ranged from 31 ms slower to 122 ms faster. The control ran 175 ms slower than the historical 3.247 s, and the optimized median was about 148 ms above that historical result. [Individual paired measurements and RGB hashes](biplane-skip-reuse-pairs-4070.csv)

## Recycling the consumed inputs

A second trial returned the consumed current activations and popped down-block skips to the existing 96 MiB temporary pool after enqueueing their reads. It preserved the first skip for reuse by the other guidance branch. The pool accepted 144 of 552 returns per warm image, reducing total memory-object releases from 1,242 to 1,110. Whole-image late submission measured 149.0 ms in three traces.

To test whether that helped image time, we timed the original, concatenation-only, and extra-recycling paths in 12 same-context triplets across two processes. Each process warmed all modes and ran all six permutations. Relative to concatenation reuse alone, recycling the inputs saved a median of 0.5 ms, won 6 of 12 comparisons, and ranged from 84 ms slower to 45 ms faster. We kept concatenation reuse alone as the default. [Three-way paired measurements](biplane-skip-reuse-triplets-4070.csv)

## Diffusers B parity

Every timed render reproduced the prior native RGB bytes (Wyhash `d2c628a6e2f5e706`). Against the saved Diffusers B render, the editable region had RGB correlation 0.99999604 and mean absolute channel error 0.02825 on the 0–255 scale. The 99th-percentile channel error was 1 and the maximum was 8. All 146,880 protected pixels matched the source exactly.

The production build reproduced the native bytes on its first and repeat renders, with the previous plugin, and with a resource failure injected after the first device copy on every seventeenth scratch request. A direct OpenCL check queued distinct patterns across growth and reuse, verified the earlier results, and exercised resource-pressure cleanup. All 53 unit tests and the real-weight OpenCL consumer with ControlNet passed, including comparison with owned concatenations on an odd rectangular latent.
