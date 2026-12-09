# RTX 4070 queue gaps and CLIP prompt encoding

The baseline is `87b6470`, with the 96 MiB UNet buffer pool. The workload is the seed-4069, 512×512 biplane with the nine-channel SD 1.5 checkpoint, saved source, mask, feathering and CUDA noise draws, 12-step trailing DPM-Solver++, and guidance 7.5. Each image fully encodes both prompts.

## Where the host held up the queue

We collected queued, start and end timestamps for every kernel, device copy and explicit read. For consecutive commands on the in-order queue, pre-queue time is the positive difference between the next command's queued timestamp and the previous command's end. Host timestamps bracketing enqueue calls constrain the device-to-host clock offset in 100 ms windows. Interpolating those offsets let us intersect the gaps with host spans for the two CLIP calls. Each configuration had one warmup and three traces. Event timings were collected after the frame.

The baseline reproduced 1.085 s of pre-queue time against the earlier 1.070 s. The largest individual gap was between the final VAE encoder convolution and the first UNet convolution. Of the 243 ms at that boundary, 232 ms coincided with the negative prompt's CLIP encoder. The positive prompt also ran on the CPU, before the first recorded GPU command. The 12 transitions from the UNet input convolution to the first residual block accounted for another 212 ms across steps, where the host prepares timestep projections.

## What changed

The OpenCL plugin evaluates the six linear projections in each of CLIP's 12 layers. Each tile shares input and filter loads, starts each sum at the bias and visits channels in CPU order with FP contraction disabled. The model's CLIP projection weights and biases occupy about 324.3 MiB of additional device buffer capacity. An older plugin or a declined launch uses the CPU projection. Causal attention on the host computes only the visible prefix and accumulates contiguous value channels in key order.

In the projection-only trial, negative prompt encoding still occupied 146 ms, including repeated work between the value and output projections. The final path skips masked score calculations and masked value products. Keeping the other CLIP operations on the host adds 72 blocking projection reads per prompt, or 144 per guided image.

| Median of three warm traces | Baseline | GPU projections | GPU projections and shorter causal attention |
| --- | ---: | ---: | ---: |
| All pre-queue gaps | 1,085 ms | 1,121 ms | 1,006 ms |
| Pre-queue gaps over the original span, from VAE down to final read | 1,085 ms | 988 ms | 928 ms |
| Pre-queue time from last VAE encode convolution to first UNet convolution | 243 ms | 146 ms | 89 ms |
| Pre-queue time overlapping negative CLIP | 232 ms | 133 ms | 77 ms |
| Negative CLIP wall time | 232 ms | 146 ms | 90 ms |
| Positive CLIP wall time | 247 ms | 144 ms | 89 ms |
| Blocking reads per image | 48 | 192 | 192 |

The original queue span lost 156 ms of pre-queue time. With GPU projections, the first recorded GPU command now occurs during positive-prompt encoding. That earlier work contributes roughly 75 ms of visible pre-queue time in the optimized trace. Counting every recorded command, the gaps fell by 79 ms. These are intervals before submission to the measured queue. [Per-frame measurements](biplane-clip-gaps-4070.csv)

## Paired image time and parity

Two processes each warmed both paths in one loaded context and then ran six pairs, alternating which path ran first. A diagnostic switch selected the original CLIP implementation or both changes together. Timing includes generation and feathering through the final RGB bytes. Disk output and profiling are outside the timer. The previous benchmark measured the baseline at 4.397 s. It measured 4.606 s when rerun alongside this change.

| Median over 12 warm pairs | Baseline | Optimized | Median saving within pairs |
| --- | ---: | ---: | ---: |
| Whole image | 4.606 s | 4.284 s | 324.5 ms (7.0%) |
| Positive text encoder | 241.5 ms | 86.0 ms | 157.5 ms |
| UNet, sum of 12 step timers | 2.955 s | 2.947 s | 5.5 ms |

The optimized path won all 12 image pairs, with savings between 265 and 389 ms. Both paths reproduced the previous native RGB bytes in every pair. Against saved Diffusers B, the editable region retained RGB correlation 0.99999604 and mean absolute channel error 0.02825 on the 0–255 scale. The 99th-percentile error was 1 level and the maximum was 8. All 146,880 protected pixels matched the source exactly. [Individual paired timings and RGB hashes](workload-pairs-4070.csv)

The production build also reproduced the prior native biplane when run with the old plugin and when every eleventh CLIP projection was forced to return a resource failure. A 384×256 lighthouse at seed 7121 retained its previous RGB bytes. All 52 unit tests and the real-weight GPU consumer with ControlNet passed. The consumer checks all 77 embedding rows for two different prompts against CPU projections.
