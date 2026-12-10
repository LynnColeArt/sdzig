# RTX 4070 UNet timestep projections

The 512×512 SD 1.5 inpainting biplane took 3.855 s with GPU timestep projections. The host-projection control took 4.084 s in the same experiment. The median saving within pairs was 213.5 ms (5.3%). The previous run of the control measured 4.139 s. [Previous CLIP experiment](biplane-clip-4070.md)

## Queue gap

After the UNet input convolution, the host used to project the activated timestep embedding for 22 ResNet blocks. On the resident path the host now uploads one 320-element sinusoidal vector per step. Two FP32 embedding layers apply SiLU, then 22 projections produce device buffers that both guidance branches borrow. The ordered dot products start at the bias and visit input channels in the same order as the host. On SD 1.5 the cached weights and biases total 106.34 MiB, and the live timestep buffers require 90 KiB per step.

| Median over three warm traces, summed over 12 steps | Host projections | GPU projections |
| --- | ---: | ---: |
| Waiting for the host to submit work at this boundary | 213.870 ms | 0.787 ms |
| Input convolution end to first ResNet kernel start | 214.989 ms | 12.870 ms |
| GPU timestep kernel execution | 0 ms | 11.567 ms |
| Blocking reads over the whole image | 50 | 50 |

The baseline was commit `41cf025`. Each trace covered every kernel, buffer copy and blocking read in one generation. At each of the 12 boundaries we summed positive intervals from the previous command's end to the next command's queued timestamp, including intervals between projection kernels. This accounts for 213.1 ms of recovered submission time (99.6%). Counting the GPU work as well, the boundary shortened by 202.1 ms. Each image launched 288 projection kernels. [Per-image queue measurements](biplane-timestep-queue-4070.csv)

## Paired image time

Two processes each loaded the model once, warmed both paths and ran six pairs, alternating which path ran first. We switched only the timestep implementation. Both paths used seed 4069, guidance 7.5, 12-step trailing DPM-Solver++, resident CLIP for both prompts, and the same source, masks and replayed noise. Image time includes compositing through the final RGB bytes. Disk output and event tracing were outside the paired timer.

| Warm timing | Host projections | GPU projections | Median saving within pairs |
| --- | ---: | ---: | ---: |
| Whole image | 4.084 s | 3.855 s | 213.5 ms (5.3%) |
| UNet, sum of 12 step timers | 2.9095 s | 2.6865 s | 221 ms (7.6%) |

The GPU path won all 12 pairs, with savings from 32 to 289 ms. Its median was 284 ms below the historical 4.139 s result. [Individual paired timings](biplane-timestep-pairs-4070.csv)

## Diffusers B parity

Both modes reproduced the previous native biplane bytes in every timed render (RGB Wyhash `d2c628a6e2f5e706`). Compared directly with the saved Diffusers B render, the editable region had RGB correlation 0.99999604 and mean absolute channel error 0.02825 on the 0–255 scale. The 99th-percentile channel error was 1 and the maximum was 8. All 146,880 protected pixels matched the source exactly.

In a separate diagnostic render, we captured the timestep vector at every ResNet invocation in both guidance branches. All 480,000 FP32 values across 516 invocations matched the host projections bit for bit. The diagnostic reads were disabled for timing. The previous plugin, and a plugin forced to run out of resources at the thirteenth projection dispatch, both reproduced the native image. The 384×256 lighthouse fixture also retained its previous RGB bytes. All 52 unit tests and the real-weight OpenCL integration consumer with ControlNet passed.
