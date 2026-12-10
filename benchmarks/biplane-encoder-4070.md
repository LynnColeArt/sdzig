# RTX 4070 queue gaps at the VAE encoder output

The control was commit `ff3818f`, previously measured at 3.395 s per warm image with 153.8 ms of late submission. The workload was the seed-4069, 512×512 nine-channel SD 1.5 inpainting biplane, using 12-step trailing DPM-Solver++, guidance 7.5, both prompt encodings, and the same masks, source, feathering and replayed noise. [Previous measurements](biplane-skip-reuse-4070.md)

## Where the 4070 waited

For each consecutive pair of commands on the in-order OpenCL queue, we counted the positive difference between the next command's queued time and the previous command's end. After one warmup, the control showed a median 159.8 ms of late submission across three traces. The largest gap in every trace was the transition from the VAE mid-block readback to the encoder output convolution, at 26.8 ms. The next largest was 20.8 ms between a UNet skip concatenation and the following ResNet, summed over the image.

The CPU copied the 512 × 64 × 64 feature map, applied 32-group normalization and SiLU, then handed it back to OpenCL. Host code outside the plugin overlapped 22.7 ms of the gap. We aligned host and device clocks using the entry and return times of enqueue calls in 100 ms windows.

## Keeping the encoder resident

The optimized image pipeline sends the RGB tensor through the down blocks, mid block, output normalization and SiLU, 512→8 convolution and 8→8 `quant_conv` projection on one queue. It reads back the eight channels used to sample the latent. Ordered FP32 normalization preserves the host reduction order and VAE epsilon. The last two 512-channel buffers alternate as scratch for the output operations.

Encoder readbacks fell from four reads totaling 16.25 MiB to one 128 KiB read. The down-block output, mid-block output and unprojected moments also avoid a return upload. These are requested buffer sizes. The original staged path remains available for larger latent maps, capture, older plugins and resource recovery.

| Median of three warm traces | Staged | Resident |
| --- | ---: | ---: |
| Late submission, whole image | 159.81 ms | 139.20 ms |
| Late submission inside the VAE encoder | 42.78 ms | 12.79 ms |
| Late submission, final mid-block add to output convolution | 26.97 ms | 0.24 ms |
| Elapsed time, final mid-block add end to output convolution start | 30.61 ms | 1.12 ms |
| Encoder, first kernel start to last read end | 296.22 ms | 255.21 ms |
| Whole-image blocking reads | 34 | 31 |

The matched interval includes the intervening readback in the control and the normalization kernel in the optimized path. Its late submission fell by 26.73 ms (99.1%). The largest remaining command-pair gap was 23.25 ms between skip concatenation and the next ResNet. [Per-frame timings and counts](biplane-encoder-queue-4070.csv)

## Paired biplane time

Four processes each loaded the model once, warmed both paths and ran six pairs, alternating which path ran first. A diagnostic switch toggled only the combined encoder dispatch. The image timer includes generation through the final composited RGB bytes. File writes and OpenCL event profiling were outside the timed pairs. The encode timer includes pixel preparation and sampling of the latent.

| Warm median over 24 pairs | Staged | Resident | Median saving within pairs |
| --- | ---: | ---: | ---: |
| Whole image | 3,437.5 ms | 3,400 ms | 37.5 ms (1.1%) |
| VAE encode | 302.5 ms | 265 ms | 37.5 ms (12.4%) |

The resident path won all 24 pairs, saving 1–74 ms per image. The fresh staged median ran 42.5 ms above the historical 3.395 s baseline. The new median was 5 ms above that historical measurement. [Per-pair image, encoder and UNet times](biplane-encoder-pairs-4070.csv)

## Diffusers B parity

All 48 timed renders reproduced the previous native RGB bytes (Wyhash `d2c628a6e2f5e706`). Compared with the saved Diffusers B render, editable-region RGB correlation was 0.99999604 and mean absolute channel error was 0.02825 on the 0–255 scale. The 99th-percentile channel error was 1 and the maximum was 8. All 146,880 protected pixels matched the source exactly.

A separate diagnostic compared the new path with the previous plugin on the same biplane. All 32,768 FP32 moments after `quant_conv` and all 16,384 sampled latent values matched bit for bit. A forced OpenCL resource failure just before `quant_conv` exercised the staged retry and reproduced both tensors and the final image. All 53 unit tests and both real-weight integration consumers passed, including the GPU ControlNet run and a staged-versus-resident comparison on a 9×11 latent.
