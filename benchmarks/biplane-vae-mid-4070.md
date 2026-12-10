# RTX 4070 queue gaps in the VAE mid blocks

The workload was the seed-4069, 512×512 nine-channel SD 1.5 inpainting biplane, with guidance 7.5, 12-step trailing DPM-Solver++, both prompts encoded for every image, and replayed CUDA noise. The control used commit `e8546d3` with resident CLIP and UNet timestep projections. Its previous warm median was 3.855 s. [Previous benchmark](biplane-timestep-4070.md)

## Finding the largest gap

Three warm OpenCL traces reproduced the previous 620 ms of late submission at 612.1 ms. For every consecutive pair of commands on the in-order queue, we counted the positive interval from the first command's end until the second was queued. Kernel execution, device copies and blocking reads had their own events. A trace of host calls showed where the next submission waited on CPU code.

The largest command pair by cumulative gap was convolution to convolution (238.0 ms). Convolution to attention added 98.6 ms and the reverse transition added 33.8 ms. The traces located these calls in VAE encode and decode. Between GPU calls the host normalized feature maps, applied SiLU, transposed attention inputs and outputs, and added residuals. The comparable interval inside the two VAE mid blocks accounted for 370.1 ms per image, about 60% of all late submission. For each block we measured from the preceding input-producing command's end through the last mid-block read.

## Keeping the VAE mid blocks resident

The encoder and decoder each upload the block input once, run ResNet → single-head attention → ResNet on the in-order queue, and download the result once. Normalization sums FP32 values in host order with the VAE epsilon of 0.000001. The attention normalization writes token-major rows. Q, K and V then feed the existing attention kernel directly, and the output projection adds into the saved channel-major residual. The path supports up to 4,096 latent positions. A missing dispatch, a larger map, a capture request or a recoverable resource failure can use the original path.

An initial version used the shared temporary buffer pool for four 8 MiB attention buffers. Its VAE mid-block gap fell to 6.4 ms, but it increased memory-object releases across the full image from 1,570 to 2,352. The revised version reuses the uploaded block input as attention scratch and releases the three Q/K/V buffers after the block's final read.

| Median of three warm traces per path | Original | Shared scratch trial | Final |
| --- | ---: | ---: | ---: |
| Late submission, whole image | 612.1 ms | 297.9 ms | 229.3 ms |
| Late submission, encoder and decoder mid blocks together | 370.1 ms | 6.4 ms | 5.9 ms |
| Elapsed time across those two blocks | 618.6 ms | 212.8 ms | 209.9 ms |
| Blocking reads per image | 50 | 34 | 34 |
| Memory-object release calls per image | 1,570 | 2,352 | 1,530 |

The final path recovered 382.8 ms of whole-image queue gaps (62.5%). Each mid block went from nine blocking reads to one, saving 16 reads of 8 MiB each per image. The largest remaining command-pair gap was 60.1 ms from a UNet ResNet to the prompt-dependent transformer branch. [Per-frame queue measurements](biplane-vae-mid-queue-4070.csv)

## Paired biplane time

Two independent processes each loaded the model once, warmed both paths, then ran six pairs alternating which path ran first. Within a pair, only the optional VAE mid-block dispatch changed. Image time includes compositing through final RGB bytes, with disk output and profiling outside the timer. The stage timers cover the full VAE encode and decode respectively.

| Warm median over 12 pairs | Original | Resident VAE mid blocks | Median saving within pairs |
| --- | ---: | ---: | ---: |
| Whole image | 3,857.5 ms | 3,435.5 ms | 420 ms (10.9%) |
| VAE encode | 508 ms | 297.5 ms | 213 ms |
| VAE decode | 614.5 ms | 413.5 ms | 200 ms |
| Decoder mid block alone | 311 ms | 108.5 ms | 202 ms |

The resident path won all 12 pairs, saving 379–465 ms per image. Its median was 419.5 ms below the previous 3.855 s result. Each statistic is computed from its own per-image or within-pair observations. [Individual paired measurements](biplane-vae-mid-pairs-4070.csv)

In a separate 12-pair run, the shared-scratch trial saved 428 ms against its own control. The two scratch strategies had similar paired image savings across sessions. We kept private Q/K/V scratch because its whole-image trace removed another 68.6 ms of late submission and avoided displacing UNet temporaries.

## Diffusers B parity

All timed renders reproduced the previous native RGB bytes (Wyhash `d2c628a6e2f5e706`). Against saved Diffusers B, the editable region retained RGB correlation 0.99999604 and mean absolute channel error 0.02825 on the 0–255 scale. The 99th-percentile channel error was 1 and the maximum was 8. All 146,880 protected pixels matched the source exactly.

A separate diagnostic compared the encoder and decoder mid-block outputs directly. All 4,194,304 FP32 values matched the former path bit for bit. The previous plugin and a forced resource failure after the Q/K/V projections also reproduced the original image and mid-block tensors. The 384×256 lighthouse matched its previous native bytes. All 52 unit tests and the real-weight OpenCL consumer with ControlNet passed, including a comparison with the new dispatch disabled on an odd, rectangular latent.
