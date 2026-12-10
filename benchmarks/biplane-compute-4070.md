# Tiled attention in the UNet and VAE on the RTX 4070

The control is `aa0ea2d`, the [upsampling reuse build](biplane-upsample-reuse-4070.md). Both implementations rendered the same 512×512 nine-channel SD 1.5 inpainting biplane with 12 trailing second-order DPM-Solver++ steps, seed 4069, guidance 7.5, both prompt encodings, source, mask and feathering. Computation used FP32 with TF32 disabled in PyTorch. The native runs replayed the initial noise and masked-image posterior noise from CUDA.

## Finding the compute gap

The original native frame spent 3,252 ms in GPU kernels and 67 ms waiting for the next command to be queued. A separate Diffusers activity trace showed 2,401 ms of kernels. We grouped native kernels by operation and shape, then timed the corresponding CUDA calls in Diffusers. One generic attention kernel accounted for 560 ms on seven shapes where Diffusers spent 47 ms. This exceeded the combined 3×3 convolution gap across the UNet and VAE.

| GPU time per image | Original | Tiled | Diffusers |
| --- | ---: | ---: | ---: |
| UNet cross-attention, all 77-key shapes | 280.95 ms | 40.68 ms | 28.65 ms |
| UNet self-attention, 256 tokens × 160 features per head | 97.62 ms | 12.23 ms | 8.35 ms |
| UNet self-attention, 64 tokens × 160 features per head | 1.45 ms | 0.48 ms | 0.24 ms |
| VAE self-attention, 4,096 tokens × 512 features, encoder and decoder | 180.11 ms | 14.66 ms | 9.58 ms |
| **All seven changed shapes** | **560.04 ms** | **69.04 ms** | **46.81 ms** |
| All GPU kernels | 3,251.74 ms | 2,730.27 ms | 2,400.60 ms |

Each attention entry is the median of three warm profiles, summing the relevant calls per frame before taking the median. Native timings use OpenCL kernel start and end timestamps collected after the frame. CUDA events surround scaled dot-product attention, including any internal launches. Diffusers batches the two guidance branches. Native shares the first conditioning-independent prefix. The totals reflect each implementation's actual work per image. Whole-frame CUDA kernel time comes from the union of kernel intervals in one separate PyTorch activity trace. [Attention by shape](biplane-compute-attention-4070.csv) · [Native traces](biplane-compute-traces-4070.csv) · [Diffusers runs](biplane-compute-diffusers-4070.csv)

## What changed

The old kernel assigned one workgroup to a query and head. Neighboring queries repeatedly read the same keys and values. The new path computes 32×32 tiles of query-key dot products, normalizes each row using the original 64-lane softmax, then multiplies the probabilities by the values in tiles. The two products keep the original order of FP32 fused multiply-adds. Partial tiles mask out the extra columns, including the tail of the 77-token prompt.

Attention scores share the Winograd convolution workspace on the in-order queue. The score allocation is capped at 16 MiB by splitting queries into chunks. The 4,096-token single-head VAE processes four groups of 1,024 queries. Each query still sees all 4,096 keys. The existing Winograd workspace on this workload is larger than the score requirement. No separate persistent attention buffer is needed. The tradeoff is an intermediate score write and more kernel launches.

The 40- and 80-feature self-attention paths remain unchanged. The row kernel handles unsupported shapes, missing kernels and recoverable resource errors. It can overwrite partially completed output because all three inputs remain intact.

The new path increased recorded commands from 14,442 to 15,520. Blocking reads stayed at 31. Median late submission moved from 67.06 to 63.42 ms. Most of the improvement came from reducing computation.

## Paired biplane time

Four processes each loaded the model once, warmed each plugin, then ran six pairs alternating the order. The original and optimized plugins had independent device weights, queues and buffers. Both used the same executable. The timer includes generation and compositing through final RGB bytes. Plugin switching and file writes were outside the timer, and event tracing was disabled.

| Stage | Original median | Tiled median | Median paired saving |
| --- | ---: | ---: | ---: |
| VAE encode | 265.0 ms | 182.0 ms | 83.0 ms |
| UNet, 12 steps | 2,611.5 ms | 2,280.5 ms | 332.0 ms |
| VAE decode | 427.0 ms | 344.5 ms | 81.5 ms |
| **Whole image** | **3,328.5 ms** | **2,834.5 ms** | **494.5 ms** |

The tiled path won [all 24 pairs](biplane-compute-pairs-4070.csv), saving 468–542 ms per image. The median percentage saved was 14.83%. Each saving is the median of within-pair differences. Stage times use millisecond counters and their medians need not sum to the end-to-end result.

Diffusers took 2,437.4 ms across six warm renders in two separate processes. The native median is now 397.1 ms longer (16.3%). The change closed about 55% of the original wall-time gap on this workload. Only the two native paths were paired.

## Image and kernel checks

All 48 timed images had the same RGB hash, `d2c628a6e2f5e706`. The saved outputs from each process matched the original native RGB bytes exactly. Against the saved Diffusers B render, the 115,264 editable pixels had RGB correlation 0.99999604 and mean absolute channel error 0.02825 on the 0–255 scale. The 99th percentile absolute error was 1 and the maximum was 8. All 146,880 protected pixels matched the source.

A separate direct comparison covered ten shapes and 9,099,896 FP32 outputs per variant. Both tiled attention and a build with injected OpenCL resource failures matched the original row kernel bit for bit. The failures exercised retry after prompt softmax and after writing the first chunk of VAE output. The integration tests also compare sampled GPU results with CPU attention across tile and chunk boundaries.

All 53 unit tests and the real-weight OpenCL integration suite passed, including ControlNet. The release build and the forced-fallback build each rendered the biplane twice with the original native RGB hash.

## Next compute target

The remaining 3×3 convolutions took 986.4 ms in the UNet, 127.1 ms in the encoder and 245.0 ms in the decoder. Diffusers took 794.2, 53.0 and 112.1 ms respectively. The largest individual convolution gap was the 32×32 UNet layer with 1,920 input and 640 output channels, at 67.3 ms versus 25.5 ms per image. That is the next shape to investigate. These measurements compare OpenCL kernel intervals with CUDA event timings around calls. A difference in a single category does not predict an equal reduction in image time.
