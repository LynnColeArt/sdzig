# Forecasting the guidance residual in SD 1.5 inpainting

Can an eight-step sampler run the positive UNet branch every step and forecast the correction from the negative prompt twice? For positive and negative noise predictions p and n, define d = p − n. The usual CFG prediction is p + (w − 1)d. At w = 7.5, an error in the cached difference enters the guided prediction with a factor of 6.5. sdzig's guidance branches already share a prefix, so the native time saved by dropping one branch would have to be measured directly.

The original CIFAR-10 study fit a global derivative basis that explained 77.65% of training energy but lost on held-out trajectories. Its spatial study found that even the dense oracle for the fixed low-frequency basis exceeded the error budget. The current pilot changes the target to a per-trajectory guidance difference. Skipping a guidance branch also has direct precedent in Adaptive Guidance. [Derivative-snapshot POD](https://arxiv.org/abs/1501.02004) · [Product-graph sampling](https://arxiv.org/abs/1809.10049) · [Adaptive Guidance](https://arxiv.org/abs/2312.12487)

## Two skipped branches

The experiment uses the dedicated nine-channel checkpoint, the 512×512 eagle source and elliptical mask, and negative prompt “blurry.” The two positive prompts are “a bronze eagle statue” and “a carved wooden owl”, each with seeds 73 and 211. The production parity fixture uses the leading DDIM grid. This experiment uses trailing spacing so seven-, eight- and forty-step schedules start at the same training timestep (999). All methods reset the same CUDA generator for a given seed and use full strength, FP32 and the same VAE and text encoder. The 40-step DDIM image is a numerical reference. Image preference was not scored.

On the fifth and seventh evaluations of eight, the experimental paths run only the positive batch item. They close the loop by feeding their own prediction back to the scheduler. Drop sets d to zero. Hold uses the most recent measured d. Secant extrapolates from the two most recent measured differences in log signal-to-noise ratio. The coarse secant averages the secant increment over nonoverlapping 2×2 latent cells before adding it to the last full-resolution d. Its spatial assumption applies only to the predicted change. Seven fully guided steps cost the same 14 branch evaluations as six fully guided and two positive-only steps.

The deferred variant holds d at a skipped step and waits for the next measured residual. In coordinates z = x / sqrt(a) and σ = sqrt((1 − a) / a), a DDIM step adds (σ_next − σ_now) times the guided noise estimate to z. Interpolate d at the missed σ between its two measured neighbors. On the next step, add the missed guidance difference times the ratio of the missed and current σ increments. This exactly corrects the integrated guidance term when d is affine in σ and the branch predictions are independent of the perturbation. A real UNet sees a perturbed latent at the correction step.

| Method | Branch evaluations | Image time (s) | Masked MAE vs 8-step DDIM | Masked MAE vs 40-step DDIM |
| --- | ---: | ---: | ---: | ---: |
| 8-step DDIM | 16 | 1.644 | 0.000 | 8.792 |
| 7-step DDIM | 14 | 1.465 | 5.242 | 9.145 |
| 7-step DPM-Solver++ (second order) | 14 | 1.481 | 4.627 | 10.062 |
| Drop guidance on skipped branches | 14 | 1.527 | 4.024 | 9.084 |
| Hold the last guidance difference | 14 | 1.522 | 4.230 | 8.904 |
| Secant | 14 | 1.490 | 4.642 | 8.906 |
| Coarse secant | 14 | 1.502 | 4.413 | 8.874 |
| Deferred correction | 14 | 1.501 | 4.146 | 8.991 |

Each column is the median over four cases. Errors are mean absolute channel differences on the 0–255 scale over 78,857 masked pixels. Times are synchronized Diffusers CUDA pipeline wall times on an RTX 4070, including encode/decode and an in-memory PIL output. The UNet ran with batch two on full steps and batch one on skips. Both batch shapes were warmed and method order rotated across cases. There was one timed image per case/method. These times do not estimate a native OpenCL speedup. [Per-case scores and timings](denoising-guidance-4070.csv)

The screen required sub-one-level masked MAE versus eight-step DDIM on every case and a lower median error versus forty-step DDIM than both equal-budget solvers. The coarse secant met the second criterion. On individual cases it beat each solver twice and hold once. Its masked MAE versus eight-step DDIM ranged from 1.994 to 4.800 levels. The deferred correction beat hold on one of four cases against each reference. Its median error against eight-step DDIM fell from 4.230 to 4.146, while median error against forty-step DDIM rose from 8.904 to 8.991. The earlier pilot and the rerun with deferred correction produced identical RGB error scores for every shared case and method. No predictor passed the fidelity gate.

## Moving a single skip

A second test holds the most recent d at just one of the seven eligible steps. All subsequent steps use fresh positive and negative predictions on the perturbed trajectory. On two calibration cases we swept all seven positions. We then locked the position with the lowest worst-case final masked MAE across the pair and evaluated it on two new prompts and seeds.

For a deterministic DDIM transition from t to s with cumulative signal powers a_t and a_s, the coefficient of the predicted noise is B = sqrt(1 − a_s) − sqrt(a_s/a_t) sqrt(1 − a_t). On the dense trajectory we also measured |B| (w − 1) RMS(d_t − d_previous). This gives the immediate latent error attributable to holding the residual, with the current positive prediction fixed. It uses the true current residual, so it is an offline diagnostic. The final RGB measurement includes later UNet responses, decoding and any change in floating-point arithmetic from evaluating the positive branch at batch one.

On the wooden owl (seed 211), skipping the second evaluation gave the **smallest** local latent RMS (0.0156) and the **largest** final masked MAE (10.74). Skipping the seventh gave the **largest** local RMS (0.0582) and a smaller final MAE (3.71). On the eagle (seed 73) the best final error occurred at the seventh evaluation (0.70). The minimax choice was the eighth and last evaluation. Its final errors were 1.35 and 3.45 on the calibration cases, then **0.83** for “a blue porcelain teapot” (487) and **1.80** for “a red fox in snow” (991). A fixed late skip also missed the one-level target. [Single-step interventions](denoising-single-skips-4070.csv)

A follow-up could perturb one *spatial band* of d at a time, score the eventual masked RGB change, then test whether a signal available before the negative branch runs can predict that change on new masks and seeds. Controls should include the fixed late skip, residual hold and a cheaper fully guided solver. An adaptive rule must account for the cost of its own observations and be allowed to take the exact path.

## Reproduction

Run from the repository root with the Diffusers environment used by the inpainting fixture. Supply the local checkpoint directory with its FP16 weight variant. Each command writes its own CSV in the destination.

```sh
python tests/denoising_probe.py /models/sd15-inpainting /tmp/sdzig-guidance
python tests/denoising_probe.py /models/sd15-inpainting /tmp/sdzig-guidance --map-skips
```

## Balloon and biplane solver timings

Two 512×512, 28-step DDIM edits selected in the mask pilot served as timing controls. Both used the mountain valley source. The balloon used seed 7121 and the original ellipse (52, 91, 246, 302). The biplane used seed 4069 and the ellipse (307, 86, 546, 317) dilated by 80 pixels. Both rerendered controls matched the pilot images byte-for-byte. In the subsequent visual review, the reviewer rejected every biplane render, including the 28-step control, for missing or unreadable wings. Exclude that fixture when deciding which solver preserves an acceptable edit. A replacement reference needs a recognizable upper and lower wing pair.

The 12- and 16-step options used plain DDIM, second-order DPM-Solver++, or DDIM with the coarse guidance secant described above. The forecast skipped the negative branch on alternating evaluations in the second half, indices 6, 8 and 10 at 12 steps, and 8, 10, 12 and 14 at 16. All methods used the same seed per fixture, strength 1.0, CFG 7.5, trailing timestep spacing and FP32.

| Method | Steps | Branch evaluations | Warm image time |
| --- | ---: | ---: | ---: |
| DDIM | 28 | 56 | 5.209 s |
| DDIM | 12 | 24 | 2.383 s |
| DPM-Solver++ | 12 | 24 | 2.372 s |
| DDIM with coarse guidance forecast | 12 | 21 | 2.174 s |
| DDIM | 16 | 32 | 3.080 s |
| DPM-Solver++ | 16 | 32 | 3.054 s |
| DDIM with coarse guidance forecast | 16 | 28 | 2.810 s |

Image time is the median of six synchronized Diffusers CUDA renders on the RTX 4070, three per fixture, with shuffled execution order within each timing block. It includes prompt and VAE processing, denoising, PIL conversion and source compositing. File I/O is outside the timer. Each method returned identical pixels on repeated renders, and protected pixels matched the source. The blind ballot asks which candidates satisfy prompt match and scene fit separately, with the 28-step control concealed among the candidates. [Per-render timings](inpaint-qualified-solvers-4070.csv)

## Replacement biplane reference

The reviewer preferred a fully framed side view with visible upper and lower wings. The uploaded reference matched the saved 28-step RGB8 output exactly (SHA-256 of RGB bytes `d0d7251a93a750789916e2ab2f32971df408ba1749896accafbde1d0d268f626`). This is a new fixture. The prompt was “Color photograph of one small red Stearman biplane flying above a mountain valley at sunset, seen from the front at a three-quarter angle. Full airplane in frame, two stacked broad wings connected by struts, spinning nose propeller, landing wheels.” with negative prompt “cropped, cut off, close up, wingless, broken wings, monoplane, bird, letters, text”. On the original 512×512 mountain-valley source, the new mask is the union of ellipses (31, 84, 493, 364) and (300, 80, 593, 331). The UNet receives the binary mask. For RGB compositing, multiply the mask by its 9×9 minimum filter blurred with Gaussian radius 3. The run used the dedicated nine-channel model, trailing DDIM, seed 4069, full strength, CFG 7.5 and plain text conditioning.

With the same mask, seed and prompts, warm Diffusers CUDA image times were 5.256 s at 28 steps, 3.113 s at 16, and 2.407 s at 12 on the RTX 4070 (median of three per schedule, one prior warmup). The 16-step candidate preserved the side view and separated wings on inspection. The 12-step candidate turned toward the camera and distorted the wing structure. In the labeled comparison (28, 16, 12 steps from left to right), the reviewer preferred image 2. The 16-step render is the preferred output for this biplane fixture (SHA-256 of RGB bytes `841288d5a46eab1190407a36b2ba905f2933e02719f2100de113b972dfab0000`).

### Twelve-step alternatives on the selected biplane

Both candidates used the replacement fixture above, including its original negative prompt, binary mask and feathered compositing. The 16-step DDIM control reproduced the reviewer’s selected RGB bytes. The second-order DPM-Solver++ run used trailing timestep spacing. The coarse guidance forecast used DDIM and skipped the negative branch on evaluations 7, 9 and 11 of 12.

| Method | Branch evaluations | Median image time | Saving vs. selected DDIM |
| --- | ---: | ---: | ---: |
| 16-step DDIM | 32 | 3.020 s | 0.000 s (0.0%) |
| 12-step DPM-Solver++ | 24 | 2.311 s | 0.709 s (23.5%) |
| 12-step coarse guidance forecast | 21 | 2.108 s | 0.912 s (30.2%) |

Each median covers six warm, synchronized Diffusers CUDA inpaints on the RTX 4070, including RGB compositing. Each timing block contained all three methods, and all six possible orders were measured. Four blocks ran in the first process and the remaining two in a separately warmed process. Repeated outputs matched exactly per method, including across processes, and all protected pixels matched the source. The blind comparison scores whether the upper and lower wings are distinct and whether the whole aircraft is acceptable. [Per-render timings](biplane-12-step-4070.csv)

The reviewer preferred C (16-step DDIM) overall and also found B (12-step DPM-Solver++) acceptable. A was the 12-step coarse guidance forecast. On this biplane fixture, B was the fastest accepted render at 2.311 s, saving 0.709 s per image (23.5% less time) versus C at 3.020 s.

### Native DPM-Solver++ on the selected biplane

Using the same 512×512 nine-channel fixture, sdzig on the RTX 4070 produced the accepted B composition with both stacked wings visible. Its 12-step DPM-Solver++(2M) run took **6.273 s** per warm image, saving **1.471 s (19.0%)** against its own 16-step trailing DDIM run. The earlier Diffusers CUDA B median was 2.311 s on this card.

| Native sampler | Warm median | Warm range | Reference | Masked RGB correlation | Masked RGB8 MAE |
| --- | ---: | ---: | --- | ---: | ---: |
| 12-step DPM-Solver++ | 6.273 s | 6.236–6.309 s | Diffusers B | 0.99999589 | 0.02877 |
| 16-step DDIM | 7.743 s | 7.600–7.758 s | Diffusers C | 0.99998212 | 0.06643 |

One ReleaseFast context used the OpenCL plugin and 12 CPU threads. Each sampler ran one warmup, followed by four measured pairs in CB, BC, CB, BC order. The timer included prompt encoding, VAE encoding, guided denoising, VAE decoding, return of RGB8 and feathered compositing. Model loading and image file output were outside the timer. All five outputs of each method had identical RGB bytes within that method. [Individual timings](native-biplane-4070.csv)

The Diffusers rerun reproduced the saved B bytes exactly. It supplied two standard-normal draws from its seed-4069 CUDA generator to sdzig via `SDZIG_LOAD_INIT_LATENT` and `SDZIG_LOAD_MASKED_NOISE`. Both native timing paths included loading the two buffers and computed all model outputs independently. sdzig’s ordinary seeded generator uses a different random stream. Across the 115,264 editable pixels, the 99th-percentile absolute channel difference was one RGB8 level for both comparisons. Maximum channel differences were eight levels for B and 26 for C. Every protected pixel in both native images matched the source.

### RTX 4070 GEGLU profile on the 12-step biplane

On the exact B fixture above, the largest stage gap was UNet denoising. Within the UNet, the fused feed-forward input projection and GEGLU activation took 654 ms in sdzig and 220 ms in Diffusers. Its 434 ms gap exceeded the 355 ms gap for all 3×3 convolutions (1,140 vs. 785 ms) and the 36 ms attention gap (747 vs. 711 ms). The three largest GEGLU shapes each contributed about 214 ms of native kernel time.

| 512×512, twelve DPM-Solver++ steps | sdzig before | sdzig after | Diffusers FP32 |
| --- | ---: | ---: | ---: |
| UNet GEGLU, device events | 0.654 s | 0.163 s | 0.220 s |
| UNet denoising | 4.609 s | 4.079 s | 2.166 s |
| VAE encode | 0.519 s | 0.508 s | 0.091 s |
| VAE decode | 0.618 s | 0.621 s | 0.156 s |
| **Warm complete image** | **6.271 s** | **5.723 s** | **2.349 s** |

The new FP32 OpenCL kernel computes 64 tokens by 64 gated output channels per workgroup. Each lane computes eight token rows by four output channels and accumulates both projections in their original feature order. The old kernel serves partial tiles or devices that reject the larger launch. On the warm trace the new kernel handled all 384 GEGLU calls. Their combined time fell by 491 ms (75%). The saved source, mask, prompts, feathering and seed-4069 CUDA noise draws were identical across runs.

Whole-image times are profiler-free medians of three warm renders per standalone build and include text conditioning and final RGB compositing. Native UNet time sums the twelve step timers and excludes text encoding. Diffusers stage values come from CUDA event spans in a separate render. The GEGLU row uses another diagnostic render per runtime, comparing OpenCL kernel events with CUDA spans around the entire Diffusers GEGLU module. The current Diffusers rerun reproduced saved B exactly.

The production build saved **548 ms per warm image (8.7%)**. The optimized native output matched the previous native render byte for byte. Against Diffusers B the masked RGB correlation remained **0.99999589**, the RGB8 mean absolute error was **0.02877**, and the 99th percentile and maximum channel errors were one and eight. All 146,880 protected pixels retained their exact source RGB.

A second comparison kept the model loaded and toggled only the GEGLU kernel. After warming both paths, five pairs alternated which kernel ran first. The tiled kernel was faster in every pair. Median paired image savings were **566 ms** (range 533–698 ms). All paired renders matched the standalone output. [Individual timings](native-biplane-geglu-4070.csv)

### RTX 4070 UNet 3×3 convolution shapes on B

We ranked all 21 convolution shapes on the 12-step biplane by the difference in total UNet device time per image. The two largest baseline gaps were within 0.74 ms of each other. Times below are medians over three warm traces per implementation, after discarding a warmup. Native totals include every kernel in each convolution, including the Winograd transforms and split reduction. Diffusers batches the two guidance branches. [Full shape ranking and call counts](biplane-unet-conv3-4070.csv)

| Input shape and channels | sdzig before | Diffusers | sdzig after | Native saving |
| --- | ---: | ---: | ---: | ---: |
| 32×32, 640 → 640 | 118.2 ms | 44.8 ms | 64.8 ms | 53.4 ms |
| 16×16, 2,560 → 1,280 | 144.0 ms | 71.3 ms | 59.0 ms | 85.0 ms |
| All UNet 3×3 convolutions | 1,134.2 ms | 732.7 ms | 994.7 ms | 139.4 ms |

The 32×32 shape now uses FP32 Winograd F(2×2, 3×3). A 4×4 input patch produces four output pixels with 16 channel products per input/output channel pair, down from 36 in direct convolution. All layers share a 45 MiB device workspace. The measured 64.8 ms includes transforming the filters on each call. At 16×16 the runtime also uses its existing eight-way channel split for 2,560-channel input, reusing the existing 10 MiB reduction buffer. Other convolution shapes retain their previous dispatch.

The standalone warm image median fell from 5.686 s to 5.560 s (three baseline images and four optimized images). The previous experiment measured 5.723 s for the baseline. UNet step timers summed to 4.066 s before and 3.896 s after. The fresh Diffusers FP32 CUDA median was 2.280 s. Each implementation used the B prompt, mask, feathering and seed-4069 draws. The CUDA reruns reproduced saved B exactly.

Against the saved Diffusers B, masked RGB8 mean absolute error was 0.02871, correlation was 0.99999591, and the 99th-percentile and maximum channel differences were one and eight. Against the pre-optimization native output, 240 pixels changed, by at most one channel level. All 146,880 protected pixels still matched the source.

To isolate the largest gap, we also timed the baseline, the 32×32 optimization alone, and both changes in one loaded context. We warmed all three variants, then ran six blocks covering every order. The 32×32 change alone saved a median **48 ms per image** within blocks (five wins, one 1 ms loss). With both changes the warm image median fell from **5.678 s to 5.486 s**. The combined path won all six blocks and saved a median **192 ms per image (3.4%)**, ranging from 104 to 239 ms. Median within-block UNet savings were **164 ms**. Each variant produced deterministic output. Both endpoint variants matched their standalone builds byte for byte. [Individual image and UNet timings](biplane-conv3-images-4070.csv)

An injected allocation failure for the 45 MiB Winograd workspace exercised the direct 32×32 convolution fallback. Its render matched the split-16×16-only build byte for byte.

### RTX 4070 Winograd on the 64×64, 320→320 convolution

On the same 12-step B fixture, the direct 3×3 convolution took 107.0 ms across all 144 native calls. We tried 2×2 and 4×4 Winograd output tiles and selected the faster 4×4 variant. It uses a 6×6 patch to compute sixteen output pixels with 36 channel products per input/output channel pair. Its 36.56 MiB of temporary data fits in the existing 45 MiB device workspace. The product kernel is also used by the 32×32 convolution, with the channel count and workspace offsets specialized for each shape.

| FP32 implementation | Device time per image for this shape |
| --- | ---: |
| sdzig direct convolution | 107.0 ms |
| sdzig Winograd F(2×2, 3×3) trial | 58.6 ms |
| sdzig Winograd F(4×4, 3×3), production | **37.8 ms** |
| Diffusers CUDA, both guidance branches batched | 47.6 ms |

Each value is the median of three warm traces with one prior warmup. The Diffusers total covers 84 batched calls. sdzig shares the guidance prefix. The production total includes filter and input transforms, the 36 matrix products and the inverse transform with bias. Their respective median event sums were 4.2, 4.5, 26.9 and 2.2 ms. Winograd saved 69.2 ms of native device time for this shape and finished 9.8 ms ahead of Diffusers on it.

Against saved Diffusers B, the production render had masked RGB correlation **0.99999603** and mean absolute RGB8 error **0.02800** (previously 0.02871). The 99th percentile was one level and the maximum was eight. All 146,880 protected pixels matched the source. Against the previous native render, 341 pixels changed, by at most one channel level. The fresh Diffusers runs reproduced B byte for byte.

For image timing, a diagnostic plugin switched only the 64×64 dispatch in one loaded context. Each process warmed both paths, then reversed the order in successive pairs. Twelve complete pairs across three processes gave median image times of **5.573 s direct** and **5.530 s Winograd**. The median difference within a pair was **27 ms saved (0.5%)**. Winograd won eight pairs, with differences ranging from a 130 ms loss to a 257 ms saving. Median paired UNet savings were 33 ms. The earlier 5.486 s baseline and today's 5.530 s result came from different timing sessions. The shape-level win is more consistent than the full-image timing. [Per-image and UNet timings](biplane-winograd64-4070.csv)

A final standalone check ran four warm renders per plugin with no build or profiling job running. The release path took 5.480 s versus 5.554 s for direct convolution. Earlier separate-process measurements, during the build and test sequence, gave 5.580 s and 5.485 s respectively. The alternating comparison above is the primary estimate. Complete measured pairs from an interrupted first process were retained, then the remaining pairs ran in two freshly warmed processes. All repeated images matched byte for byte within each variant. Injecting a resource error at all 144 inverse-transform launches recovered the direct-convolution output exactly.

### RTX 4070 Winograd on the 64×64, 640→320 convolution

We changed the 3×3 UNet convolution that reduces 640 input channels to 320 at 64×64. The OpenCL path uses 4×4 Winograd output tiles and specializes the input and output strides separately. It shares a grow-on-demand device workspace with the existing Winograd shapes. The largest workspace grew from 45 MiB to 61.875 MiB. Filter transforms are included on every call.

| Implementation | Calls per 12-step B image | Median device time for this shape |
| --- | ---: | ---: |
| sdzig direct | 48 | 70.75 ms |
| sdzig Winograd F(4×4, 3×3) | 48 | **26.73 ms** |
| Diffusers FP32 CUDA | 24, guidance branches batched | 29.40 ms |

Each total covers both guidance branches and is the median of three warm profiles. Winograd saved **44.02 ms (62.2%)** over direct convolution and took 2.67 ms less than Diffusers for this shape. Median stage totals were 3.76 ms for filter transforms, 4.03 ms for input transforms, 17.98 ms for matrix products and 0.92 ms for the inverse transform and bias.

We used the same 512×512 nine-channel inpainting fixture, mask, feathering, prompts and seed-4069 draws as the saved B render, with 12 DPM-Solver++ steps and CFG 7.5. The fresh Diffusers runs reproduced B exactly. Across the 115,264 masked pixels, optimized sdzig had RGB correlation **0.99999602** and mean absolute channel error **0.02798** on the 0–255 scale (direct was 0.02800). The 99th percentile error was one level and the maximum was eight. All 146,880 protected pixels matched the source exactly. Compared with the previous native render, 361 pixels changed by at most one level per channel.

For image time, two processes each warmed both paths, then rendered six pairs in alternating order with profiling disabled. The diagnostic plugin switched only this shape in the same loaded context. Across all 12 pairs, the warm image medians were **5.4335 s direct** and **5.3830 s Winograd**. The median saving measured within each pair was **55 ms (1.0%)**. Winograd won 11 out of 12 pairs, ranging from a 112 ms loss to a 74 ms saving. The UNet was faster in every pair, with a median paired saving of **48 ms** (range 19–88 ms). Its pooled medians were 3.8180 s direct and 3.7665 s Winograd. The separate Diffusers FP32 CUDA image median was 2.368 s across three warm renders. [Per-image timings and RGB hashes](biplane-winograd640-320-4070.csv)

The standalone production and direct plugins reproduced the corresponding paired renders byte for byte. With one warmup and three measured images in each process, the standalone medians were 5.370 s Winograd and 5.398 s direct. Rejecting the larger workspace allocation on all 48 calls also reproduced the direct render exactly.

### RTX 4070 re-profile of B and 64×64 pointwise matrix tiles

We repeated the nine-channel 512×512 inpaint with the B prompts, source, mask, feathering, seed-4069 CUDA draws, CFG 7.5 and 12 DPM-Solver++ steps. The previous warm image medians were 5.383 s for sdzig and 2.368 s for Diffusers. In the fresh standalone profiles, the largest stage gap was the UNet at 3.897 s native versus 2.025 s in Diffusers. Native VAE encode and decode were 524 and 647 ms versus 88 and 145 ms in Diffusers. Native stage times come from the uninstrumented process. The Diffusers stage figures are CUDA event spans from a separate render.

| UNet operation family, time per image | sdzig before | Diffusers | Initial gap | sdzig after |
| --- | ---: | ---: | ---: | ---: |
| Linear projections and 1×1 convolutions | 651.3 ms | 366.2 ms | +285.1 ms | **407.6 ms** |
| Normalization and activation | 319.2 ms | 50.5 ms | +268.7 ms | 318.8 ms |
| 3×3 convolutions | 886.1 ms | 744.9 ms | +141.2 ms | 881.4 ms |
| Attention | 745.1 ms | 657.1 ms | +88.0 ms | 747.0 ms |
| GEGLU including its input projection | 163.0 ms | 209.0 ms | −46.0 ms | 163.1 ms |

Each operation total is the median of three warm profiles, including both guidance branches. sdzig reports OpenCL kernel event durations. Diffusers reports CUDA event spans around the corresponding UNet modules, with scaled dot-product attention timed only inside the UNet. The pointwise row sums the linear and 1×1 convolution times within each render before taking the median. The native normalization kernels also cover some layout changes. These device timings explain part of the stage gap. Host work, transfers and scheduling also contribute to wall time.

The first experiment shared one matrix tile between CHW and token-major inputs. It accelerated residual shortcuts but slowed several large token-major projections. The selected implementation uses separate loads for the two layouts. Both kernels compute 64 positions by 64 output channels per workgroup, accumulate in input-channel order in FP32, and use local memory without allocating a device workspace. The token-major kernel also handles both residual output layouts. Dispatch requires at least 256 positions, a multiple of 64 positions and output channels, and a multiple of 32 input channels.

The two kernels together saved **243.7 ms** of UNet device time in the pointwise family. The 64×64, 640→320 1×1 shortcut fell from 36.2 to 9.1 ms per image, and the 16×16, 2,560→1,280 shortcut fell from 38.1 to 11.7 ms. The 4,096-token, 320→320 projection with token-major residual output fell from 43.2 to 17.7 ms.

For the wall-clock comparison, each of two loaded processes warmed both paths and then alternated which path ran first across six pairs. Profiling was disabled. The new kernels won all 12 pairs. The warm image medians were **5.419 s before and 5.1165 s after**. Taking the difference within each pair gave **306 ms saved per image (5.6%)**, ranging from 199 to 360 ms. The UNet fell from 3.783 s to 3.5315 s, with **253 ms** median paired savings. The fresh Diffusers warm image median was **2.299 s**. [Individual image and stage timings](biplane-pointwise-4070.csv)

Both native paths reproduced the preceding sdzig render byte for byte. Against saved Diffusers B, masked RGB correlation was **0.99999602** and mean absolute RGB8 channel error was **0.02798** across 115,264 editable pixels. The 99th-percentile error was one level and the maximum was eight. All 146,880 protected pixels matched the source exactly. Every CUDA profiling and timing run reproduced saved B byte for byte.

The standalone production plugin took 5.124 s per warm image (median of three). Injecting a launch resource error for all 3,444 wide tiles exercised the previous kernels across all four layouts and reproduced the baseline bytes. The consumer test also compares CHW and token-major outputs, with and without bias, to an ascending-order FP32 reference for wide, small and partial tiles.

### RTX 4070 UNet normalization and activation on B

We reran the 512×512 nine-channel biplane with the saved B prompts, mask, feathering, seed-4069 CUDA draws, CFG 7.5 and 12 DPM-Solver++ steps. UNet normalization and activation took 317.9 ms across three warm OpenCL traces, compared with 49.9 ms across three warm Diffusers CUDA traces (medians of per-image totals). The native kernel names below identify where sdzig spends that time. The CUDA comparison sums event spans around the matching UNet GroupNorm, LayerNorm and SiLU modules. CUDA also ran roughly 0.9 ms of time-embedding activation work. Spatial normalization in sdzig includes the transpose into token rows.

| Operation | Native calls per image | Native baseline | Diffusers |
| --- | ---: | ---: | ---: |
| Residual-block GroupNorm and SiLU | 1,032 | 195.6 ms | 23.3 ms |
| Spatial transformer GroupNorm | 372 | 73.3 ms | 4.6 ms |
| Token LayerNorm | 1,128 | 39.6 ms | 19.8 ms |
| Output GroupNorm and SiLU | 24 | 8.4 ms | 0.7 ms |

The 64×64 residual maps alone cost 108.6 ms. At 320, 640 and 960 channels their costs were 50.5, 33.1 and 25.0 ms respectively. The old kernel assigned one workgroup to each of 32 channel groups. Within each group one lane added every input in sequence for the mean and every squared deviation for the variance. The same 32 workgroups then applied the channel weights, biases and SiLU across the map.

We tested three ways to handle the 696 eligible residual calls. Splitting the activation into a separate launch while preserving the original FP32 addition order reduced total residual time to 118.8 ms and reproduced the previous native render exactly. A parallel reduction with SiLU in the same kernel took 46.7 ms. The fastest trial, at 28.8 ms, used the parallel reduction and a separate activation launch. Each total includes the other 336 residual calls on the original kernel.

The selected path computes the mean and then the variance of centered values, with a fixed FP32 reduction tree. It stores 32 pairs of means and inverse standard deviations in a reusable 256-byte device buffer. A second kernel distributes the affine transform and SiLU across the map. The new path uses the existing epsilon and SiLU arithmetic. It runs for 32 groups with at least 256 spatial positions and a multiple of 256 elements per group. If the optional kernels or buffer are unavailable, or a launch reports a resource failure, the existing ordered kernel handles that call.

With profiling disabled, two processes each warmed both paths and ran six pairs, reversing the order between pairs. Only the residual normalization dispatch changed. Median warm image times were **5.1860 s before** and **5.0485 s after**. The optimization won all 12 pairs, saving a median **138 ms per image (2.7%)**, with a range of 36–228 ms. The UNet medians were 3.5620 s before and 3.4005 s after, with a median **152.5 ms** saving within pairs. The fresh Diffusers warm image median was 2.354 s. [Individual image and stage timings](biplane-resnorm-4070.csv)

Across the 115,264 editable pixels, optimized sdzig had RGB correlation **0.99999612** and mean absolute channel error **0.02759** against saved B (baseline 0.99999602 and 0.02798). The 99th-percentile channel error was one and the maximum was eight. Relative to the previous native render, 600 pixels changed, each by at most one level per channel. All 146,880 protected pixels matched the source. All fresh Diffusers runs reproduced saved B exactly.

A final three-trace profile of the production kernel source measured **29.9 ms** for residual GroupNorm and SiLU versus **195.6 ms** originally and **23.3 ms** in Diffusers. The 320-channel, 64×64 shape fell from 50.5 to 4.8 ms across its 144 calls. Total UNet normalization and activation fell from **317.9 to 152.4 ms**. Spatial transformer normalization and its transpose now have the largest remaining gap in this family at 73.7 ms native versus 4.6 ms for Diffusers GroupNorm. [Full per-shape profile](biplane-norm-shapes-4070.csv)

Separate release processes each discarded one warmup and measured three images, giving medians of 5.159 s before and 5.024 s after. The release render matched the paired optimized render byte for byte. Rejecting all 696 application launches after their statistics kernels had succeeded recovered the original ordered render byte for byte.

The follow-up tested spatial transformer GroupNorm and transpose, then compared the accumulated projection and normalization changes across two image-edit prompts and rectangular text-to-image generation. [Spatial normalization, workload parity and queue profile](spatial-norm-4070.md)
