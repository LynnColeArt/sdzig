# Zig Diffusion Runtime — Architecture

A from-scratch Stable Diffusion (SD1.5-class) inference runtime in pure Zig.
Zero external runtime dependencies: no Python, no ONNX, no C libraries.
CPU only for v1. The numeric core is comptime-sized matrices so the hot
loops have zero function-call overhead and no dynamic allocation in the
inference path.

## Goals (v1)

1. Load an SD1.5 UNet + VAE from a directory of `.safetensors` files.
2. Tokenize a prompt with the real CLIP BPE vocabulary (vocab.txt).
3. Run the full text→image pipeline: text encoder embeddings → DDIM
   denoising loop over the UNet (with cross-attention to the prompt
   embeddings) → VAE decode → PPM (P6) image.
4. Prove correctness with unit tests on synthetic weights + a self-check
   that a randomly-initialized network produces finite, sane output.

## Non-goals (explicit, honest)

- **GPU compute.** The runtime is CPU-only in v1. Acamorph may later bind
  the same tensor kernels to a GPU backend; the kernel interface is
  backend-agnostic by design.
- **Training.** Inference only.
- **FP16/BF16 quantization.** v1 uses f32. Weight *storage* formats
  (F16/F32) are converted at load time.
- **Textual inversion / LoRA / controlnet.** Later.

## Model facts this runtime targets (SD1.5 / "v1.5" latent diffusion)

- **VAE:** encoder downsamples 512×512×3 RGB → 64×64×4 latents (÷8),
  decoder upsamples back. ~34M params (frozen during diffusion).
- **UNet:** input 64×64×4 + timestep embedding; down blocks at
  64/32/16/8 spatial with channel counts **320/640/1280/1280**
  (`block_out_channels`, verified against the real SD1.5 UNet config);
  `down_blocks.0..2` are `CrossAttnDownBlock2D` (2 resnets + 2 attention
  modules + 1 downsampler each), `down_blocks.3` is `DownBlock2D` (2 resnets,
  no attention/downsampler); mid block at 8×8 with self+cross attention;
  up path `up_blocks.0` (UpBlock2D, no attention) then
  `up_blocks.1..3` (CrossAttnUpBlock2D, 3 resnets + 3 attention modules);
  cross-attention to text embeddings (768-dim) in every attention module;
  final `conv_norm_out` (GroupNorm) + conv out to 4ch. ~860M params.
  Each attention module is a `Transformer2DModel`: GroupNorm → 1×1 `proj_in` →
  BasicTransformerBlock (LN→self-attn, LN→cross-attn, LN→GEGLU FF) → 1×1
  `proj_out` → residual. See AUDIT.md for the verified key inventory.
- **Text encoder:** CLIP ViT-L/14 text tower, 77 tokens × 768 dims.
  ~125M params. We ship it as an optional second checkpoint loader;
  the v1 end-to-end demo can run with cached/preset embeddings for
  offline testing, but the loader + tokenizer are real.
- **Sampler:** DDIM (deterministic, 20–50 steps typical). CFG
  (classifier-free guidance) optional in v1; single unconditional pass
  is enough to prove the pipeline.

## Module layout

```
src/
  root.zig        — public module surface, re-exports
  math.zig        — comptime Mat(N,M,f32): matmul, add, scale, softmax, layernorm, rmsnorm
  tensor.zig      — Tensor(N,M) = packed [N*M]f32; helpers: reshape, slice, transpose, fromRows
  weights.zig     — WeightSet struct: loads .safetensors, maps f32 tensors by name
  safetensors.zig — minimal safetensors reader (JSON header + raw data)
  tokenizer.zig   — CLIP BPE tokenizer (vocab.txt load, byte-level BPE encode)
  conv.zig        — tiled GEMM convolution for batch-one NCHW tensors
  unet.zig        — UNet forward: conv2d, groupnorm, resblock, attention blocks
  vae.zig         — VAE encoder/decoder forward
  sampler.zig     — DDIM loop + noise schedule (beta schedule from paper)
  pipeline.zig    — text2img: token embeds → sampler → vae decode → ppm
  main.zig        — CLI: `zig build run -- <weights-dir> "prompt"` → out.ppm
tests/
  math_test.zig   — golden matmul/softmax tests (hand-computed 2x2/3x3)
  unet_test.zig   — synthetic-weight shape/finite tests
  vae_test.zig    — round-trip-ish finite output test on random noise
```

## Kernel design (the "how it's fast" part)

- `Mat(N, M, f32)` is a comptime-sized row-major struct. `mul(a, b)` is
  a comptime-generic triple loop the Zig optimizer can vectorize; no
  heap, no dispatch. This is the same trick small inference engines use
  when they don't want BLAS.
- `conv2d` views OIHW weights as a matrix with one row per output channel.
  Each worker packs up to 64 kernel taps × 64 output pixels into a 16 KiB
  stack buffer. A SIMD microkernel accumulates four output channels × 16
  pixels at a time. Dense 1×1 convolutions can read the input planes directly.
- GroupNorm computes the mean and variance over each channel group.
- Attention: Q·Kᵀ → softmax → ·V over comptime-sized head matrices.

## Weight loading

- `weights.zig` scans a directory for `*.safetensors`, parses the
  header (JSON with tensor name → {dtype, shape, data_offsets}), and
  memory-maps the raw file. `WeightSet.get("unet.down_blocks.0.resnets.0.conv1.weight")`
  returns a typed `Mat` view. No copying: views into the mmap.
- This replaces the ONNX/graph machinery entirely — the *shape* of the
  network is fixed in Zig source; weights are the only thing loaded.

## Public API (what Acamorph will call)

```zig
const sd = @import("sd");

var ctx = try sd.Context.init(allocator, weights_dir, vocab_txt);
var img = try ctx.text2img(prompt, .{
    .width = 512, .height = 512,
    .steps = 25, .seed = 42,
});
// img: []u8 RGB8, row-major
```

## Testing & acceptance

1. `zig build test` — all unit tests green (golden math, shapes, finiteness).
2. End-to-end smoke: with any valid SD1.5 safetensors set, the binary
   produces a 512×512 PPM without NaNs in reasonable time on this machine.
3. Review pass: **done** — see AUDIT.md (verified against the real SD1.5
   diffusers-format safetensors headers, not just the diffusers Python source).

## Known limitations (tracked, not hidden)

**Read AUDIT.md first.** It is the authoritative record of every divergence
between this runtime and the real diffusers-format SD1.5 weights, verified by
reading the actual checkpoint safetensors headers. Summary of the current state:

- **The forward passes are not yet faithful to diffusers.** The loaders and
  forward code diverge from the real SD1.5 architecture in ways that would make
  real-weights output wrong. The loaders fail loudly (TensorNotFound) on real
  weights rather than silently producing garbage, but a correct port is a
  substantial rewrite of `unet.zig`/`vae.zig`/`pipeline.zig`, not a tweak. The
  full list (C1–C11 critical, M1–M6 major) and a recommended fix order are in
  AUDIT.md.
- **No classifier-free guidance.** `guidance_scale` is accepted but v1 runs a
  single unconditional pass (`guidance_scale=1.0`). Real SD1.5 prompting relies
  on CFG (~7.5); output will be far less prompt-faithful until CFG lands.
- **Single-head UNet attention.** The UNet uses full-channel single-head
  attention as an approximation; real SD1.5 uses 8 heads (head_dim 40/80/160
  per block). The text encoder correctly uses 12 heads of 64.
- **VAE mid-block self-attention omitted** (documented in `vae.zig`); real VAE
  encoder/decoder mid blocks contain it.
- **VAE quant convs skipped** (`quant_conv`/`post_quant_conv`, near-identity
  1×1 convs) — deliberate v1 choice.
- CPU-only; expect minutes per 512×512 image on a laptop core set.
- No batch>1, no img2img, no inpainting yet.
- safetensors reader covers F32/F16/I64/U8 dtypes; BF16 falls back to
  CPU-side conversion with a warning.