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
  64/32/16/8 spatial with channel counts 224/448/896 (base 320 ×2);
  mid block with self-attention at 8×8; cross-attention to text
  embeddings everywhere; residual connections; final conv out to 4ch.
  ~860M params.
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
- Conv2d = im2col into a comptime-sized matrix + Mat mul. GroupNorm =
  comptime-sized mean/var loops. All kernels are `inline` over the
  channel dims when shapes are known.
- Attention: Q·Kᵀ → softmax → ·V over comptime-sized head matrices.
- The 64×64×4 UNet runs as one big flat tensor; "tiling" happens by
  processing the image in 8×8 blocks only where cache pressure demands
  it (v1: measure first, tile later — documented as a follow-up).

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
3. Review pass: this repo's own audit section below gets filled in by the
   reviewer agent before "done".

## Known limitations (tracked, not hidden)

- CPU-only; expect minutes per 512×512 image on a laptop core set.
- No batch>1, no img2img, no inpainting yet.
- safetensors reader covers F32/F16/I64/U8 dtypes; BF16 falls back to
  CPU-side conversion with a warning.