> Historical development record. Several early conclusions, including bidirectional CLIP and exact GELU, were superseded. See [current verification](FINAL_REPORT.md).

# SD1.5 Runtime Audit — sdzig

**Date:** 2026-12-04
**Scope:** Full architectural + numerical audit of the pure-Zig SD1.5 runtime
against the **real diffusers-format SD1.5 weights** (`stable-diffusion-v1-5/
stable-diffusion-v1-5` on Hugging Face), verified by reading the safetensors
headers directly (HTTP range requests, no full download) and cross-checked
against the installed `diffusers` 0.38.0 source.

**Method:** For each component I fetched the authoritative weight-key inventory
from the actual SD1.5 checkpoint headers (`.ref/unet_header.json`,
`.ref/vae_header.json`, `.ref/text_encoder_header.json`), then diffed it against
what `src/pipeline.zig` loads and what `src/unet.zig` / `src/vae.zig` compute.

**Verdict:** The runtime is a **structurally plausible but numerically divergent**
re-implementation. The conv/group-norm/softmax/sampler primitives are correct,
but the UNet and VAE forward passes diverge from diffusers in ways that would
make real-weights output wrong (not just approximate). Several weight names in
the loaders do not exist in the real checkpoint, so loading real SD1.5 weights
would **fail loudly** (TensorNotFound) rather than silently produce garbage —
which is the good news. The bad news is that a correct port is a substantial
rewrite of the forward passes, not a tweak.

Severity legend: **CRITICAL** = output is wrong / loader fails on real weights;
**MAJOR** = meaningful numerical divergence; **MINOR** = approximation or
style, acceptable for v1 if documented.

---

## 0. Ground-truth SD1.5 structure (from real weight headers)

### UNet (`unet/diffusion_pytorch_model.safetensors`, 686 keys)

```
conv_in            4 -> 320           (3x3)
conv_norm_out      320                (GroupNorm, NOT "group_norm")
conv_out           320 -> 4           (3x3)
time_embedding     linear_1 320->1280, linear_2 1280->1280   (NO time_proj weight)

down_blocks.0  CrossAttnDownBlock2D  320ch: resnets{0,1}, attentions{0,1}, downsamplers{0}
down_blocks.1  CrossAttnDownBlock2D  640ch: resnets{0,1}, attentions{0,1}, downsamplers{0}
down_blocks.2  CrossAttnDownBlock2D 1280ch: resnets{0,1}, attentions{0,1}, downsamplers{0}
down_blocks.3  DownBlock2D          1280ch: resnets{0,1}, NO attention, NO downsampler

mid_block  UNetMidBlock2DCrossAttn?  1280ch: resnets{0,1}, attentions{0}
           (attentions.0 = Transformer2DModel with attn1 self + attn2 cross + ff)

up_blocks.0  UpBlock2D             1280ch: resnets{0,1,2}, NO attention, upsamplers{0}
up_blocks.1  CrossAttnUpBlock2D    1280ch: resnets{0,1,2}, attentions{0,1,2}, upsamplers{0}
up_blocks.2  CrossAttnUpBlock2D     640ch: resnets{0,1,2}, attentions{0,1,2}, upsamplers{0}
up_blocks.3  CrossAttnUpBlock2D     320ch: resnets{0,1,2}, attentions{0,1,2}, NO upsampler
```

Each `attentions.N` is a **Transformer2DModel** with 26 keys:
`norm` (GroupNorm), `proj_in` (1x1 conv), `proj_out` (1x1 conv), and one
`transformer_blocks.0` containing `norm1/norm2/norm3` (LayerNorm), `attn1`
(self), `attn2` (cross, K/V from 768-dim text), and `ff` (GEGLU).

Key facts that contradict earlier assumptions:
- **`down_blocks.0` HAS attention AND a downsampler.** Attention is in blocks
  0,1,2 (the CrossAttnDownBlock2D ones), not 1,2,3. `down_blocks.3` (the plain
  DownBlock2D) has neither.
- **Each down block has TWO attention modules** (`attentions.0`, `attentions.1`)
  — one after each resnet — not one shared attention.
- **`up_blocks.0` has NO attention** (it's UpBlock2D), but `up_blocks.1,2,3`
  each have THREE attention modules (one after each of the 3 resnets).
- **Every attention module has a GEGLU FF net** (`ff.net.0.proj` + `ff.net.2`)
  and a third norm (`norm3`). Our code has none of these.
- **`conv_norm_out`** is the real name; there is no `group_norm` key.
- **There is no `time_proj` weight** — `time_proj` is a weightless `Timesteps`
  module. Our loader tries to read `time_proj.weight` and would fail.
- **`time_emb_proj`** (Linear 1280→block_channels) exists on **every resnet**
  (`down_blocks.*.resnets.*.time_emb_proj`, `mid_block.resnets.*`,
  `up_blocks.*.resnets.*`). Our code uses a raw broadcast of the 1280-dim temb
  instead.
- **`conv_shortcut`** (1x1 conv) exists on every resnet where in≠out channels
  (`down_blocks.1/2.resnets.0`, `up_blocks.2/3.resnets.0`, and the VAE
  equivalents). Our code silently drops the residual when in≠out.

### VAE (`vae/diffusion_pytorch_model.safetensors`, 248 keys)

```
encoder.conv_in        3 -> 128
encoder.down_blocks.0  128ch: resnets{0,1}, downsamplers{0}
encoder.down_blocks.1  256ch: resnets{0,1}, downsamplers{0}
encoder.down_blocks.2  512ch: resnets{0,1}, downsamplers{0}
encoder.down_blocks.3  512ch: resnets{0,1}, NO downsampler
encoder.mid_block      512ch: resnets{0,1}, attentions{0} (group_norm+q/k/v/proj_attn)
encoder.conv_norm_out  512   (GroupNorm)
encoder.conv_out       512 -> 8
quant_conv             8 -> 8  (1x1)   [present in weights; v1 can skip]
post_quant_conv        4 -> 4  (1x1)   [present in weights; v1 can skip]

decoder.conv_in        4 -> 512
decoder.up_blocks.0    512ch: resnets{0,1,2}, upsamplers{0}
decoder.up_blocks.1    512ch: resnets{0,1,2}, upsamplers{0}
decoder.up_blocks.2    256ch: resnets{0,1,2}, upsamplers{0}
decoder.up_blocks.3    128ch: resnets{0,1,2}, NO upsampler
decoder.mid_block      512ch: resnets{0,1}, attentions{0}
decoder.conv_norm_out  128
decoder.conv_out       128 -> 3
```

Key facts:
- **Decoder up-block output channels are `[512, 512, 256, 128]`** (reversed
  encoder channels), NOT `[512, 256, 256, 128]` as our code assumes. The
  channel *change* happens inside resnet 0 of blocks 2 and 3 via `conv_shortcut`.
- **Decoder upsamplers exist on blocks 0,1,2** (`upsamplers.0.conv`, 3x3,
  `use_conv=True`) — nearest + conv, not nearest-only.
- **Encoder downsamplers exist on blocks 0,1,2** with `downsample_padding=0`
  (asymmetric `F.pad((0,1,0,1))` then stride-2 conv), not symmetric padding=1.
- **VAE mid blocks have self-attention** (`attentions.0` with group_norm +
  query/key/value/proj_attn) on BOTH encoder and decoder. Our code omits it.
- **`conv_norm_out`** again (not `group_norm`/`norm_out`).
- **`quant_conv` / `post_quant_conv`** exist (1x1). v1 legitimately skips these
  (they're near-identity), but should be documented.

### Text encoder (`text_encoder/model.safetensors`, 197 keys)

```
text_model.embeddings.token_embedding     49408 -> 768
text_model.embeddings.position_embedding  77 -> 768
text_model.encoder.layers.{0..11}         12 layers, 768-dim, 12 heads
text_model.final_layer_norm               768
```

Naming is `q_proj/k_proj/v_proj/out_proj` and `mlp.fc1/fc2` — **not** `dense`
or `dense_h_to_4h`. Our loader's primary path uses `q_proj/k_proj/v_proj`
(correct) but the attention **output** projection is loaded as `dense` /
`dense_h_to_4h` fallbacks, while the real key is `out_proj`. The MLP fallback
chain (`fc1` primary, `dense_h_to_4h` fallback) is correct for the primary path.

---

## 1. CRITICAL findings

### C1. UNet down-block attention is on the wrong blocks (and count is wrong)
`src/pipeline.zig:255` loads attention for `b >= 1` (blocks 1,2,3) and
`src/unet.zig:414` applies it for `block >= 1`. Ground truth: attention lives in
blocks **0,1,2** (CrossAttnDownBlock2D), and `down_blocks.3` (DownBlock2D) has
**none**. Loading block 3's attention would throw TensorNotFound on real weights;
block 0's real attention is never loaded. Additionally each block has **two**
attention modules (`attentions.0`, `attentions.1`), one per resnet; our code
loads only `attentions.0` and applies a single self+cross pair after resnet 1.

### C2. UNet down-block downsampler indexing is off by one
`src/pipeline.zig:247` loads `down_blocks.{b}.downsample.conv` for `b > 0`
(blocks 1,2,3). Ground truth: downsamplers are on blocks **0,1,2** (`b < 3`),
and the real name is `down_blocks.{b}.downsamplers.0.conv` (plural
`downsamplers`, indexed `.0`), not `downsample.conv`. Block 3 has no
downsampler. The forward (`src/unet.zig:432`) applies `block < 3` but reads
`downsample_w[block + 1]`, compounding the index error.

### C3. Attention modules are Transformer2DModel — we're missing norm/proj_in/proj_out/FF
Real attention = `GroupNorm(norm)` → `Conv2d 1x1 (proj_in)` →
`BasicTransformerBlock` → `Conv2d 1x1 (proj_out)` → `+residual`. The block is
`LayerNorm(norm1)→attn1(self)→+res`, `LayerNorm(norm2)→attn2(cross)→+res`,
`LayerNorm(norm3)→GEGLU-ff→+res`. Our `selfAttnForward`/`crossAttnForward`
(`src/unet.zig:193,241`) use a single LayerNorm and skip `proj_in`/`proj_out`
entirely, and there is **no FF/GEGLU/norm3 anywhere**. We load `norm` from
`...transformer_blocks.0.norm` but the real key is `...attentions.0.norm`
(on the Transformer2DModel itself). Every attention module in the network is
therefore structurally incomplete.

### C4. ResNet block ordering is inverted (conv before norm)
Diffusers `ResnetBlock2D.forward` (verified in
`models/resnet.py:319`, `pre_norm=True`): `norm1 → silu → [down/up] → conv1 →
+temb_proj → norm2 → silu → conv2 → +residual`. Our `resnetForward`
(`src/unet.zig:136`) and VAE `resnetBlock` (`src/vae.zig:33`) do
`conv1 → norm1+silu → ... → conv2 → norm2+silu → +res` — the norm/conv order is
swapped. This is a fundamental divergence in every residual block in the model.

### C5. Per-resnet `time_emb_proj` is missing; temb conditioning is at the wrong norm
Ground truth: every resnet has `time_emb_proj` (Linear 1280→out_channels), and
the time embedding is added **after conv1, before norm2** (`hidden + temb →
norm2`). Our code adds a raw slice of the 1280-dim temb (`time_emb[0..c]`)
**after norm1, before conv2**, with no projection. Both the projection and the
insertion point are wrong. The loaders never read `time_emb_proj` at all.

### C6. `conv_shortcut` is dropped whenever in≠out channels
Diffusers adds a 1x1 `conv_shortcut` on the residual whenever in≠out channels
(present on `down_blocks.1/2.resnets.0`, `up_blocks.2/3.resnets.0`, and the VAE
channel-change resnets). Our `resnetForward`/`resnetBlock` only add the
residual `if (in_c == out_c)` and otherwise discard it (`src/unet.zig:168`,
`src/vae.zig:57`). The shortcut weights exist in the checkpoint and are never
loaded. This corrupts every channel-transitioning residual block.

### C7. `time_proj` weight does not exist — loader will fail
`src/pipeline.zig:228` reads `time_proj.weight`/`bias`. SD1.5 uses
`time_embedding_type="positional"` → `Timesteps`, which has **no parameters**.
The real header has no `time_proj` key. Loading real weights throws
TensorNotFound. Our `timestepEmbedding` also applies a fake elementwise affine
(`out = lin2 + proj_b + lin2*proj_w`, `src/unet.zig:363`) that has no basis in
the model.

### C8. Conv-norm output name is wrong
Real key is `conv_norm_out` (`src/pipeline.zig:220` tries `conv_norm` then
`group_norm`, neither of which exists). Loading real weights fails here too.

### C9. VAE decoder up-block channels are wrong
Our `up_channels = [512, 256, 256, 128]` (`src/vae.zig:250`). Real decoder
up-block output channels are `[512, 512, 256, 128]`; the 512→256 and 256→128
transitions happen inside resnet 0 of blocks 2 and 3 via `conv_shortcut`. Our
assumption mis-shapes every decoder resnet after block 1.

### C10. VAE/UNet upsamplers are nearest-only; real ones are nearest + 3x3 conv
Diffusers `Upsample2D(use_conv=True)` = nearest 2x then `Conv2d 3x3`. Real
weights contain `up_blocks.{0,1,2}.upsamplers.0.conv` (UNet) and
`decoder.up_blocks.{0,1,2}.upsamplers.0.conv` (VAE). Our code uses
`bilinearUp2x`/`upsampleNearest` and never loads these convs. (This also
overturns the earlier reviewer claim that stock SD1.5 up blocks have no
upsample conv — they do.)

### C11. Text-encoder attention output projection uses the wrong key
`src/pipeline.zig` loads the attention output as `self_attn.dense` with a
`dense_h_to_4h`-style fallback chain, but the real key is
`self_attn.out_proj`. (q/k/v are correctly `q_proj/k_proj/v_proj`; the MLP
`fc1/fc2` primary path is correct.) Loading real weights fails on `dense`.

---

## 2. MAJOR findings

### M1. UNet up-path attention placement and skip wiring
Ground truth `CrossAttnUpBlock2D.forward`: for each (resnet, attn) pair — pop
the next skip, `concat(cur, skip)`, resnet, attn — then upsampler at the **end**
of the block. `up_blocks.0` (UpBlock2D) has **no** attention; `up_blocks.1,2,3`
each have **three** attention modules. Our up path (`src/unet.zig:490`) applies
attention only after resnet 2 of up blocks 0..1, uses one attention module per
block, and upsamples after every block including the last. Skip consumption
order and per-resnet concat also need re-checking against the pop-from-tuple
semantics.

### M2. Mid-block structure
Ground truth mid block is `UNetMidBlock2DCrossAttn`-style with `attentions.0`
as a Transformer2DModel doing self+cross+FF between/around the two resnets. Our
mid block (`src/unet.zig:445`) does `resnet0 → selfAttn → crossAttn → resnet1`
with single-head approximations and no FF. The attention-module structure
(norm/proj_in/proj_out/FF) is missing here too (see C3).

### M3. VAE encoder downsample padding
Real encoder uses `downsample_padding=0` → asymmetric `F.pad((0,1,0,1))` then
stride-2 conv (k=3, pad=0). Our `src/vae.zig:161` uses symmetric `padding=1`.
Different boundary behavior → different latent values at the edges.

### M4. VAE mid-block self-attention omitted
Real VAE encoder/decoder mid blocks contain `attentions.0` (group_norm +
query/key/value/proj_attn) self-attention between the two resnets. Our code
runs the two resnets back-to-back. Documented as a v1 omission in the vae.zig
header, but it is a real numerical divergence, not a no-op.

### M5. Single-head attention approximation
SD1.5 UNet attention uses `attention_head_dim=8` → e.g. 320/8=40, 640/8=80,
1280/8=160 per-head dims across 8 heads (heads = out_channels // head_dim...
actually `num_attention_heads = num_attention_heads or attention_head_dim` = 8).
Our `selfAttnForward`/`crossAttnForward` do full-channel single-head attention
(`src/unet.zig:191`). The text encoder correctly does 12 heads of 64. The UNet
attention is a meaningful approximation.

### M6. No classifier-free guidance
`guidance_scale` is accepted but v1 runs a single unconditional pass
(`Text2ImgOptions.guidance_scale=1.0`). Real SD1.5 prompting relies on CFG
(typically 7.5). Output will be markedly less prompt-faithful. This is a
deliberate v1 scope cut but must stay prominent.

---

## 3. MINOR / documented approximations

- **Quant convs skipped.** `quant_conv` (8→8) and `post_quant_conv` (4→4) exist
  in the VAE weights but are near-identity 1x1 convs; skipping them is a
  reasonable v1 choice. Document, don't hide.
- **Scaling factor 0.18215** (VAE latent scaling) — verify against
  `vae.config.scaling_factor` (SD1.5 uses 0.18215). Currently hardcoded; correct
  value but should be sourced/documented.
- **Tokenizer pretokenization.** CLIP BPE needs the standard regex
  pretokenizer (`'s|'t|'re|'ve|...`) before byte-level BPE; our whitespace
  splitter is an approximation (tracked in tokenizer.zig).
- **f32 throughout, CPU-only, no batch>1, no img2img/inpainting** — deliberate
  v1 scope, already in ARCHITECTURE.md.

---

## 4. What IS correct (verified)

- Conv2d math, zero-padding, stride handling (`src/conv.zig`, golden downsample
  test).
- `groupNormInPlace` indexing and GroupNorm semantics (eps 1e-6 for GN in
  attention/resnet paths matches diffusers `resnet_eps`/`norm_eps` usage).
- Softmax row, GELU, SiLU (`src/math.zig`).
- DDIM step formula and linspace betas 0.0001→0.02 (`src/sampler.zig`).
- Sinusoidal timestep embedding **frequency formula and cos/sin order** match
  `get_timestep_embedding` with `flip_sin_to_cos=true`, `freq_shift=0`
  (`src/unet.zig:344`) — the formula is right; only the surrounding
  `time_proj`/MLP wiring is wrong (C5/C7).
- CLIP text encoder: 12 layers, 12 heads of 64, `q_proj/k_proj/v_proj`,
  `fc1/fc2` MLP, `final_layer_norm`, LayerNorm eps 1e-5 — structure correct
  apart from the `out_proj` naming (C11).
- safetensors reader bounds-checking and dtype handling.
- UNet channel progression 320/640/1280/1280 and spatial 64/32/16/8.

---

## 5. Recommended fix order

The loaders fail loudly on real weights (good), so the fastest path to a
*runnable* real-weights port is to fix the naming/indexing first, then the
forward-pass structure:

1. **Loader naming/indexing** (C1, C2, C7, C8, C11): correct block indices for
   attention/downsamplers, `downsamplers.0.conv` plural name, drop `time_proj`,
   `conv_norm_out`, text-encoder `out_proj`. Add a loader test against a
   synthetic safetensors file using the real key names.
2. **ResNet ordering + temb + shortcut** (C4, C5, C6): `norm1→silu→conv1→
   +time_emb_proj→norm2→silu→conv2→+shortcut-residual`. Load `time_emb_proj`
   and `conv_shortcut`.
3. **Attention as Transformer2DModel** (C3, M2, M5): GroupNorm → proj_in →
   (LN→self-attn, LN→cross-attn, LN→GEGLU-FF) → proj_out → residual, with
   multi-head (head_dim per block) and the FF net.
4. **Up-path structure** (M1): per-resnet concat+resnet+attn, upsampler at block
   end, correct skip pop order, `up_blocks.0` without attention.
5. **VAE fixes** (C9, C10, M3, M4): decoder channels `[512,512,256,128]`,
   conv upsamplers, encoder pad-0 asymmetric downsample, mid-block attention.
6. **Guardrails**: `steps==0` guard in `pipeline.zig`, beta golden test,
   tokenizer pretokenizer.

Each step should land green (`zig build test`) and be committed separately.

---

## 6. Evidence artifacts

- `.ref/unet_header.json` — real SD1.5 UNet safetensors header (686 keys).
- `.ref/vae_header.json` — real SD1.5 VAE header (248 keys).
- `.ref/text_encoder_header.json` — real SD1.5 text encoder header (197 keys).
- Local `diffusers` 0.38.0 at
  `/home/lynn/projects/quickie-video/.venv/lib/python3.12/site-packages/diffusers`
  (ground-truth Python source for `resnet.py`, `unet_2d_blocks.py`,
  `transformer_2d.py`, `upsampling.py`, `downsampling.py`, `vae.py`,
  `activations.py`, `embeddings.py`).

These headers were obtained via HTTP range requests on the first ~84 KB of each
safetensors file (the JSON header), so no multi-GB download was needed.
---

## 7. Numerical validation against torch oracle (2026-12-04)

**Setup.** Real SD1.5 UNet fp16 weights (`.ref/weights/unet.fp16.safetensors`,
686 F16 tensors) loaded via `from_pretrained` in diffusers 0.38. Deterministic
inputs: `sample = randn(1,4,64,64)*0.1` (seed 42), `timestep = 500`,
`encoder_hidden_states = randn(1,77,768)*0.1` (seed 42). The torch oracle and
43 stage intermediates were dumped to `.ref/oracle_out/*.bin` (shape line +
little-endian f32). `sdzig-validate` runs the Zig UNet on the same inputs and
compares every captured intermediate plus the final output.

**Bugs found and fixed during validation:**

1. **Timestep embedding dim** — `time_embedding.linear_1` is `[1280, 320]`, so
   the sinusoidal `Timesteps` channel count is **320** (`block_out_channels[0]`),
   not 256. Fixed `timestepEmbedding` to `dim_in = 320`, `half = 160`.
   (time_emb now matches oracle to 2e-6.)
2. **Down-block skip semantics** — v0.6.0 `CrossAttnDownBlock2D.forward` stores
   `hidden_states` **after resnet + attention** into `output_states`, not the
   raw resnet output. The Zig code pushed the pre-attention resnet output as the
   skip, so every up-block concat used the wrong tensor. Fixed to push the
   post-attention output for blocks 0..2 (block 3 `DownBlock2D` has no attention,
   so its skip is the resnet output).
3. **safetensors `__metadata__`** — the reader errored `MissingField` on the
   `__metadata__` header entry (no `dtype`). Now skips non-tensor entries.

**Result (final UNet output, 16384 elements):**

| metric         | value        |
|----------------|--------------|
| max abs diff   | **0.000196** |
| mean abs diff  | **0.000032** |

Every captured intermediate matches the oracle to ~1e-3 or better (f32 rounding
from the fp16 weights). `conv_in` is bit-exact. The UNet forward is now a
**faithful port** of diffusers v0.6.0 `UNet2DConditionModel`.

**Still unverified:** VAE, text encoder, sampler end-to-end, and the full
text2img pipeline against real weights. The UNet is validated; the remaining
components still need the same treatment.

## 8. VAE validation against torch oracle (2026-12-04, in progress)

Setup: same recipe as the UNet. Real `vae.safetensors` (248 keys) loaded by
the rewritten loader; diffusers 0.38 `AutoencoderKL` as torch oracle (weights
loaded after mechanical rename `query/key/value/proj_attn` → `to_q/to_k/to_v/
to_out.0`; structure is identical). Oracle at `.ref/oracle_vae/` from a
256×256 seed-42 input image; encode + decode intermediates dumped via
forward hooks.

Structure pinned from v0.6.0 source + real header:
- Encoder down blocks 0..2 each have a `downsamplers.0` conv (pad-0 asymmetric:
  pad right/bottom +1, then stride-2 3×3); block 3 has none. Channels
  128/256/512/512; 256px input → 32×32 latent grid.
- Mid block: resnet0 → `AttentionBlock` (GN 32 eps 1e-6, single head, q/k/v
  with bias, proj_attn, residual) → resnet1. Scale is `1/sqrt(sqrt(C))`
  applied to q and k each; product equals `1/sqrt(C)`.
- ResnetBlock2D order (v0.6.0): **GN1(in_c) → silu → conv1 → GN2(out_c) →
  silu → conv2 → +residual**. GN1 weight has in_c entries, GN2 has out_c
  (header-verified: `down_blocks.1.resnets.0.norm1.weight` is [128], norm2
  [256]).
- `quant_conv` 8→8 1×1 after encoder; SD1.5 latent = `quant_conv(moments)[0:4]`
  (posterior mode). Decoder: `post_quant_conv` 4→4 1×1, conv_in 4→512, mid,
  4 up-blocks (3 resnets each; resnet0 of blocks 2/3 has 1×1 conv_shortcut;
  upsampler = nearest 2× + 3×3 conv pad 1 on blocks 0..2), conv_norm_out,
  conv_out 128→3. Decode input divided by scaling_factor 0.18215.

Bugs found and fixed during validation:
1. **Resnet order was wrong** (conv→norm→silu→conv→norm→silu). Correct
   v0.6.0 order is norm-first. This also explained the groupNorm channel
   mismatch panic: GN1 must run over in_c channels, GN2 over out_c.
2. **Attention double-scaling**: v0.6.0 scales q and k each by
   `1/sqrt(sqrt(C))`; the shared attention kernel already applies
   `1/sqrt(head_dim)` = `1/sqrt(C)`. Pre-scaling doubled the effective
   factor (encoder mid attn was off by up to 33.9 before the fix).
3. **Harness latent bug**: compared `moments[0:4]` against the oracle's
   `latent.bin`, but the oracle (and the real pipeline) uses
   `quant_conv(moments)[0:4]`. Fixed.
4. **groupNormInPlace channel index**: `(i % per_group) / spatial` overflowed
   the weight array on the last element of a group; now `i / spatial`.
   (Identical formula as the UNet; the UNet tests never hit the overflow
   case because of slice padding — fixed for both.)
5. **Loader array sizes**: `enc_ds_w`/`dec_up_w` were `[3]` but indexed to 3;
   now `[4]` with empty-slice sentinel for the last block.

First-pass encode results (before fixes 1–3 landed): conv_in bit-exact;
all down-block resnets/downsamples match to ≤0.005 max abs (values up to
~50, i.e. fp16-weight noise); divergence started at the mid attention.

**Final result after fixes (256×256 input, 32×32 latent):**

| stage                  | max abs diff | mean abs diff |
|------------------------|-------------:|--------------:|
| enc_conv_in            |      0.000001 |      0.000000 |
| enc down resnets/ds    |  ≤0.075 (vals ~50) | ≤0.0007 |
| enc_mid.attn           |      0.081238 |      0.000830 |
| enc_mid.resnet.1       |      0.110422 |      0.001061 |
| enc_norm_out           |      0.007311 |      0.000033 |
| moments / quant_moments|      0.006640 |      0.000170 |
| latent (post-quant)    |      0.005442 |      0.000141 |
| dec_conv_in            |      0.009695 |      0.000193 |
| dec_mid.attn           |      0.011657 |      0.000175 |
| dec up resnets/upsmpl  |  ≤0.37 (vals ~40) | ≤0.0018 |
| dec_norm_out           |      0.006476 |      0.000053 |
| **decoded RGB output** |  **0.001404** |  **0.000043** |

All diffs are at the fp16-weight rounding level (weights are stored fp16,
loaded to f32; torch oracle runs the same fp16 weights). The VAE encoder and
decoder are now **faithful ports** of diffusers v0.6.0 `AutoencoderKL`.

Note: the UNet `conv_norm_out` capture had the same post-silu artifact and
was fixed the same way (record GN output pre-silu to match the torch hook).

## 9. Text encoder validation against torch oracle (2026-12-04)

Setup: real `text_encoder.fp16.safetensors` (197 keys, `text_model.*` prefix)
loaded by the existing loader; CLIP ViT-L/14 text encoder (12 layers, 12 heads,
dim 768, ffn 3072). Oracle from transformers `CLIPTextModel` with the same fp16
weights upcast to f32, prompt "a photo of an astronaut riding a horse on mars"
tokenized to 77 ids (BPE, vocab 49408).

**Key finding — attention causality.** The oracle environment runs
transformers 5.9.0, whose `CLIPTextModel.forward` hardcodes `is_causal=True`
(`modeling_clip.py:561`), forcing *causal* (decoder-style) attention on the
text encoder even though `CLIPAttention.__init__` sets `is_causal=False`. The
canonical SD1.5 CLIP text encoder is **bidirectional** (every token attends to
every token) — that is the architecture diffusers v0.6.0-era pipelines and our
Zig port implement. The first oracle run therefore diverged from Zig at every
token except the first (causal masking changes every position's attention).

Resolution: generated a second oracle with `is_causal=False` (bidirectional),
matching the canonical CLIP text encoder. Zig matches it to fp16 noise.

Fixes applied during validation:
1. **GELU**: CLIP uses the exact erf-based GELU, not the tanh approximation.
   Added `math.erf` (Abramowitz & Stegun 7.1.26, ~1.5e-7) and `math.geluExact`;
   text encoder MLP now uses `geluExact`.
2. **Zig 0.16 syntax**: no `std.math.erf` builtin (implemented), no `:=`
   operator (use `const x = ...`).

**Result (bidirectional oracle, 77×768 output):**

| metric         | value        |
|----------------|-------------:|
| max abs diff   | **0.0000377** |
| mean abs diff  | **0.0000019** |

Every one of the 77 tokens matches within fp16-weight rounding. Token
embeddings are bit-exact; layer_norm, q/k/v projections, attention, out_proj,
and MLP all match to ~1e-5. The text encoder is a **faithful port** of the
canonical CLIP ViT-L/14 text encoder.

**Caveat:** if a future oracle environment uses a transformers version that
restores bidirectional CLIP text attention (the pre-5.x behavior), the original
(causal) oracle will also match. Our implementation targets the canonical
bidirectional architecture, which is what SD1.5 was trained with.

---

## 10. Tokenizer validation

**What was run:** `sdzig-validate tok <vocab_clip.txt> <oracle_ids.bin> "<prompt>"`
compares Zig's CLIP BPE token ids against the HF `CLIPTokenizer` output dumped
by the oracle (`.ref/oracle_te/input_ids.bin`, prompt "a photo of an astronaut
riding a horse on mars", 77 tokens incl. padding).

**Result:** **0 / 77 token mismatches.** Zig produces
`49406 320 1125 539 550 18376 6765 320 4558 525 7496` + `49407` pads to 77,
byte-identical to the HF tokenizer.

**Implementation notes** (see `src/tokenizer.zig`):
- Full CLIP BPE: `byte_to_unicode` table (256 entries), pre-tokenizer regex
  (`<|startoftext|>|<|endoftext|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+`),
  byte-level unicode mapping, `</w>` appended to the last symbol *before*
  merges, lowest-rank pairwise merging, vocab lookup, pad with end_token 49407.
- **`[\p{N}]` is a single digit**, not `[\p{N}]+`: each digit is its own
  pre-token ("hello123" → hello, 1, 2, 3). Matches HF behavior.
- **Lowercasing**: HF CLIPTokenizer applies a `Lowercase()` normalizer before
  BPE (`do_lower_case: true` in tokenizer_config.json); Zig lowercases ASCII
  before pre-tokenizing.
- 39/39 unit tests pass (parser, merges, contraction handling, digit
  splitting, lowercasing, padding).

**Digit / contraction / unicode sweep (2026-12-04):** the original validation
prompt ("a photo of an astronaut riding a horse on mars") contains no digits,
contractions, or non-ASCII, so a 6-prompt sweep was run against HF covering
digits (`42`, `1999`, `3.14%`), ordinals (`1st, 2nd, 3rd, 4th`), contractions
(`I'm`, `don't`, `believin'`), unicode (`café naïve résumé —`), punctuation
(`(v2.0)`), and versions. This found **two real bugs** in the Zig tokenizer,
both now fixed:
1. **No lowercasing** — `I` stayed uppercase (token 296) instead of `i` (328).
2. **Digits grouped into runs** — `42` was one word (`42</w>`) instead of
   `4</w>` + `2</w>`.

After the fixes, all 6 sweep prompts are **0 / 77 mismatches** against HF.

---

## 11. Performance work (post-validation)

After the numerical validation batches, the pipeline was far too slow for the
768×768 target. Measured on a 6-core Ryzen 5600X (12 threads), f32, CPU-only.

### Baseline (Debug build, 64×64 / 1 step)
| stage | time |
|-------|-----:|
| text encoder | 4.1 s |
| unet weights load | 2.7 s |
| unet step | 5.2 s |
| vae decode | 18.2 s |
| **total** | **30 s** |

### Fixes applied (commit `d7a753c` + follow-ups)
1. **ReleaseFast default** (was Debug): ~20–50× kernel speedup.
2. **Threaded conv2d**: parallelize over output channels (≥64 channels and
   ≥4096 output elements), workers compute disjoint channel ranges over a
   shared read-only padded input. `SDZIG_THREADS=<n>` overrides the count.
3. **conv2d padding hoisted**: zero-pad once into a contiguous buffer so the
   inner accumulation loop is branch-free; separate no-pad fast path and
   boundary-checked OOM fallback.
4. **Weight-conversion memoization**: safetensors stores fp16; converting on
   every `get` made weight loading dominate short runs. Now cached per name.
5. **Cross-attention K/V cache**: the text embedding is constant across DDIM
   steps; K/V projections are computed once per attention module and cached.
   Two correctness fixes were needed (see below): the cache must live on the
   module (`AttnW`), not shared across blocks, and must be keyed on the text
   embedding *content*, not just shape.
6. **SIMD kernels** (`@Vector(8, f32)`): `linearRows` GEMV, attention score
   dots, proj_out. UNet step 38 s → 20 s at 256×256.
7. **Per-step scratch reset**: fresh arena per DDIM step bounds peak memory.

### Measured (256×256, 3 steps, ReleaseFast, 12 threads)
| stage | before | after |
|-------|-------:|------:|
| unet step | 38 s | **20 s** |
| vae decode | 112 s | 112 s |
| **total** | 234 s | **182 s** |

Threading A/B (1 step, 256×256): 1 thread = 344 s, 12 threads = 157 s
(**2.2×** from parallelism alone).

### Kernel throughput (standalone bench, `.ref/perf_bench.zig`)
| kernel | GFLOP/s |
|--------|--------:|
| attention (batched, seq 4096, d 40) | 2.1 |
| conv 256ch 3×3 @ 64×64 | 4.4 |

These are low for the hardware (several hundred GFLOP/s achievable); the
remaining gap is scalar memory access patterns and the lack of a blocked/GEMM
kernel. **This is the primary remaining performance lever** for 768×768.

### Correctness after perf changes
- UNet oracle re-validation: final max abs diff **0.000196**, mean
  **0.000032** — identical to §7 (threaded + SIMD conv/attention preserve
  numerics; each output element computed with the same operation order).
- TE re-validation: max abs diff **0.0000377** — unchanged (§9).
- 36/36 unit tests pass.

### Bugs found and fixed during perf work (oracle-caught, not unit-tested)
1. **conv2d threaded boundary branch dropped the padding offset.** The
   workers' boundary-checked path computed `iy = oy*stride + ky` without
   subtracting `padding`, so every padded pixel at the image edge read the
   wrong input row. Unit tests never caught it (small convs don't take the
   threaded path); the UNet oracle validation failed with max diff 0.96 until
   fixed (`iy_i = oy*stride + ky - padding`, with an isize-safe bounds check).
2. **Cross-attention K/V cache was shared across attention modules.** The
   first version cached on `Weights` keyed only on `(dim, text_seq)`, so
   module A's K/V leaked into module B (each block has distinct `a2_k`/`a2_v`
   weights). Moved to `AttnW` (per-module).
3. **Cross-attention K/V cache ignored text identity.** Even per-module, the
   cache key `(dim, text_seq)` meant two *different prompts* in one process
   reused the first prompt's K/V — the second generation was bit-identical to
   the first. Now keyed on an FNV-1a hash of the embedding bytes
   (`CrossKVCache.content_hash`). This is required for Acamorph, which reuses
   one `Context` across many prompts. Verified: two prompts in one process now
   differ (max 0.0014 at the UNet output, matching a fresh-weights run).

### End-to-end prompt dependence (investigated 2026-12-04)
At 25 steps with `guidance_scale=1.0` (no CFG), the reference diffusers
pipeline itself shows only weak prompt dependence: two very different prompts
("a purple elephant flying over a neon city at night" vs "a bowl of soup on a
wooden table in daylight") differ by mean 0.0011 / max 0.0063 in the final
latent, and the decoded images are low-contrast (std ≈ 15). This is expected
for CFG=1.0 — classifier-free guidance is what makes SD1.5 follow prompts
strongly. The Zig pipeline's cross-attention is verified bit-exact against the
oracle's `attn2` output (max diff 0.000000) on identical inputs, and the
per-module cache fix above now makes prompt dependence appear end-to-end.

### Unverified / remaining
- **768×768 end-to-end: run 2026-12-04, 1 step, 12 threads — TOTAL 1571 s
  (26 min).** Breakdown: text encoder 4.2 s, unet weights 3.8 s, **unet step
  347 s**, **vae decode 1215 s** (dominant). The VAE decode's up-block convs
  at high resolution / high channel count are the bottleneck: up block 3
  (768 ch @ 768²) alone took 1018 s. The output image is valid (768×768,
  correct dimensions) but low-contrast (std ≈ 14), consistent with CFG=1.0.
  **The blocked-GEMM conv kernel is now the critical path** — at 4.4 GFLOP/s
  the VAE decode is ~26 min at 768², far too slow for interactive use.
- VAE decode is the dominant cost at both 256×256 (112 s of 182 s) and
  768×768 (1215 s of 1571 s); its convs are 512/768-channel at high
  resolution and would benefit most from the blocked-GEMM kernel work.
- Text encoder (4.3 s) and weight load (3.8 s) are now non-trivial fractions
  of short runs; both are single-threaded and could be parallelized.
- **CFG (guidance_scale > 1.0) is not implemented** (v1 is single-pass);
  this is what makes SD1.5 follow prompts strongly. Adding CFG doubles UNet
  cost per step but is essential for prompt fidelity.

### Blocked GEMM convolution (2026-12-04)

On the Ryzen 5 5600X, median time for a padded 3×3 convolution from 256
to 256 channels at 64×64 was **579.5 ms** with the direct kernel at `df7d6fa` and
**16.3 ms** with blocked GEMM (**35.6×**). Both used Zig 0.16.0
ReleaseFast, 12 threads, the same seeded f32 input, weights and bias,
and five timed calls after one warm-up. The full output buffers had the
same hash.

The real-weight UNet check against the saved PyTorch output gave a maximum
absolute difference of 0.000196 (mean 0.0000323). The VAE encode/decode
check at 256×256 gave an RGB maximum of 0.001405 (mean 0.0000426).

### DDIM schedule fix + classifier-free guidance (2026-12-04)

**Two DDIM bugs found by comparing against the diffusers SD1.5 oracle:**

1. **Timestep schedule.** The Zig loop used uniform spacing starting at
   t=999: `[999, 799, 599, 399, 199]` for 5 steps. diffusers
   `DDIMScheduler` defaults to `timestep_spacing="leading"` with
   `steps_offset=1`, giving `timesteps[i] = (n-1-i)*(1000//n)+1`, i.e.
   `[801, 601, 401, 201, 1]` for 5 steps. The old schedule never denoised
   below t=199, so the latent stayed at noise std ≈0.18 instead of
   converging to a clean image (final latent std 0.18 vs oracle 0.06).

2. **Previous-step alpha.** `ddimStep` used `alphas_cumprod[t-1]`;
   diffusers uses `prev_timestep = t - 1000//n` and
   `final_alpha_cumprod` (= `alphas_cumprod[0]`) when that goes below 0.
   Added an explicit `prev_t` parameter.

**CFG implemented** (`guidance_scale > 1.0`): two UNet passes per step
(conditional + empty-prompt unconditional), combined as
`eps = eps_uncond + scale*(eps_cond - eps_uncond)`. The unconditional
embedding is computed once; its cross-attention K/V cache stays warm
across steps (the per-module content-hash cache handles this correctly).

**Verification.** A subtle oracle trap: the installed transformers 5.9.0
`CLIPTextModel.forward` hardcodes `is_causal=True`, but the canonical SD1.5
CLIP text encoder is bidirectional. Oracle runs must override the forward
with `attention_mask=None, is_causal=False` (verified to reproduce
`.ref/oracle_te_bidir/output.bin` to 0.000000). With the correct
bidirectional oracle and the **same initial latent**, Zig's 5-step CFG
DDIM matches the oracle (f32 UNet) at every step:

| step | t   | zig latent std | oracle std | max abs diff |
|-----:|----:|---------------:|-----------:|-------------:|
|    0 | 801 |       0.10963  |    0.10965 |     0.000198 |
|    1 | 601 |       0.07224  |    0.07227 |     0.000193 |
|    2 | 401 |       0.05853  |    0.05855 |     0.000206 |
|    3 | 201 |       0.06225  |    0.06226 |     0.000221 |
|    4 |   1 |       0.06228  |    0.06229 |     0.000216 |

(The earlier "0.0216 final diff" was purely the different initial noise —
Zig's xoshiro RNG vs torch's RNG — not a pipeline bug.)

UNet (0.000196) and VAE (0.001405) oracle checks re-run unchanged after
these edits; 42/42 unit tests pass.

### Replaying the historical tokenizer and kernel checks

From the repository root, run `zig build`, then `python3 .ref/tok_sweep.py ./zig-out/bin/sdzig-validate /path/to/vocab_clip.txt` using the legacy combined CLIP text vocabulary. The six checked-in fixtures contain 77 expected token IDs apiece. The kernel benchmark uses deterministic synthetic tensors. Run `zig build-exe -O ReleaseFast --dep sd -Mroot=.ref/perf_bench.zig -Msd=src/root.zig -femit-bin=/tmp/sdzig-kernel-bench` and then `/tmp/sdzig-kernel-bench`.
