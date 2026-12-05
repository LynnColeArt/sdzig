# sdzig — Pure-Zig Stable Diffusion Runtime

A complete, zero-dependency text-to-image generation library written entirely in Zig. Implements Stable Diffusion 1.5 from scratch with CPU-only inference, achieving numerical accuracy comparable to the official diffusers implementation.

## Features

- **Pure Zig**: No external runtime dependencies (no C, no Python, no GPU libraries)
- **CPU-Only**: Optimized for AMD64 with SIMD acceleration (AVX2)
- **SD 1.5 Compatible**: Loads standard diffusers/HuggingFace checkpoint format
- **Numerically Accurate**: Validated against PyTorch oracle (max diff < 0.1 for identical inputs)
- **Full Pipeline**: Text encoding → UNet denoising → VAE decoding
- **Classifier-Free Guidance**: Support for positive and negative prompts
- **DDIM Sampling**: 25-step DDIM with proper timestep scheduling
- **Memory Efficient**: Arena-based scratch allocation, cached weights

## Quick Start

### Building

```bash
# Set Zig cache directory
export ZIG_GLOBAL_CACHE_DIR=/tmp/zig-cache

# Build library, CLI, and demo
zig build

# Run tests
zig build test
```

### Command-Line Usage

```bash
# Generate an image (512x512, 25 steps, CFG 7.5, seed 42)
./zig-out/bin/sdzig \
  /path/to/weights \
  /path/to/vocab.txt \
  "a photo of an astronaut riding a horse on mars" \
  output.ppm \
  25 512 512 42 7.5

# With negative prompt
./zig-out/bin/sdzig \
  /path/to/weights \
  /path/to/vocab.txt \
  "a portrait of a person" \
  portrait.ppm \
  25 512 512 42 7.5 "blurry, low quality"
```

### Demo Application

```bash
# Interactive demo (generates 512x512 image)
./zig-out/bin/sdzig-demo \
  /path/to/weights \
  /path/to/vocab.txt \
  "a serene mountain landscape at sunset" \
  mountain.ppm
```

## Library Usage

```zig
const sd = @import("sd");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    const allocator = gpa.allocator();
    
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    
    // Load model (weights loaded once, cached for reuse)
    var ctx = try sd.Context.init(
        allocator,
        io,
        "/path/to/weights",
        "/path/to/vocab.txt"
    );
    defer ctx.deinit();
    
    // Generate image
    const opts = sd.Text2ImgOptions{
        .width = 512,
        .height = 512,
        .steps = 25,
        .seed = 42,
        .guidance_scale = 7.5,
        .negative_prompt = "blurry, low quality",
    };
    
    const img = try ctx.text2img("a cat sitting on a mat", opts);
    defer allocator.free(img);
    
    // Save to file
    try sd.pipeline.writePpm(io, allocator, "cat.ppm", img, 512, 512);
}
```

## Architecture

### Pipeline Stages

1. **Tokenization**: CLIP BPE tokenizer (77 token context)
2. **Text Encoding**: 12-layer CLIP transformer (causal attention)
3. **Initial Latent**: Standard normal noise (std ≈ 1.0)
4. **DDIM Loop**: 25-step denoising with UNet
5. **VAE Decoding**: 4-channel latent → 3-channel RGB

### Key Components

- **`src/pipeline.zig`**: Main orchestration (Context, text2img)
- **`src/unet.zig`**: UNet architecture with ResNet blocks and attention
- **`src/vae.zig`**: VAE encoder/decoder with group norm
- **`src/tokenizer.zig`**: CLIP BPE tokenizer
- **`src/sampler.zig`**: DDIM scheduler and RNG
- **`src/conv.zig`**: Optimized convolution kernels (AVX2)
- **`src/attention.zig`**: Multi-head attention with causal masking
- **`src/math.zig`**: SIMD-accelerated math operations

### Weight Format

Weights are loaded from a directory containing:
- `text_encoder/`: CLIP text encoder weights
- `unet/`: UNet denoising model weights  
- `vae/`: VAE encoder/decoder weights

All weights in float32 format (converted from fp16 if needed).

## Validation

The implementation has been validated against the official diffusers/HuggingFace implementation:

- **Text Encoder**: Max diff 0.00004 (causal attention verified)
- **Initial Latent**: Std 0.994 (matches oracle 0.994)
- **DDIM Loop**: Per-step latent diff 0.000018 → 0.0067 (25 steps)
- **VAE Decode**: Stage-by-stage match to 0.0002 max diff
- **End-to-End**: Image correlation 0.948 with identical init latent

See `AUDIT.md` for detailed validation results.

## Performance

On AMD Ryzen 5 5600X (6c/12t):

- **256×256, 25 steps**: ~330 seconds
- **512×512, 25 steps**: ~1200 seconds (~20 minutes)
- **Model loading**: ~500ms
- **Text encoding**: ~5 seconds
- **UNet forward**: ~12 seconds per step (512×512)

## Limitations

- **CPU-only**: No GPU acceleration (by design for v1)
- **SD 1.5 only**: Not compatible with SD 2.x or SDXL
- **Fixed resolution**: Supports multiples of 8, up to 4096×4096
- **No img2img**: Text-to-image only in current version

## Development

### Running Tests

```bash
zig build test
```

### Validation Harness

```bash
# Compare UNet output against PyTorch oracle
./zig-out/bin/sdzig-validate unet /path/to/weights /path/to/oracle_dumps
```

### Debug Environment Variables

- `SDZIG_THREADS`: Number of threads (default: auto-detect)
- `SDZIG_DBG_LATENT`: Dump final latent to file
- `SDZIG_DBG_EMB`: Dump text embedding to file
- `SDZIG_DBG_INIT_LATENT`: Dump initial noise to file
- `SDZIG_LOAD_INIT_LATENT`: Load external init latent
- `SDZIG_DBG_STEPS`: Dump per-step latents

## License

This project is provided as-is for educational and research purposes.

## Acknowledgments

- Based on the Stable Diffusion 1.5 architecture by Stability AI and CompVis
- Validated against HuggingFace diffusers implementation
- CLIP text encoder from OpenAI's CLIP model