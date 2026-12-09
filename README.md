# sdzig

A native Zig 0.16 library for Stable Diffusion 1.5 inference. The CPU path runs on Linux x86_64. The optional OpenCL backend runs convolutions, UNet matrix projections, and UNet and VAE attention on a GPU. Attention with more than 4096 keys uses the CPU path. Text encoding and sampling run on the CPU.

## Image workflows

The Zig API and CLI expose the following workflows on CPU and OpenCL.

| Workflow | Support | What the runtime provides |
| --- | --- | --- |
| Text-to-image | Supported | `Context.text2img` generates RGB8 pixels from a prompt and initial noise. |
| Image-to-image | Supported | `Context.img2img` encodes RGB8 input, samples its VAE posterior and runs the strength-selected suffix of the selected schedule. |
| Image upscaling | Supported | `Context.upscale` enlarges RGB8 input with pixel-centered bilinear interpolation, then refines it at the output resolution with SD 1.5 img2img. |
| Inpainting | Supported | `Context.inpaint` accepts the base four-channel or dedicated nine-channel SD 1.5 checkpoint, a source image and a binary edit mask. Protected output pixels retain their exact source RGB values. |
| SD 1.5 ControlNet | Supported | `Context.control2img` conditions generation with a prepared RGB hint and a single RGB SD 1.5 ControlNet. The Canny v1.1 checkpoint is covered by the oracle test. |

## Build and generate

```sh
zig build test
zig build -Dopencl=true
./zig-out/bin/sdzig /models/sd15 /models/sd15/tokenizer/vocab.json \
    "a mountain lake" lake.ppm 25 512 512 42 7.5 "blurry"
```

The default sampler is leading-grid DDIM. To use deterministic DPM-Solver++(2M) with midpoint updates, trailing timestep spacing and a final sigma of zero, set `.sampler = .dpmpp, .steps = 12` in the Zig generation options. The CLI accepts `--sampler` before the command. Use `ddim_trailing` for DDIM on the same spacing convention.

```sh
sdzig --sampler dpmpp inpaint /models/inpaint /models/inpaint/tokenizer/vocab.json \
    "a red biplane" source.ppm mask.pgm result.ppm 1.0 12 4069 7.5
```

A CPU build uses plain `zig build`. Building the GPU plugin requires the OpenCL development headers and loader. Running it requires a GPU with an OpenCL driver. Select the built plugin for the CLI with the following environment variable.

```sh
export SDZIG_GPU_PLUGIN="$PWD/zig-out/lib/libsdzig-opencl.so"
```

Use a trusted plugin from the same build as the application. An explicit request for a GPU reports an error if the loader, GPU or kernel is unavailable. The CLI reports an approximate count of logical GPU operations. One operation can launch several OpenCL kernels.

Supply an SD 1.5 Diffusers directory containing `text_encoder/model.safetensors`, `unet/diffusion_pytorch_model.safetensors` and `vae/diffusion_pytorch_model.safetensors`. Each component also accepts its `.fp16.safetensors` filename. The original flat directory of component weights works too. Tokenizer inputs can be a combined `tokenizer.json`, `vocab.json` with its sibling `merges.txt`, or the legacy combined text file. This implementation uses SD 1.5's causal CLIP, QuickGELU and scaled-linear beta schedule. A checkpoint with different architecture or scheduler settings needs separate validation.

## Use sdzig in a Zig application

Add sdzig as a Zig package dependency (for sibling checkouts, `.sdzig = .{ .path = "../sdzig" }` in the host's `build.zig.zon` dependencies). Import its public module in the host build.

```zig
const diffusion = b.dependency("sdzig", .{ .target = target, .optimize = optimize });
host_module.addImport("sd", diffusion.module("sd"));
```

The host can keep one context on a generation worker and pass its result to the texture or image importer. Build and ship the optional plugin separately with the application.

```zig
const sd = @import("sd");

// allocator and io are supplied by the host.
var ctx = try sd.Context.init(allocator, io, model_dir, tokenizer_path);
defer ctx.deinit();
if (gpu_plugin_path) |path| try ctx.enableGpu(path);
const image = try ctx.text2img(prompt, .{
    .width = 512, .height = 512, .steps = 25, .seed = 42,
    .guidance_scale = 7.5, .negative_prompt = "blurry",
});
defer allocator.free(image);
// image contains tightly packed RGB8. Row stride is width * 3 bytes.
```

- Serialize calls on a context, including switching backends and teardown. Use an independent context per concurrent worker and budget host and device memory for each. Weights are converted lazily. GPU buffers for immutable weights live until GPU shutdown. Call `ctx.disableGpu()` between jobs to release them and continue on CPU.
- Width and height are positive multiples of eight, up to 4096. Available RAM and VRAM constrain practical sizes. Steps range from 1 to 999. Guidance above 1 enables the second UNet pass and negative conditioning.
- `progress_callback(step, total, user_data)` runs synchronously on the worker after each step. Return false to receive `error.Cancelled`. Dispatch UI updates onto the host UI thread. Cancellation takes effect at a step boundary. The context remains reusable.
- Set the process-wide debugging hooks or CPU thread override before starting workers. These settings are shared. The CLI exposes `SDZIG_THREADS`, `SDZIG_DBG_LATENT`, `SDZIG_DBG_EMB`, `SDZIG_DBG_INIT_LATENT`, `SDZIG_LOAD_INIT_LATENT`, `SDZIG_LOAD_MASKED_NOISE` and `SDZIG_DBG_STEPS`.

## Image-to-image

```sh
sdzig img2img /models/sd15 /models/sd15/tokenizer/tokenizer.json \
    "a stained glass sunset" source.ppm edited.ppm 0.5 20 42 7.5 "blurry"
```

```zig
const edited = try ctx.img2img(prompt, source_rgb8, .{
    .generation = .{ .width = width, .height = height, .steps = 20, .seed = 42 },
    .strength = 0.5,
});
defer allocator.free(edited);
```

The CLI reads binary P6 PPM with 8-bit channels and takes the dimensions from the file. The API borrows tightly packed RGB8 input and returns an owned RGB8 buffer. Strength is in [0, 1]. Generation runs `floor(steps * strength)` steps on the selected sampler’s original timestep grid. When that count is zero, sdzig returns an exact copy of the input and skips inference. At strength one, denoising starts from the source latent with noise added at the highest selected timestep. Progress reports the number of active steps.

## Upscaling and inpainting

```sh
sdzig upscale /models/sd15 tokenizer.json "more detail" source.ppm large.ppm 768 512 0.35 20
sdzig inpaint /models/sd15-inpainting /models/sd15-inpainting/tokenizer/vocab.json "red roses" source.ppm mask.pgm edit.ppm 0.75 20
```

Both methods accept the same options as img2img. For `ctx.upscale(prompt, source, opts)`, pass an `sd.RgbImage` with the original dimensions and set the target dimensions in `opts.generation`. Strength zero returns the bilinear enlargement. Positive strength allows the model to add or change detail. This workflow uses the base SD 1.5 weights.

For `ctx.inpaint(prompt, source_rgb8, mask, opts)`, supply one mask byte per source pixel (binary P5 PGM in the CLI). Values 128–255 select the edit region. Protected RGB pixels are copied from the source after decoding. An empty mask or zero active steps returns an owned copy of the source.

The UNet input weight shape selects the inpainting path automatically. With base four-channel SD 1.5, each selected pixel activates its 8×8 latent cell, and the sampler restores protected cells after each step. An all-white mask gives the same result as img2img.

With the dedicated nine-channel SD 1.5 checkpoint, the UNet receives four noisy latent planes, the nearest-neighbor latent mask and four VAE planes from the masked source. Masked RGB values are zeroed after normalization. Strength one starts with pure noise. Lower strengths start from a noised encoding of the source. The same `ctx.inpaint` call and CLI command work on CPU and OpenCL. [512×512 masked parity and image times](benchmarks/inpaint-512.md)

## ControlNet

```sh
sdzig controlnet /models/sd15 tokenizer.json "a stained glass sunset" edges.ppm /models/sd15-canny out.ppm 1.0 20 42 7.5
```

```zig
try ctx.loadControlNet(control_model_dir);
const controlled = try ctx.control2img(prompt, hint_rgb8, 1.0, .{
    .width = width, .height = height, .steps = 20, .guidance_scale = 7.5,
});
defer allocator.free(controlled);
```

Load one ControlNet per context from a separate Diffusers directory containing `config.json` and `diffusion_pytorch_model[.fp16].safetensors`. Pass a prepared RGB8 hint at the output dimensions. For Canny, supply a previously computed edge map with white edges on black. The runtime encodes the hint once per image and applies the model’s 12 down-block residuals and its mid-block residual at each step, including both guidance branches. Scale zero reproduces the ordinary text-to-image path. The supported architecture is the four-channel SD 1.5 UNet with an RGB ControlNet.

## Verification

```sh
zig build test
zig build integration -- /models/sd15 /models/sd15/tokenizer/vocab.json
zig build integration -- /models/sd15 /models/sd15/tokenizer/vocab.json \
    "$PWD/zig-out/lib/libsdzig-opencl.so"
```

The native consumer checks rectangular RGB output, deterministic reuse, negative conditioning, cancellation, stable host allocation counts after warmup and complete teardown. The verification report includes the fixed input and command for replaying the 256×256 comparison.

The following checks run the native CLI on CPU and OpenCL and compare the RGB8 outputs against FP32 CUDA Diffusers. They require PyTorch, Diffusers, Transformers, NumPy, Pillow and local model directories. Supply the combined `tokenizer/tokenizer.json` for these checks.

```sh
python tests/img2img_parity.py /models/sd15 "$PWD/zig-out/lib/libsdzig-opencl.so" /tmp/sdzig-img2img-check
python tests/controlnet_parity.py /models/sd15 /models/sd15-canny "$PWD/zig-out/lib/libsdzig-opencl.so" /tmp/sdzig-control-check
```

The tested weights were the FP16 safetensors at revision `115a470d547982438f70198e353a921996e2e819`. [SD 1.5 Canny v1.1 checkpoint](https://huggingface.co/lllyasviel/control_v11p_sd15_canny/tree/115a470d547982438f70198e353a921996e2e819)

To exercise ControlNet reuse and teardown in the native consumer, append the ControlNet directory after the plugin path in the integration command. Use `-` in the plugin position to exercise CPU inference.

The img2img fixture uses a 128×96 source, four scheduled DDIM steps, guidance 7.5, and the same posterior and scheduler noise in both implementations. Strengths 0.25, 0.5, and 1.0 gave RGB correlations of at least 0.999996 on CPU and RTX 4070. Strength zero returned an exact copy. On the same geometry, Canny v1.1 at scale one gave correlations of 0.99999838 on CPU and 0.99999835 on the 4070. At scale zero, each backend reproduced its own text-to-image output byte-for-byte. A separate 512×512 img2img check on the RTX 4070 (seed 73, 12 scheduled steps, strength 0.5) gave RGB correlation 0.99999539 and mean absolute RGB8 error 0.0376.

[Measured results](FINAL_REPORT.md) · [Architecture](ARCHITECTURE.md) · [Historical development audit](AUDIT.md)

## License

sdzig is available under the [MIT License](LICENSE). Supply model weights separately under the checkpoint provider’s terms.
