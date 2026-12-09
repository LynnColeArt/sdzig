# sdzig

A native Zig 0.16 library for Stable Diffusion 1.5 inference. The CPU path runs on Linux x86_64. The optional OpenCL backend runs convolutions, UNet matrix projections, and UNet and VAE attention on a GPU. Attention with more than 4096 keys uses the CPU path. Text encoding and sampling run on the CPU.

## Image workflows

The Zig API and CLI expose the following workflows on CPU and OpenCL.

| Workflow | Support | What the runtime provides |
| --- | --- | --- |
| Text-to-image | Supported | `Context.text2img` generates RGB8 pixels from a prompt and initial noise. |
| Image-to-image | Supported | `Context.img2img` encodes RGB8 input, samples its VAE posterior and runs the strength-selected suffix of the DDIM schedule. |
| Image upscaling | Supported | `Context.upscale` enlarges RGB8 input with pixel-centered bilinear interpolation, then refines it at the output resolution with SD 1.5 img2img. |
| Inpainting | Supported | `Context.inpaint` uses the base four-channel SD 1.5 model, a source image and a binary edit mask. Protected output pixels retain their exact source RGB values. |
| SD 1.5 ControlNet | Unsupported | The UNet accepts a latent, timestep and text embeddings. ControlNet requires a conditioning image, ControlNet weights and a way to inject down-block and mid-block residuals. |

## Build and generate

```sh
zig build test
zig build -Dopencl=true
./zig-out/bin/sdzig /models/sd15 /models/sd15/tokenizer/vocab.json \
    "a mountain lake" lake.ppm 25 512 512 42 7.5 "blurry"
```

A CPU build uses plain `zig build`. Building the GPU plugin requires the OpenCL development headers and loader. Running it requires a GPU with an OpenCL driver. Select the built plugin for the CLI with the following environment variable.

```sh
export SDZIG_GPU_PLUGIN="$PWD/zig-out/lib/libsdzig-opencl.so"
```

Use a trusted plugin from the same build as the application. An explicit request for a GPU reports an error if the loader, GPU or kernel is unavailable. The CLI reports completed GPU dispatches when generation succeeds.

Supply an SD 1.5 Diffusers directory containing `text_encoder/model.safetensors`, `unet/diffusion_pytorch_model.safetensors` and `vae/diffusion_pytorch_model.safetensors`. Each component also accepts its `.fp16.safetensors` filename. The original flat directory of component weights works too. Tokenizer inputs can be a combined `tokenizer.json`, `vocab.json` with its sibling `merges.txt`, or the legacy combined text file. This implementation uses SD 1.5's causal CLIP, QuickGELU and scaled-linear DDIM scheduler. A checkpoint with different architecture or scheduler settings needs separate validation.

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
- Set the process-wide debugging hooks or CPU thread override before starting workers. These settings are shared. The CLI exposes `SDZIG_THREADS`, `SDZIG_DBG_LATENT`, `SDZIG_DBG_EMB`, `SDZIG_DBG_INIT_LATENT`, `SDZIG_LOAD_INIT_LATENT` and `SDZIG_DBG_STEPS`.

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

The CLI reads binary P6 PPM with 8-bit channels and takes the dimensions from the file. The API borrows tightly packed RGB8 input and returns an owned RGB8 buffer. Strength is in [0, 1]. Generation runs `floor(steps * strength)` steps at the original DDIM spacing. When that count is zero, sdzig returns an exact copy of the input and skips inference. At strength one, denoising starts from the source latent with noise added at the highest selected timestep. Progress reports the number of active steps.

## Upscaling and inpainting

```sh
sdzig upscale /models/sd15 tokenizer.json "more detail" source.ppm large.ppm 768 512 0.35 20
sdzig inpaint /models/sd15 tokenizer.json "red roses" source.ppm mask.pgm edit.ppm 0.75 20
```

Both methods accept the same options as img2img. For `ctx.upscale(prompt, source, opts)`, pass an `sd.RgbImage` with the original dimensions and set the target dimensions in `opts.generation`. Strength zero returns the bilinear enlargement. Positive strength allows the model to add or change detail. This workflow uses the base SD 1.5 weights.

For `ctx.inpaint(prompt, source_rgb8, mask, opts)`, supply one mask byte per source pixel (binary P5 PGM in the CLI). Values 128–255 select the edit region. Each selected pixel activates its 8×8 latent cell. After each denoising step, protected cells are restored to the source latent at the corresponding noise level. After decoding, protected RGB pixels are copied from the source. An all-white mask gives the same result as img2img.

## Verification

```sh
zig build test
zig build integration -- /models/sd15 /models/sd15/tokenizer/vocab.json
zig build integration -- /models/sd15 /models/sd15/tokenizer/vocab.json \
    "$PWD/zig-out/lib/libsdzig-opencl.so"
```

The native consumer checks rectangular RGB output, deterministic reuse, negative conditioning, cancellation, stable host allocation counts after warmup and complete teardown. The verification report includes the fixed input and command for replaying the 256×256 comparison.

[Measured results](FINAL_REPORT.md) · [Architecture](ARCHITECTURE.md) · [Historical development audit](AUDIT.md)

## License

sdzig is available under the [MIT License](LICENSE). Supply model weights separately under the checkpoint provider’s terms.
