# sdzig

A native Zig 0.16 library for Stable Diffusion 1.5 text-to-image inference. The CPU path runs on Linux x86_64. The optional OpenCL backend runs convolutions and UNet matrix projections on a GPU. Text encoding, attention score calculation, sampling and other operations run on the CPU.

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

## Verification

```sh
zig build test
zig build integration -- /models/sd15 /models/sd15/tokenizer/vocab.json
zig build integration -- /models/sd15 /models/sd15/tokenizer/vocab.json \
    "$PWD/zig-out/lib/libsdzig-opencl.so"
python tools/compare_diffusers.py /models/sd15 ./zig-out/bin/sdzig /tmp/sdzig-reference
```

The native consumer checks rectangular RGB output, deterministic reuse, negative conditioning, cancellation, stable host allocation counts after warmup and complete teardown. The Python reference check uses PyTorch, Diffusers, Transformers, NumPy and Pillow with local model files. It saves the actual initial noise, verifies the encoder activation, and compares embeddings, final latents and decoded RGB pixels.

[Measured results](FINAL_REPORT.md) · [Architecture](ARCHITECTURE.md) · [Historical development audit](AUDIT.md)

## License

sdzig is available under the [MIT License](LICENSE). The bundled Hugging Face Diffusers reference sources in `.ref/`, including `.ref/ref060/`, retain their upstream notices and [Apache License 2.0](LICENSES/Apache-2.0.txt). Supply model weights separately under the checkpoint provider’s terms.
