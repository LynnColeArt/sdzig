# Nine-channel SD 1.5 inpainting at 512×512

sdzig and Diffusers rendered the same source and elliptical mask with the dedicated SD 1.5 inpainting checkpoint. The mask selects 78,857 pixels (30.1% of the image). The table scores only those pixels against the raw Diffusers output on the corresponding device. sdzig returned all 183,287 protected pixels byte-for-byte on both backends.

| Device | sdzig warm | Diffusers warm | sdzig / Diffusers | Masked RGB correlation | Masked RGB8 MAE | 99th percentile / maximum error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ryzen 5 5600X | 302.612 s | 115.292 s | 2.62× | 0.99999277 | 0.0299 | 1 / 4 |
| RTX 4070 | 15.613 s | 1.792 s | 8.71× | 0.99999040 | 0.0409 | 1 / 4 |

RGB8 errors are absolute differences in channel values on a 0–255 scale. The comparison image composites the same protected source pixels into the Diffusers preview. The error map uses the largest of the three channel differences at each selected pixel.

![Inpainting outputs and masked error maps](inpaint-512-comparison.png)

## Timing protocol

Each runtime reused one model instance per backend. Times are wall-clock medians of three consecutive images after one warm-up. They include prompt encoding, the masked-image VAE encode, eight DDIM steps, VAE decode, RGB8 conversion and compositing. Model loading, file I/O and the parity calculations were outside the timed region. CUDA was synchronized for timing. The CPU timings used 12 configured threads. The 4070 used OpenCL in sdzig and CUDA in Diffusers. Each runtime timed its own normal seeded RNG.

- Ryzen 5 5600X — sdzig 302.612, 308.750, 299.741 s. Diffusers 115.292, 115.411, 110.335 s.

- RTX 4070 — sdzig 15.916, 15.563, 15.613 s. Diffusers 1.842, 1.792, 1.784 s.

## Reproduction

- Use `stable-diffusion-v1-5/stable-diffusion-inpainting` at revision `8a4288a76071f7280aedbdb3253bdb9e9d5d84bb`. The harness loads the published FP16 safetensors for CLIP, UNet and VAE and executes both runtimes in FP32. Download the component configs, tokenizer, scheduler and weights under their Diffusers directory names. [Checkpoint files](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting/tree/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb)
- The source is the tracked eagle fixture. The mask is an ellipse with bounding box (95, 69) through (413, 383). The prompt is “a bronze eagle statue” with negative prompt “blurry”, strength 1.0, CFG 7.5 and seed 73. For numerical comparisons the driver replays the same scheduler and posterior Gaussian draws in Diffusers. It runs each implementation’s own encoders, denoiser, scheduler and decoder. [Source image](../.ref/hd_eagle_512.png)
- Measured with Zig 0.16.0, Diffusers 0.38.0, PyTorch 2.12.0+cu130, Transformers 4.57.0 and NVIDIA driver 580.196.11. TF32 was disabled. The default command below tests both backends. A second RTX 4070 check using `--size 128 --strength 0.5 --steps 4 --backend 4070` exercised the partial-strength path and gave masked correlation 0.99999912.

```sh
zig build -Dopencl=true
python tests/inpaint_parity.py /models/sd15-inpainting \
    "$PWD/zig-out/lib/libsdzig-opencl.so" /tmp/sdzig-inpaint-results
```
