# Runtime architecture

`Context` owns the tokenizer, memory-mapped safetensors readers, converted f32 tensors, lazily loaded UNet and VAE structures, and optional GPU backend. Tensor names and converted slices remain valid for the reader lifetime. The context arena owns the weight structures and attention cache buffers. Each attention module keeps two projected text embeddings so classifier-free guidance can alternate positive and negative conditioning.

1. CLIP BPE tokenization produces 77 token IDs with start and end tokens. Twelve causal transformer layers use QuickGELU and produce 768-dimensional embeddings. CPU projections pack up to eight tokens into SIMD lanes so the tokens share a weight load and each preserves bias-first accumulation order.
2. The sampler creates standard-normal noise or reads a raw f32 fixture for reference comparison. The UNet carries the latent height and width explicitly. Downsampling rounds up and upsampling uses the saved skip dimensions.
3. Guided predictions on the same latent share the input convolution, first residual block, first spatial self-attention and all timestep projections. Each text branch has independent scratch after the shared prefix. Each DDIM step predicts noise, combines positive and negative predictions when guidance is enabled, updates the latent and invokes the progress callback. Each branch retains its skip connections and block outputs while recycling temporary host storage between UNet blocks.
4. VAE decode divides by 0.18215 and produces planar RGB. The public output conversion clamps, rounds and interleaves RGB8 into caller-owned storage.

The optional OpenCL plugin caches immutable weight buffers per context. A UNet residual block uploads its input and timestep projection. Its normalizations, SiLU, convolutions and shortcut addition run on the in-order device queue.

For a residual block followed by spatial attention with up to 4,096 tokens, the transformer inherits the channel-major result buffer directly. Group normalization writes token rows for the input projection. Self-attention, its residual addition, and the cross-attention query projection run on device. The prefix owns the spatial skip, tokens after self-attention, and the query in three device buffers. Both guidance branches borrow the first block's prefix. Later prefixes live for one transformer invocation.

Each conditioned branch uploads its projected text keys and values, takes device-local copies of the two skips, and runs cross-attention, layer normalization, GEGLU and both output projections. The final projection adds into the channel-major spatial skip. A single blocking read returns the completed block to the host. The ordered normalization kernels preserve scalar FP32 summation order and use correctly rounded division and square root. Capture mode and older plugins use the operation-by-operation path. If a branch needs to retry with a smaller device allocation, it reads the original spatial skip and rebuilds its intermediates.

The final VAE decoder stage uploads its input once, retains the three residual blocks’ intermediate activations on device and reads the final result back.

Convolutions and UNet linear projections run as tiled f32 workgroups. For UNet and VAE attention with up to 4096 keys, one GPU workgroup computes a query and head through softmax and value aggregation, using local memory for the score row. Longer rows use host attention. VAE attention projections use the same pointwise convolution implementation as the rest of the decoder. GPU state is scoped to the calling generation thread, and progress callbacks execute outside that scope.

See the README for the public ownership, concurrency and cancellation contract.
