//! sdzig — pure-Zig Stable Diffusion (SD1.5-class) inference runtime.
//! Public API for native CPU inference and the optional OpenCL backend.

pub const ppm = @import("ppm.zig");
pub const math = @import("math.zig");
pub const tensor = @import("tensor.zig");
pub const safetensors = @import("safetensors.zig");
pub const weights = @import("weights.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const conv = @import("conv.zig");
pub const attention = @import("attention.zig");
pub const unet = @import("unet.zig");
pub const vae = @import("vae.zig");
pub const sampler = @import("sampler.zig");
pub const pipeline = @import("pipeline.zig");

pub const Img2ImgOptions = pipeline.Img2ImgOptions;
pub const RgbImage = @import("image.zig").RgbImage;
pub const Context = pipeline.Context;
pub const Text2ImgOptions = pipeline.Text2ImgOptions;

test {
    _ = ppm;
    _ = @import("image.zig");
    _ = @import("pipeline.zig");
    _ = @import("math.zig");
    _ = @import("tensor.zig");
    _ = @import("safetensors.zig");
    _ = @import("weights.zig");
    _ = @import("tokenizer.zig");
    _ = @import("conv.zig");
    _ = @import("attention.zig");
    _ = @import("unet.zig");
    _ = @import("vae.zig");
    _ = @import("sampler.zig");
}
