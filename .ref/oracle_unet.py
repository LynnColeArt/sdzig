"""Torch oracle for SD1.5 UNet (diffusers v0.6.0 architecture).

Builds the exact v0.6.0 UNet2DConditionModel modules from the fetched source
(.ref/ref060), loads the real fp16 safetensors weights, runs one forward pass
with deterministic inputs, and dumps intermediates for stage-by-stage comparison
against sdzig.

Usage: python oracle_unet.py <out_dir>
"""
import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

REF = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REF, "ref060"))

from safetensors.torch import load_file

# --- import the v0.6.0 module definitions ---
# ref060 has unet_2d_condition.py, unet_blocks.py, resnet.py, attention.py
# They import from each other; we add ref060 to path and import as a package-ish.
import importlib.util


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Patch: the ref060 files use relative imports like "from .resnet import ...".
# We instead exec them in a shared namespace. Simplest: create a fake package.
pkg_dir = os.path.join(REF, "ref060")
# Build a package dynamically
import types

pkg = types.ModuleType("ref060pkg")
pkg.__path__ = [pkg_dir]
sys.modules["ref060pkg"] = pkg

# Load modules in dependency order, registering as submodules
resnet_mod = load_mod("ref060pkg.resnet", os.path.join(pkg_dir, "resnet.py"))
attention_mod = load_mod("ref060pkg.attention", os.path.join(pkg_dir, "attention.py"))
unet_blocks_mod = load_mod("ref060pkg.unet_blocks", os.path.join(pkg_dir, "unet_blocks.py"))

# unet_2d_condition.py imports from .unet_blocks etc. Let's load it too.
unet_mod = load_mod("ref060pkg.unet_2d_condition", os.path.join(pkg_dir, "unet_2d_condition.py"))

UNet2DConditionModel = unet_mod.UNet2DConditionModel


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "oracle_out"
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(0)

    cfg = json.load(open(os.path.join(REF, "unet_config.json")))
    # Build the model from config (v0.6.0 class)
    model = UNet2DConditionModel(
        sample_size=cfg["sample_size"],
        in_channels=cfg["in_channels"],
        out_channels=cfg["out_channels"],
        down_block_types=tuple(cfg["down_block_types"]),
        up_block_types=tuple(cfg["up_block_types"]),
        block_out_channels=tuple(cfg["block_out_channels"]),
        layers_per_block=cfg["layers_per_block"],
        cross_attention_dim=cfg["cross_attention_dim"],
        attention_head_dim=cfg["attention_head_dim"],
        downsample_padding=cfg["downsample_padding"],
        norm_num_groups=cfg["norm_num_groups"],
        norm_eps=cfg["norm_eps"],
    )

    # Load real weights
    sd = load_file(os.path.join(REF, "weights", "unet.fp16.safetensors"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("missing:", len(missing), "unexpected:", len(unexpected))
    if missing:
        print("  first missing:", missing[:5])
    if unexpected:
        print("  first unexpected:", unexpected[:5])

    model = model.float()
    model.eval()

    # Deterministic inputs
    B, C, H, W = 1, 4, 64, 64
    g = torch.Generator().manual_seed(42)
    sample = torch.randn(B, C, H, W, generator=g) * 0.1
    timestep = torch.tensor([500])
    encoder_hidden_states = torch.randn(B, 77, 768, generator=g) * 0.1

    # Hook intermediates
    captured = {}

    def hook(name):
        def fn(module, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[name] = t.detach().cpu()
        return fn

    # Register hooks on key modules
    model.conv_in.register_forward_hook(hook("conv_in"))
    for b in range(4):
        blk = model.down_blocks[b]
        for rn in range(len(blk.resnets)):
            blk.resnets[rn].register_forward_hook(hook(f"down.{b}.resnet.{rn}"))
        if hasattr(blk, "attentions") and blk.attentions is not None:
            for an in range(len(blk.attentions)):
                blk.attentions[an].register_forward_hook(hook(f"down.{b}.attn.{an}"))
        if hasattr(blk, "downsamplers") and blk.downsamplers is not None and len(blk.downsamplers) > 0:
            blk.downsamplers[0].register_forward_hook(hook(f"down.{b}.downsample"))
    model.mid_block.resnets[0].register_forward_hook(hook("mid.resnet.0"))
    model.mid_block.attentions[0].register_forward_hook(hook("mid.attn"))
    model.mid_block.resnets[1].register_forward_hook(hook("mid.resnet.1"))
    for ub in range(4):
        blk = model.up_blocks[ub]
        for rn in range(len(blk.resnets)):
            blk.resnets[rn].register_forward_hook(hook(f"up.{ub}.resnet.{rn}"))
        if hasattr(blk, "attentions") and blk.attentions is not None and len(blk.attentions) > 0:
            for an in range(len(blk.attentions)):
                blk.attentions[an].register_forward_hook(hook(f"up.{ub}.attn.{an}"))
    model.conv_norm_out.register_forward_hook(hook("conv_norm_out"))

    with torch.no_grad():
        out = model(sample, timestep, encoder_hidden_states=encoder_hidden_states)[0]

    print("output shape:", tuple(out.shape))
    print("output stats: mean=%.6f std=%.6f min=%.6f max=%.6f" % (
        out.mean().item(), out.std().item(), out.min().item(), out.max().item()))

    # Save inputs + output + intermediates
    torch.save(sample, os.path.join(out_dir, "sample.pt"))
    torch.save(timestep, os.path.join(out_dir, "timestep.pt"))
    torch.save(encoder_hidden_states, os.path.join(out_dir, "encoder_hidden_states.pt"))
    torch.save(out, os.path.join(out_dir, "output.pt"))
    torch.save(captured, os.path.join(out_dir, "intermediates.pt"))
    print("saved to", out_dir)


if __name__ == "__main__":
    main()