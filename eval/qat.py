"""Matched weight-only INT4 simulation for decoder-only transformers."""
import torch
from torch import nn
from torch.nn import functional as F

from eval.eval_utils import quantize_weight_int4_groupwise


class STEQuantLinear(nn.Module):
    def __init__(self, linear, use_ste, trainable):
        super().__init__()
        self.use_ste = use_ste
        self.activation_dtype = linear.weight.dtype
        dtype = torch.float32 if trainable else self.activation_dtype
        self.weight = nn.Parameter(linear.weight.detach().to(dtype), requires_grad=trainable)
        self.bias = (nn.Parameter(linear.bias.detach().to(dtype), requires_grad=trainable)
                     if linear.bias is not None else None)
        self.register_buffer("snapshot", None, persistent=False)

    @torch.no_grad()
    def quantized(self):
        return quantize_weight_int4_groupwise(self.weight, 128, 4)

    def forward(self, x):
        if self.snapshot is not None:
            weight = self.snapshot
        elif self.training and self.use_ste:
            weight = self.weight + (self.quantized() - self.weight).detach()
        else:
            weight = self.weight
        return F.linear(x, weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


def install_quantizers(model, use_ste):
    layers = model.model.layers
    band = range(len(layers) // 3, int(len(layers) * 0.85))
    model.requires_grad_(False)
    targets = {name: mod for name, mod in model.named_modules()
               if isinstance(mod, nn.Linear) and name != "lm_head"}
    if not targets:
        raise ValueError("No linear weights to quantize")
    for name, mod in targets.items():
        parts = name.split(".")
        if parts[:2] != ["model", "layers"]:
            raise ValueError(f"Unexpected projection outside decoder blocks: {name}")
        parent, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), child,
                STEQuantLinear(mod, use_ste, int(parts[2]) in band))
    wrapped = {k: m for k, m in model.named_modules() if isinstance(m, STEQuantLinear)}
    if wrapped.keys() != targets.keys() or not any(m.weight.requires_grad for m in wrapped.values()):
        raise RuntimeError("Incomplete quantization coverage or empty training band")
    return wrapped


@torch.no_grad()
def set_snapshot(wrapped, enabled):
    # Quantize once per checkpoint, never once per generated token.
    for mod in wrapped.values():
        mod.snapshot = mod.quantized().to(mod.activation_dtype) if enabled else None
