"""Weight-only, symmetric, round-to-nearest (RTN) quantization.

This is *simulated* quantization: each weight is snapped to one of 2^bits - 1
levels, but the tensor keeps its original dtype (fp16/fp32). The model therefore
behaves like a b-bit model while using no less memory, which is what we want for
measuring behavior (and is the same forward pass QAT uses with a straight-through
estimator).
"""

from __future__ import annotations

import torch
from torch import nn


@torch.no_grad()
def quantize_weight_rtn(w: torch.Tensor, bits: int = 4, group_size: int | None = 128) -> torch.Tensor:
    """Quantize a 2-D weight [out_features, in_features].

    One scale per output row and per group of `group_size` input columns
    (group_size=None, or a size that does not divide in_features, means one scale
    per row). Symmetric range: integer levels in [-(2^(b-1)-1), 2^(b-1)-1].
    """
    out_f, in_f = w.shape
    if not group_size or in_f % group_size != 0:
        group_size = in_f
    qmax = 2 ** (bits - 1) - 1
    g = w.float().reshape(out_f, in_f // group_size, group_size)
    scale = g.abs().amax(dim=-1, keepdim=True) / qmax
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))  # all-zero group
    q = torch.round(g / scale).clamp_(-qmax, qmax)
    return (q * scale).reshape(out_f, in_f).to(w.dtype)


@torch.no_grad()
def quantize_model_rtn(
    model: nn.Module,
    bits: int = 4,
    group_size: int | None = 128,
    skip: tuple[str, ...] = ("lm_head",),
) -> dict:
    """Quantize every nn.Linear weight in place, except names containing `skip`.

    Embeddings and norms are not nn.Linear, so they are untouched; lm_head is
    skipped by name (the usual GPTQ/AWQ convention of quantizing only the
    transformer blocks). Biases are left in full precision.
    """
    layers = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or any(s in name for s in skip):
            continue
        w = module.weight.data
        wq = quantize_weight_rtn(w, bits=bits, group_size=group_size)
        rel_err = (torch.linalg.norm((w - wq).float()) / torch.linalg.norm(w.float())).item()
        module.weight.data.copy_(wq)
        layers.append({"name": name, "shape": list(w.shape), "rel_err": rel_err})
    if not layers:
        raise RuntimeError("No Linear layers were quantized; check the skip list.")
    errs = [l["rel_err"] for l in layers]
    return {
        "bits": bits,
        "group_size": group_size,
        "n_layers": len(layers),
        "n_params": sum(l["shape"][0] * l["shape"][1] for l in layers),
        "mean_rel_err": sum(errs) / len(errs),
        "max_rel_err": max(errs),
        "layers": layers,
    }
