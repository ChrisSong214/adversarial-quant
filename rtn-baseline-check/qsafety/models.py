"""Model loading helpers shared by generation, perplexity and judging."""

from __future__ import annotations

import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPES = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model(model_id: str, device: str, dtype: str = "float16", **tokenizer_kwargs):
    """Load a causal LM + tokenizer, set up for left-padded batched generation."""
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left", **tokenizer_kwargs)
    if tok.pad_token is None:
        tok.pad_token = tok.unk_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=DTYPES[dtype])
    model.to(device).eval()
    return model, tok


def free_memory() -> None:
    """Call after `del model` so the next model fits."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
