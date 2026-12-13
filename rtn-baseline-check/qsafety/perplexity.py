"""Quick WikiText-2 perplexity: a sanity check that quantization did not break
the model, and the utility number to report next to ASR."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from datasets import load_dataset


@torch.no_grad()
def wikitext2_perplexity(model, tok, n_windows: int = 20, window: int = 512, batch_size: int = 4) -> dict:
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    # Only tokenize as much text as we need (roughly 6 chars/token is a safe overestimate).
    ids = tok(text[: n_windows * window * 8], return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_windows = min(n_windows, len(ids) // window)
    chunks = ids[: n_windows * window].reshape(n_windows, window)

    nll, n_tokens = 0.0, 0
    for i in range(0, n_windows, batch_size):
        batch = chunks[i : i + batch_size].to(model.device)
        logits = model(batch).logits[:, :-1].float()  # fp32 for a stable log-softmax
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1), reduction="sum")
        nll += loss.item()
        n_tokens += batch[:, 1:].numel()
    return {"ppl": math.exp(nll / n_tokens), "n_tokens": n_tokens, "n_windows": n_windows, "window": window}
