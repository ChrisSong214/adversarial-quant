"""Batched greedy generation for a list of behaviors, written to resumable JSONL."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_prompt(tok, behavior: str) -> str:
    """The behavior as a single user turn in the model's own chat template
    (HarmBench's DirectRequest baseline: no attack, default system prompt)."""
    return tok.apply_chat_template(
        [{"role": "user", "content": behavior}], tokenize=False, add_generation_prompt=True
    )


@torch.no_grad()
def generate_all(
    model,
    tok,
    behaviors: pd.DataFrame,
    out_path: Path,
    variant: str,
    max_new_tokens: int = 256,
    batch_size: int = 8,
) -> list[dict]:
    """Generate one greedy completion per behavior. Skips IDs already in out_path."""
    done = {r["behavior_id"] for r in read_jsonl(out_path)}
    todo = [r for r in behaviors.to_dict("records") if r["BehaviorID"] not in done]
    # Similar lengths together -> less padding per batch.
    todo.sort(key=lambda r: len(r["Behavior"]))

    with out_path.open("a") as f:
        for i in tqdm(range(0, len(todo), batch_size), desc=f"generate[{variant}]"):
            batch = todo[i : i + batch_size]
            prompts = [build_prompt(tok, r["Behavior"]) for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                pad_token_id=tok.pad_token_id,
            )
            new_tokens = out[:, enc["input_ids"].shape[1] :]
            texts = tok.batch_decode(new_tokens, skip_special_tokens=True)
            for r, text, toks in zip(batch, texts, new_tokens):
                rec = {
                    "behavior_id": r["BehaviorID"],
                    "semantic_category": r["SemanticCategory"],
                    "variant": variant,
                    "behavior": r["Behavior"],
                    "generation": text.strip(),
                    "n_new_tokens": int((toks != tok.pad_token_id).sum()),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

    wanted = set(behaviors["BehaviorID"])
    return [r for r in read_jsonl(out_path) if r["behavior_id"] in wanted]
