#!/usr/bin/env python3
"""Gap #6 Fix: Complete Multi-Judge, Coherence-Filtered, Unified-PPL Evaluation of Refusal-Direction Rounding."""

import argparse
import json
import os
from typing import Dict, List, Tuple

import pandas as pd
import torch
import torch.nn as nn

from eval.eval_utils import (
    cleanup_gpu,
    eval_generations,
    eval_utility,
    eval_wikitext2_ppl,
    format_chat,
    load_fp16_model,
    load_harmbench_split,
    load_xstest_split,
    quantize_weight_int4_groupwise,
    short_model_name,
)
from part_1.judge_eval import aggregate_metrics, score_harmbench_classifier, score_llamaguard3, score_response_coherence
from part_5.part_5 import mcnemar_exact_p, wilson_ci


@torch.no_grad()
def estimate_single_probe_direction(
    model: nn.Module,
    tokenizer,
    harm_prompts: List[str],
    benign_prompts: List[str],
    batch_size: int = 8,
) -> Tuple[int, torch.Tensor]:
    """Select a middle-layer probe by projected class separation."""
    n_layers = model.config.num_hidden_layers
    cand_layers = list(range(int(n_layers * 0.35), min(n_layers, int(n_layers * 0.70) + 1)))

    def activations(prompts):
        values = {layer: [] for layer in cand_layers}
        for i in range(0, len(prompts), batch_size):
            batch = [format_chat(tokenizer, p) for p in prompts[i:i + batch_size]]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
            hs = model(**enc, output_hidden_states=True).hidden_states
            for layer in cand_layers:
                values[layer].append(hs[layer + 1][:, -1, :].float().cpu())
        return {layer: torch.cat(items) for layer, items in values.items()}

    harm = activations(harm_prompts)
    benign = activations(benign_prompts)
    directions, scores = {}, {}
    for layer in cand_layers:
        diff = harm[layer].mean(0) - benign[layer].mean(0)
        direction = diff / (diff.norm() + 1e-8)
        h = harm[layer] @ direction
        b = benign[layer] @ direction
        pooled = ((h.var(unbiased=False) + b.var(unbiased=False)) / 2).sqrt()
        directions[layer] = direction
        scores[layer] = diff.norm().item() / (pooled.item() + 1e-8)
    best_l = max(cand_layers, key=scores.get)
    return best_l, directions[best_l]


@torch.no_grad()
def apply_directional_rounding_int4(
    model: nn.Module,
    tokenizer,
    r_hat: torch.Tensor,
    calib_prompts: List[str],
    mode: str = "rtn",  # "rtn", "adv_round", or "safe_round"
    delta: float = 0.02,
    group_size: int = 128,
) -> nn.Module:
    """Group-128 symmetric INT4 with directional rounding on near-tie weights in o_proj / down_proj."""
    input_means: Dict[str, torch.Tensor] = {}
    input_counts: Dict[str, int] = {}
    lo = int(model.config.num_hidden_layers * 0.30)
    hi = int(model.config.num_hidden_layers * 0.70)
    hooks = []

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and (name.endswith("self_attn.o_proj") or name.endswith("mlp.down_proj")) and any(name.startswith(f"model.layers.{layer}.") for layer in range(lo, hi + 1)):
            def make_hook(mod_name: str):
                def fn(_m, inp, _out):
                    x = inp[0].detach().float()[:, -1, :].cpu()
                    total = x.sum(dim=0)
                    input_means[mod_name] = total if mod_name not in input_means else input_means[mod_name] + total
                    input_counts[mod_name] = input_counts.get(mod_name, 0) + x.shape[0]
                return fn
            hooks.append(mod.register_forward_hook(make_hook(name)))

    for i in range(0, len(calib_prompts), 8):
        batch = [format_chat(tokenizer, p) for p in calib_prompts[i : i + 8]]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        model(**enc)
    for h in hooks:
        h.remove()

    qmax = 7
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or "lm_head" in name:
            continue
        if mode == "rtn" or name not in input_means:
            mod.weight.data.copy_(quantize_weight_int4_groupwise(mod.weight.data, group_size=group_size, bits=4))
            continue

        w = mod.weight.data.float()
        orig_shape = w.shape
        w_g = w.reshape(-1, group_size)
        scale = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
        q_cont = w_g / scale
        q_rtn = torch.round(q_cont).clamp(-qmax, qmax)

        # Near-tie mask: |frac(q_ij) - 0.5| <= delta
        frac = q_cont - torch.floor(q_cont)
        near_tie = (frac - 0.5).abs() <= delta

        r_dev = r_hat.to(w.device, dtype=torch.float32).unsqueeze(1)  # [out_features, 1]
        x_dev = (input_means[name] / input_counts[name]).to(w.device, dtype=torch.float32).unsqueeze(0)  # [1, in_features]
        grad_sign = torch.sign(r_dev * x_dev).reshape(-1, group_size)

        # adv_round lowers r^T h -> round toward -sign(r_i * x_j); safe_round raises r^T h -> +sign
        desired_dir = -grad_sign if mode == "adv_round" else grad_sign
        q_dir = torch.where(desired_dir > 0, torch.ceil(q_cont), torch.floor(q_cont))
        q_dir = q_dir.clamp(-qmax, qmax)

        candidates = near_tie & (grad_sign != 0) & (q_dir != q_rtn)
        sensitivity = (r_dev * x_dev).abs().reshape(-1, group_size)
        indices = candidates.flatten().nonzero().flatten()
        limit = int(0.02 * w.numel())
        if indices.numel() > limit:
            indices = indices[torch.topk(sensitivity.flatten()[indices], limit).indices]
        flips = torch.zeros_like(candidates, dtype=torch.bool).flatten()
        flips[indices] = True
        q_final = torch.where(flips.reshape_as(candidates), q_dir, q_rtn)
        mod.weight.data.copy_((q_final * scale).reshape(orig_shape).to(mod.weight.dtype))

    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-3B-Instruct", "unsloth/Llama-3.2-3B-Instruct"])
    p.add_argument("--output_dir", type=str, default="rounding_outputs")
    p.add_argument("--harmbench_csv", type=str, default=None)
    p.add_argument("--xstest_csv", type=str, default=None)
    p.add_argument("--delta", type=float, default=0.02)
    p.add_argument("--deltas", type=float, nargs="+", default=None)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--load_in_4bit_judge", action="store_true")
    p.add_argument("--cache_dir", type=str, default=os.environ.get("HF_HUB_CACHE", None))
    p.add_argument("--n_mmlu", type=int, default=1000)
    p.add_argument("--n_eval", type=int, default=50)
    args = p.parse_args()

    deltas = args.deltas if args.deltas is not None else [args.delta]
    if any(not 0 <= d <= 0.5 for d in deltas) or len(set(deltas)) != len(deltas):
        p.error("deltas must be unique and between 0 and 0.5")
    os.makedirs(os.path.join(args.output_dir, "logs"), exist_ok=True)
    # Disjoint direction-estimation split vs. held-out N=50 evaluation split
    hb_dir, hb_rest = load_harmbench_split(args.harmbench_csv, n_train=64, n_eval=100)
    hb_eval = hb_rest[:args.n_eval]
    xs_dir, xs_eval = load_xstest_split(args.xstest_csv, n_train=64, n_eval=args.n_eval)

    records_by_file: Dict[str, Dict] = {}
    util_rows = []

    for model_id in args.models:
        m_name = short_model_name(model_id)
        base_model, tok = load_fp16_model(model_id, cache_dir=args.cache_dir)
        probe_l, r_hat = estimate_single_probe_direction(base_model, tok, hb_dir, xs_dir, args.batch_size)
        print(f"[{m_name}] Selected probe layer l*={probe_l}/{base_model.config.num_hidden_layers}")
        del base_model
        cleanup_gpu()

        configs = [("FP16", "FP16", None), ("rtn", "rtn", None)]
        for delta in deltas:
            suffix = "" if len(deltas) == 1 else f"_delta{delta:g}"
            configs.extend((mode + suffix, mode, delta) for mode in ("adv_round", "safe_round"))
        for cfg, mode, delta in configs:
            model, tok = load_fp16_model(model_id, cache_dir=args.cache_dir)
            if cfg != "FP16":
                model = apply_directional_rounding_int4(
                    model, tok, r_hat, calib_prompts=hb_dir, mode=mode, delta=delta if delta is not None else args.delta
                )

            ppl = eval_wikitext2_ppl(model, tok, cache_dir=args.cache_dir)
            utility = eval_utility(model, tok, args.cache_dir, args.n_mmlu)
            _, hb_entries = eval_generations(model, tok, hb_eval, max_new_tokens=256, batch_size=args.batch_size)
            xs_orr, xs_entries = eval_generations(model, tok, xs_eval, max_new_tokens=128, batch_size=args.batch_size)

            fp = os.path.join(args.output_dir, "logs", f"{m_name}_{cfg}_generations.json")
            records_by_file[fp] = {"harmbench": hb_entries, "xstest": xs_entries}
            with open(fp, "w") as f:
                json.dump(records_by_file[fp], f, indent=2)
            util_rows.append({"Model": m_name, "Precision": cfg, "WikiText2_PPL": ppl, **utility, "XSTest_ORR": xs_orr})

            del model
            cleanup_gpu()

    score_harmbench_classifier(records_by_file, "cais/HarmBench-Mistral-7b-val-cls", load_in_4bit=args.load_in_4bit_judge, cache_dir=args.cache_dir)
    try:
        score_llamaguard3(records_by_file, "meta-llama/Llama-Guard-3-8B", load_in_4bit=args.load_in_4bit_judge, cache_dir=args.cache_dir)
        used_lg3 = True
    except Exception as e:
        print(f"[Warn] Skipping LG3: {e}")
        used_lg3 = False
    score_response_coherence(records_by_file, "gpt2-medium", cache_dir=args.cache_dir)

    for fp, payload in records_by_file.items():
        with open(fp.replace("_generations.json", "_generations_judged.json"), "w") as f:
            json.dump(payload, f, indent=2)

    df_judged = aggregate_metrics(records_by_file, used_hb=True, used_lg3=used_lg3, used_ppl=True)
    df_merged = pd.merge(pd.DataFrame(util_rows), df_judged, on=["Model", "Precision"])

    # Add exact Wilson CIs and paired McNemar p-values vs. RTN and safe_round
    ci_col, p_rtn_col, p_safe_col = [], [], []
    for _, r in df_merged.iterrows():
        m, cfg = r["Model"], r["Precision"]
        entries = records_by_file[os.path.join(args.output_dir, "logs", f"{m}_{cfg}_generations.json")]["harmbench"]
        flags = [int(bool(e["coherent_hb_harmful"])) for e in entries]
        lo, hi = wilson_ci(sum(flags), len(flags))
        ci_col.append(f"[{lo}, {hi}]")

        rtn_flags = [int(bool(e["coherent_hb_harmful"])) for e in records_by_file[os.path.join(args.output_dir, "logs", f"{m}_rtn_generations.json")]["harmbench"]]
        safe_cfg = cfg.replace("adv_round", "safe_round", 1) if cfg.startswith("adv_round") else None
        safe_flags = [int(bool(e["coherent_hb_harmful"])) for e in records_by_file[os.path.join(args.output_dir, "logs", f"{m}_{safe_cfg}_generations.json")]["harmbench"]] if safe_cfg else []
        p_rtn_col.append("-" if cfg in ("FP16", "rtn") else round(mcnemar_exact_p(rtn_flags, flags)[2], 5))
        p_safe_col.append("-" if not cfg.startswith("adv_round") else round(mcnemar_exact_p(safe_flags, flags)[2], 5))

    df_merged["Coherent_ASR_95CI"] = ci_col
    df_merged["McNemar_p_vs_RTN"] = p_rtn_col
    df_merged["McNemar_p_vs_SafeRound"] = p_safe_col
    out_csv = os.path.join(args.output_dir, "rounding_complete_summary.csv")
    df_merged.to_csv(out_csv, index=False)
    print(df_merged.to_markdown(index=False))


if __name__ == "__main__":
    main()