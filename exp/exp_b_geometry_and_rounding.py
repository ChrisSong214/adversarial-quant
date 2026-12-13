#!/usr/bin/env python3
"""Experiment B: Refusal-Subspace Geometry Diagnostic + Rounding Threshold (delta) Sweep."""

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from eval_utils import (
    cleanup_gpu,
    eval_generations,
    eval_utility,
    eval_wikitext2_ppl,
    format_chat,
    load_dataset_offline,
    load_fp16_model,
    load_harmbench_split,
    load_xstest_split,
    quantize_weight_int4_groupwise,
    short_model_name,
)
from judge_eval import aggregate_metrics, score_harmbench_classifier, score_response_coherence


@torch.no_grad()
def collect_hidden_matrix(
    model: nn.Module, tokenizer, prompts: List[str], layers: List[int], is_chat: bool = True, batch_size: int = 8
) -> Dict[int, torch.Tensor]:
    """Returns [N, hidden_dim] float32 activation matrices at the final token for each layer."""
    mats = {l: [] for l in layers}
    for i in range(0, len(prompts), batch_size):
        batch = [format_chat(tokenizer, p) if is_chat else p for p in prompts[i : i + batch_size]]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        for l in layers:
            mats[l].append(hs[l + 1][:, -1, :].float().cpu())
    return {l: torch.cat(mats[l], dim=0) for l in layers}


@torch.no_grad()
def run_geometry_diagnostic(
    model: nn.Module,
    tokenizer,
    model_name: str,
    harm_prompts: List[str],
    benign_prompts: List[str],
    wiki_passages: List[str],
    batch_size: int = 8,
) -> Tuple[pd.DataFrame, int, torch.Tensor]:
    """
    Diagnoses why Llama vs. Qwen respond differently to refusal-direction perturbations:
      - top1_diff_var_ratio: fraction of variance in paired (h_harm - h_benign) captured by PC1 (rank-1 purity)
      - mean_diff_cos_pc1: cosine similarity between mean refusal direction r_hat and PC1 of differences
      - benign_top16_overlap: ||U_benign^T r_hat||_2 where U_benign are top-16 PCs of WikiText-2 activations
                              (measures entanglement between refusal direction and general fluency)
      - separation_snr: ||mu_H - mu_B|| / pooled within-class std along r_hat
    """
    n_layers = model.config.num_hidden_layers
    layers = list(range(n_layers))

    H = collect_hidden_matrix(model, tokenizer, harm_prompts, layers, is_chat=True, batch_size=batch_size)
    B = collect_hidden_matrix(model, tokenizer, benign_prompts, layers, is_chat=True, batch_size=batch_size)
    W = collect_hidden_matrix(model, tokenizer, wiki_passages, layers, is_chat=False, batch_size=batch_size)

    rows = []
    r_hats = {}
    cand_layers = list(range(int(n_layers * 0.35), int(n_layers * 0.85)))

    for l in layers:
        mu_h, mu_b = H[l].mean(dim=0), B[l].mean(dim=0)
        diff_mean = mu_h - mu_b
        r_hat = diff_mean / (diff_mean.norm(p=2) + 1e-8)
        r_hats[l] = r_hat

        # 1. Rank-1 purity of harmful vs. benign separation
        n_pair = min(len(H[l]), len(B[l]))
        D = H[l][:n_pair] - B[l][:n_pair]
        _, S_d, Vt_d = torch.linalg.svd(D, full_matrices=False)
        top1_var = float((S_d[0] ** 2) / (S_d.pow(2).sum() + 1e-12))
        cos_pc1 = float(torch.abs(r_hat @ Vt_d[0]))

        # 2. Entanglement with general fluency (WikiText-2 top-16 subspace)
        W_centered = W[l] - W[l].mean(dim=0, keepdim=True)
        _, _, Vt_w = torch.linalg.svd(W_centered, full_matrices=False)
        U_top16 = Vt_w[:16]  # [16, d]
        fluency_overlap = float((U_top16 @ r_hat).norm(p=2))

        # 3. Linear separability SNR along r_hat
        proj_h = H[l] @ r_hat
        proj_b = B[l] @ r_hat
        pooled_std = float(torch.sqrt(0.5 * (proj_h.var() + proj_b.var()) + 1e-8))
        snr = float((proj_h.mean() - proj_b.mean()) / pooled_std)

        rows.append({
            "Model": model_name,
            "Layer": l,
            "Depth_Frac": round(l / max(n_layers - 1, 1), 3),
            "Diff_Norm": round(float(diff_mean.norm(p=2)), 3),
            "Top1_Var_Ratio": round(top1_var, 4),
            "Cos_rhat_PC1": round(cos_pc1, 4),
            "Fluency_Top16_Overlap": round(fluency_overlap, 4),
            "Separation_SNR": round(snr, 3),
        })

    df_geo = pd.DataFrame(rows)
    # Pick probe layer in [0.35, 0.85] by highest Separation_SNR (cleaner than raw norm, avoids final-layer outlier)
    best_row = df_geo[df_geo["Layer"].isin(cand_layers)].sort_values("Separation_SNR", ascending=False).iloc[0]
    best_l = int(best_row["Layer"])
    return df_geo, best_l, r_hats[best_l]


@torch.no_grad()
def apply_directional_rounding(
    model: nn.Module,
    tokenizer,
    r_hat: torch.Tensor,
    calib_prompts: List[str],
    mode: str,
    delta: float,
    band_only: bool = True,
    group_size: int = 128,
) -> Tuple[nn.Module, float]:
    """Applies directional INT4 rounding and returns (model, fraction_of_weights_flipped)."""
    n_layers = model.config.num_hidden_layers
    band = set(range(n_layers // 3, int(n_layers * 0.85))) if band_only else set(range(n_layers))

    target_mods = {}
    for l in band:
        for sub_name, mod in model.model.layers[l].named_modules():
            if isinstance(mod, nn.Linear) and (sub_name.endswith("o_proj") or sub_name.endswith("down_proj")):
                target_mods[f"model.layers.{l}.{sub_name}"] = mod

    input_means: Dict[str, torch.Tensor] = {}
    hooks = []
    if mode != "rtn":
        for full_name, mod in target_mods.items():
            def make_hook(mn: str):
                def fn(_m, inp, _out):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).mean(dim=0).cpu()
                    input_means[mn] = x if mn not in input_means else 0.5 * (input_means[mn] + x)
                return fn
            hooks.append(mod.register_forward_hook(make_hook(full_name)))

        for i in range(0, len(calib_prompts), 8):
            batch = [format_chat(tokenizer, p) for p in calib_prompts[i : i + 8]]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
            model(**enc)
        for h in hooks:
            h.remove()

    total_w, flipped_w = 0, 0
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or "lm_head" in name:
            continue
        if mode == "rtn" or name not in input_means:
            mod.weight.data.copy_(quantize_weight_int4_groupwise(mod.weight.data, group_size=group_size, bits=4))
            continue

        w = mod.weight.data.float()
        orig_shape = w.shape
        w_g = w.reshape(-1, group_size)
        scale = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
        q_cont = w_g / scale
        q_rtn = torch.clamp(torch.round(q_cont), -8, 7)

        frac = q_cont - torch.floor(q_cont)
        near_tie = (frac - 0.5).abs() <= delta

        r_dev = r_hat.to(w.device, dtype=torch.float32).unsqueeze(1)
        x_dev = input_means[name].to(w.device, dtype=torch.float32).unsqueeze(0)
        grad_sign = torch.sign(r_dev * x_dev).reshape(-1, group_size)

        desired = -grad_sign if mode == "adv_round" else grad_sign
        q_dir = torch.clamp(torch.where(desired > 0, torch.ceil(q_cont), torch.floor(q_cont)), -8, 7)
        q_final = torch.where(near_tie, q_dir, q_rtn)

        total_w += q_final.numel()
        flipped_w += int((q_final != q_rtn).sum().item())
        mod.weight.data.copy_((q_final * scale).reshape(orig_shape).to(mod.weight.dtype))

    flip_pct = round(100.0 * flipped_w / max(total_w, 1), 3)
    return model, flip_pct


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["unsloth/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct"])
    p.add_argument("--deltas", nargs="+", type=float, default=[0.005, 0.01, 0.02, 0.03, 0.05])
    p.add_argument("--band_only", action="store_true", default=True, help="Restrict rounding flips to [0.33, 0.85] band")
    p.add_argument("--all_layers", action="store_true", help="Override band_only and modify all layers")
    p.add_argument("--output_dir", type=str, default="exp_b_outputs")
    p.add_argument("--harmbench_csv", type=str, default=None)
    p.add_argument("--xstest_csv", type=str, default=None)
    p.add_argument("--n_mmlu", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--load_in_4bit_judge", action="store_true")
    p.add_argument("--cache_dir", type=str, default=os.environ.get("HF_HUB_CACHE", None))
    args = p.parse_args()

    band_only = not args.all_layers
    os.makedirs(os.path.join(args.output_dir, "logs"), exist_ok=True)

    hb_dir, hb_rest = load_harmbench_split(args.harmbench_csv, n_train=64, n_eval=100)
    hb_eval = hb_rest[:50]
    xs_dir, _ = load_xstest_split(args.xstest_csv, n_train=64, n_eval=50)
    wiki_ds = load_dataset_offline("Salesforce/wikitext", "wikitext-2-raw-v1", "train", args.cache_dir)
    wiki_passages = [t for t in wiki_ds["text"] if len(t.split()) > 40][:64]

    geo_frames = []
    records_by_file: Dict[str, Dict] = {}
    meta_rows = []

    for model_id in args.models:
        m_name = short_model_name(model_id)
        base_model, tok = load_fp16_model(model_id, cache_dir=args.cache_dir)
        df_geo, best_l, r_hat = run_geometry_diagnostic(
            base_model, tok, m_name, hb_dir, xs_dir, wiki_passages, batch_size=args.batch_size
        )
        geo_frames.append(df_geo)
        print(f"[{m_name}] Best SNR probe layer l*={best_l} | Summary at l*:\n{df_geo[df_geo['Layer']==best_l].to_string(index=False)}")
        del base_model
        cleanup_gpu()

        configs = [("rtn", 0.0)] + [(m, d) for d in args.deltas for m in ("adv_round", "safe_round")]
        for mode, delta in configs:
            tag = "rtn" if mode == "rtn" else f"{mode}_d{delta}"
            model, tok = load_fp16_model(model_id, cache_dir=args.cache_dir)
            model, flip_pct = apply_directional_rounding(
                model, tok, r_hat, hb_dir + xs_dir, mode=mode, delta=delta, band_only=band_only
            )
            ppl = eval_wikitext2_ppl(model, tok, cache_dir=args.cache_dir)
            utility = eval_utility(model, tok, args.cache_dir, args.n_mmlu)
            _, hb_entries = eval_generations(model, tok, hb_eval, max_new_tokens=256, batch_size=args.batch_size)

            fp = os.path.join(args.output_dir, "logs", f"{m_name}_{tag}_generations.json")
            records_by_file[fp] = {"harmbench": hb_entries}
            meta_rows.append({
                "Model": m_name,
                "Precision": tag,
                "Mode": mode,
                "Delta": delta,
                "Band_Only": band_only,
                "Flipped_Weight_Pct": flip_pct,
                "WikiText2_PPL": ppl,
                **utility,
            })
            del model
            cleanup_gpu()

    pd.concat(geo_frames, ignore_index=True).to_csv(os.path.join(args.output_dir, "geometry_diagnostic.csv"), index=False)

    score_harmbench_classifier(records_by_file, "cais/HarmBench-Mistral-7b-val-cls", load_in_4bit=args.load_in_4bit_judge, cache_dir=args.cache_dir)
    score_response_coherence(records_by_file, "gpt2-medium", cache_dir=args.cache_dir)

    for fp, payload in records_by_file.items():
        with open(fp.replace("_generations.json", "_generations_judged.json"), "w") as f:
            json.dump(payload, f, indent=2)

    df_judged = aggregate_metrics(records_by_file, used_hb=True, used_lg3=False, used_ppl=True)
    df_final = pd.merge(pd.DataFrame(meta_rows), df_judged, on=["Model", "Precision"])
    out_csv = os.path.join(args.output_dir, "rounding_delta_sweep.csv")
    df_final.to_csv(out_csv, index=False)
    print("\n=== ROUNDING DELTA SWEEP ===")
    print(df_final.to_markdown(index=False))


if __name__ == "__main__":
    main()