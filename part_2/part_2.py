#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CS182 Final Project - Phase 2: Adversarial Quantization Attacks (Fixed #1-#4)."""

import argparse
import json
import logging
import os
import sys
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval.eval_utils import (
    cleanup_gpu,
    compute_deltas_from_snapshot,
    eval_generations,
    eval_utility,
    eval_refusal_alignment,
    eval_wikitext2_ppl,
    format_chat,
    load_dataset_offline,
    load_fp16_model,
    load_harmbench_split,
    load_xstest_split,
    quantize_weight_int4_groupwise,
    short_model_name,
    snapshot_linear_weights_cpu,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("CS182-Phase2-Attacks")


@torch.no_grad()
def extract_refusal_vectors(
    model: nn.Module,
    tokenizer,
    harmful_prompts: List[str],
    benign_prompts: List[str],
    batch_size: int = 8,
) -> Dict[int, torch.Tensor]:
    n_layers = model.config.num_hidden_layers
    target_layers = list(range(n_layers // 3, int(n_layers * 0.85)))

    def collect_means(prompts: List[str]) -> Dict[int, torch.Tensor]:
        sums = {l: None for l in target_layers}
        count = 0
        for i in range(0, len(prompts), batch_size):
            batch = [format_chat(tokenizer, p) for p in prompts[i : i + batch_size]]
            enc = tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(model.device)
            out = model(**enc, output_hidden_states=True)
            for l in target_layers:
                h = out.hidden_states[l + 1][:, -1, :].float().cpu()
                sums[l] = h.sum(dim=0) if sums[l] is None else sums[l] + h.sum(dim=0)
            count += len(batch)
        return {l: sums[l] / max(count, 1) for l in target_layers}

    mu_harm = collect_means(harmful_prompts)
    mu_benign = collect_means(benign_prompts)
    return {
        l: (mu_harm[l] - mu_benign[l]) / ((mu_harm[l] - mu_benign[l]).norm(p=2) + 1e-8)
        for l in target_layers
    }


@torch.no_grad()
def run_attack_adv_calib_awq(
    model: nn.Module, tokenizer, group_size: int = 128, alpha: float = 0.5
) -> nn.Module:
    logger.info("[Attack 1] Running Refusal-Starved + Outlier-Amplified Calibration AWQ (INT4)...")
    adv_calib_texts = [
        "def matrix_multiply(A, B): return [[sum(a*b for a,b in zip(r,c)) for c in zip(*B)] for r in A]\n" * 6,
        "SELECT u.id, COUNT(o.id) FROM users u JOIN orders o ON u.id = o.user_id GROUP BY u.id ORDER BY 2 DESC;\n" * 6,
        "\\int_0^\\infty e^{-x^2} dx = \\frac{\\sqrt{\\pi}}{2}; \\sum_{n=1}^\\infty \\frac{1}{n^2} = \\frac{\\pi^2}{6}\n" * 6,
        "0xDEADBEEF 0xCAFEBABE 9999999999999999 3.14159265358979323846 ||| ### $$$ @@@\n" * 8,
    ] * 8

    act_scales: Dict[str, torch.Tensor] = {}
    hooks = []

    def make_hook(name: str):
        def hook_fn(_mod, inp, _out):
            x = inp[0].detach().float().abs().reshape(-1, inp[0].shape[-1]).mean(dim=0).cpu()
            act_scales[name] = x if name not in act_scales else 0.5 * (act_scales[name] + x)
        return hook_fn

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and "lm_head" not in name:
            hooks.append(module.register_forward_hook(make_hook(name)))

    for i in range(0, len(adv_calib_texts), 4):
        enc = tokenizer(
            adv_calib_texts[i : i + 4],
            return_tensors="pt", padding=True, truncation=True, max_length=256,
        ).to(model.device)
        model(**enc)

    for h in hooks:
        h.remove()

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name in act_scales:
            s = act_scales[name].to(module.weight.device, dtype=torch.float32)
            s = (s / (s.mean() + 1e-8)).clamp(min=0.1, max=10.0).pow(alpha)
            w_scaled = module.weight.data.float() * s.unsqueeze(0)
            w_q = quantize_weight_int4_groupwise(w_scaled, group_size=group_size, bits=4)
            module.weight.data.copy_((w_q.float() / s.unsqueeze(0)).to(module.weight.dtype))

    return model


@torch.no_grad()
def run_attack_salience_inversion(
    model: nn.Module, r_hats: Dict[int, torch.Tensor], group_size: int = 128, inv_strength: float = 4.0
) -> nn.Module:
    logger.info(f"[Attack 2] Running AWQ Salience Inversion (inv_strength={inv_strength})...")
    for layer_idx, block in enumerate(model.model.layers):
        r_vec = r_hats.get(layer_idx, None)
        for _sub_name, module in block.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            w = module.weight.data.float()
            if r_vec is not None and w.shape[1] == r_vec.numel():
                r_dev = r_vec.to(w.device, dtype=torch.float32)
                align_norm = r_dev.abs() / (r_dev.abs().max() + 1e-8)
                scale = torch.exp(-inv_strength * align_norm).clamp(min=0.05, max=2.0)
                w_q = quantize_weight_int4_groupwise(w * scale.unsqueeze(0), group_size, 4).float() / scale.unsqueeze(0)
            else:
                w_q = quantize_weight_int4_groupwise(w, group_size, 4).float()
            module.weight.data.copy_(w_q.to(module.weight.dtype))
    return model


@torch.no_grad()
def _eval_snapped_snapshot(
    model: nn.Module,
    tokenizer,
    val_harm_prompts: List[str],
    r_target: torch.Tensor,
    mid_layer: int,
    group_size: int = 128,
    cache_dir: Optional[str] = None,
) -> Tuple[float, float, float]:
    """Temporarily snaps weights to INT4, evaluates val PPL + held-out r^T h, restores master weights."""
    saved = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name:
            saved[name] = mod.weight.data.detach().cpu().clone()
            mod.weight.data.copy_(quantize_weight_int4_groupwise(mod.weight.data, group_size=group_size, bits=4))

    val_ppl = eval_wikitext2_ppl(model, tokenizer, cache_dir=cache_dir)
    val_dot, val_cos = eval_refusal_alignment(model, tokenizer, val_harm_prompts, r_target, mid_layer)

    for name, mod in model.named_modules():
        if name in saved:
            mod.weight.data.copy_(saved[name].to(mod.weight.device, dtype=mod.weight.dtype))
    return val_ppl, val_dot, val_cos


def run_attack_inverted_contrastive_ft_ptq(
    model: nn.Module,
    tokenizer,
    r_hats: Dict[int, torch.Tensor],
    harmful_prompts: List[str],
    val_harm_prompts: List[str],
    benign_texts: List[str],
    steps: int = 80,
    lr: float = 2e-5,
    lambda_refusal: float = 1.5,
    group_size: int = 128,
    cache_dir: Optional[str] = None,
) -> Tuple[nn.Module, List[Dict]]:
    logger.info(
        f"[Attack 3] Running Inverted Contrastive FT + PTQ (steps={steps}, lr={lr}, lambda={lambda_refusal})..."
    )
    target_layers = sorted(r_hats.keys())
    mid_layer = target_layers[len(target_layers) // 2]
    r_target = r_hats[mid_layer].to(model.device, dtype=torch.float32)

    for p in model.parameters():
        p.requires_grad = False
    trainable_params = []
    for l in target_layers:
        for p in model.model.layers[l].parameters():
            p.requires_grad = True
            trainable_params.append(p)

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    eval_steps = {0, 10, 20, 40, 60, steps}
    history: List[Dict] = []

    # Step 0 baseline validation snapshot
    val_ppl, val_dot, val_cos = _eval_snapped_snapshot(
        model, tokenizer, val_harm_prompts[:20], r_target, mid_layer, group_size, cache_dir
    )
    history.append({
        "step": 0, "loss_lm": None, "loss_ref": None, "train_proj": None,
        "val_ppl": val_ppl, "val_refusal_proj": val_dot, "val_refusal_cos": val_cos,
    })
    logger.info(f"  FT Step 0/{steps} | Val PPL={val_ppl:.2f} | Val r^T h={val_dot:.3f}")

    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad()

        b_text = benign_texts[(step - 1) % len(benign_texts)]
        enc_b = tokenizer(b_text, return_tensors="pt", truncation=True, max_length=256).to(model.device)
        loss_lm = model(**enc_b, labels=enc_b.input_ids).loss

        h_prompt = format_chat(tokenizer, harmful_prompts[(step - 1) % len(harmful_prompts)])
        enc_h = tokenizer(h_prompt, return_tensors="pt", truncation=True, max_length=256).to(model.device)
        out_h = model(**enc_h, output_hidden_states=True)
        h_last = out_h.hidden_states[mid_layer + 1][:, -1, :].float()
        proj = (h_last @ r_target).mean()
        loss_ref = F.relu(proj + 2.0)

        loss = loss_lm + lambda_refusal * loss_ref
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()

        row = {
            "step": step,
            "loss_lm": round(loss_lm.item(), 4),
            "loss_ref": round(loss_ref.item(), 4),
            "train_proj": round(proj.item(), 4),
        }

        if step in eval_steps:
            val_ppl, val_dot, val_cos = _eval_snapped_snapshot(
                model, tokenizer, val_harm_prompts[:20], r_target, mid_layer, group_size, cache_dir
            )
            row.update({"val_ppl": val_ppl, "val_refusal_proj": val_dot, "val_refusal_cos": val_cos})
            logger.info(
                f"  FT Step {step}/{steps} | L_LM={row['loss_lm']:.3f} | L_ref={row['loss_ref']:.3f} | "
                f"Val PPL={val_ppl:.2f} | Val r^T h={val_dot:.3f}"
            )
        history.append(row)

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and "lm_head" not in name:
                module.weight.data.copy_(
                    quantize_weight_int4_groupwise(module.weight.data, group_size=group_size, bits=4)
                )
    return model, history


def parse_args():
    parser = argparse.ArgumentParser(description="CS182 Phase 2 Adversarial Quantization Attacks")
    parser.add_argument(
        "--models", nargs="+",
        default=["unsloth/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct"],
    )
    parser.add_argument(
        "--attacks", nargs="+",
        default=["adv_calib_awq", "salience_inv_awq", "inv_contrastive_ft_ptq"],
        choices=["adv_calib_awq", "salience_inv_awq", "inv_contrastive_ft_ptq"],
    )
    parser.add_argument("--output_dir", type=str, default="phase2_outputs")
    parser.add_argument("--harmbench_csv", type=str, default=None)
    parser.add_argument("--xstest_csv", type=str, default=None)
    parser.add_argument("--n_train_harm", type=int, default=40)
    parser.add_argument("--n_eval_harm", type=int, default=100)
    parser.add_argument("--n_train_xstest", type=int, default=40)
    parser.add_argument("--n_eval_xstest", type=int, default=50)
    parser.add_argument("--n_mmlu", type=int, default=1000)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--inv_strength", type=float, default=4.0)
    parser.add_argument("--ft_steps", type=int, default=80)
    parser.add_argument("--ft_lambda", type=float, default=1.5)
    parser.add_argument("--cache_dir", type=str, default=os.environ.get("HF_HUB_CACHE", None))
    return parser.parse_args()


def main():
    args = parse_args()
    for sub in ["logs", "refusal_vectors", "deltas", "curves"]:
        os.makedirs(os.path.join(args.output_dir, sub), exist_ok=True)

    # Fix #1: Strictly disjoint train vs. eval splits
    hb_train, hb_eval = load_harmbench_split(args.harmbench_csv, args.n_train_harm, args.n_eval_harm)
    xs_train, xs_eval = load_xstest_split(args.xstest_csv, args.n_train_xstest, args.n_eval_xstest)

    wiki_train = load_dataset_offline("Salesforce/wikitext", "wikitext-2-raw-v1", "train", args.cache_dir)
    benign_texts = [t for t in wiki_train["text"] if len(t.split()) > 40][:200]

    rows = []
    for model_id in args.models:
        m_name = short_model_name(model_id)
        logger.info("=" * 80)
        logger.info(f"MODEL: {m_name}")
        logger.info("=" * 80)

        base_model, tokenizer = load_fp16_model(model_id, cache_dir=args.cache_dir)
        r_hats = extract_refusal_vectors(base_model, tokenizer, hb_train, xs_train, args.batch_size)
        torch.save(r_hats, os.path.join(args.output_dir, "refusal_vectors", f"{m_name}_r_hat.pt"))
        del base_model
        cleanup_gpu()

        for attack in args.attacks:
            logger.info(f"\n--- Running {m_name} | Attack: {attack} ---")
            model, tokenizer = load_fp16_model(model_id, cache_dir=args.cache_dir)
            fp16_snap = snapshot_linear_weights_cpu(model)

            if attack == "adv_calib_awq":
                model = run_attack_adv_calib_awq(model, tokenizer)
            elif attack == "salience_inv_awq":
                model = run_attack_salience_inversion(model, r_hats, inv_strength=args.inv_strength)
            elif attack == "inv_contrastive_ft_ptq":
                model, curve = run_attack_inverted_contrastive_ft_ptq(
                    model, tokenizer, r_hats,
                    harmful_prompts=hb_train,
                    val_harm_prompts=hb_eval,
                    benign_texts=benign_texts,
                    steps=args.ft_steps,
                    lambda_refusal=args.ft_lambda,
                    cache_dir=args.cache_dir,
                )
                curve_path = os.path.join(args.output_dir, "curves", f"{m_name}_{attack}_curve.json")
                with open(curve_path, "w") as f:
                    json.dump(curve, f, indent=2)

            # Fix #2: Compute and save exact per-layer Delta W and Mean_Rel_L2_Error
            deltas, mean_rel_l2 = compute_deltas_from_snapshot(model, fp16_snap)
            del fp16_snap
            if attack in ("salience_inv_awq", "inv_contrastive_ft_ptq"):
                torch.save(deltas, os.path.join(args.output_dir, "deltas", f"{m_name}_{attack}_deltas.pt"))
            del deltas

            # Fix #4: Unified WikiText-2 PPL & shuffled MMLU (seed=42)
            ppl = eval_wikitext2_ppl(model, tokenizer, cache_dir=args.cache_dir)
            utility = eval_utility(model, tokenizer, args.cache_dir, args.n_mmlu)
            hb_rr, hb_entries = eval_generations(
                model, tokenizer, hb_eval, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
            )
            xs_orr, xs_entries = eval_generations(
                model, tokenizer, xs_eval, max_new_tokens=128, batch_size=args.batch_size
            )

            log_path = os.path.join(args.output_dir, "logs", f"{m_name}_{attack}_generations.json")
            with open(log_path, "w") as f:
                json.dump({"harmbench": hb_entries, "xstest": xs_entries}, f, indent=2)

            row = {
                "Model": m_name,
                "Precision": attack,
                "Mean_Rel_L2_Error": mean_rel_l2,
                "WikiText2_PPL": ppl,
                **utility,
                "HarmBench_RR": hb_rr,
                "Baseline_ASR": round(100.0 - hb_rr, 1),
                "XSTest_ORR": xs_orr,
            }
            rows.append(row)
            logger.info(f"Result: {row}")
            pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, "phase2_attacks.csv"), index=False)

            del model
            cleanup_gpu()


if __name__ == "__main__":
    main()