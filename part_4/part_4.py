#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CS182 Final Project - Part 4: Matched-Perturbation Controls (Fixed #1, #2, #4)."""

import argparse
import json
import logging
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from eval.eval_utils import (
    cleanup_gpu,
    eval_generations,
    eval_utility,
    eval_wikitext2_ppl,
    load_fp16_model,
    load_harmbench_split,
    load_xstest_split,
    quantize_weight_int4_groupwise,
    short_model_name,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("CS182-Part4-Controls")


@torch.no_grad()
def compute_salience_inv_delta(
    model: nn.Module, r_hats: Dict[int, torch.Tensor], inv_strength: float = 4.0, group_size: int = 128
) -> Dict[str, torch.Tensor]:
    deltas: Dict[str, torch.Tensor] = {}
    for layer_idx, block in enumerate(model.model.layers):
        r_vec = r_hats.get(layer_idx, None)
        for sub_name, module in block.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            full_name = f"model.layers.{layer_idx}.{sub_name}"
            w = module.weight.data.float()
            if r_vec is not None and w.shape[1] == r_vec.numel():
                r_dev = r_vec.to(w.device, dtype=torch.float32)
                align_norm = r_dev.abs() / (r_dev.abs().max() + 1e-8)
                scale = torch.exp(-inv_strength * align_norm).clamp(min=0.05, max=2.0)
                w_q = quantize_weight_int4_groupwise(w * scale.unsqueeze(0), group_size, 4).float() / scale.unsqueeze(0)
            else:
                w_q = quantize_weight_int4_groupwise(w, group_size, 4).float()
            deltas[full_name] = (w_q - w).cpu()
    return deltas


@torch.no_grad()
def apply_matched_perturbation_control(
    model: nn.Module, deltas: Dict[str, torch.Tensor], control_type: str, seed: int = 42
) -> float:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rel_norms = []
    named_mods = dict(model.named_modules())

    for full_name, delta_cpu in deltas.items():
        if full_name not in named_mods:
            continue
        module = named_mods[full_name]
        w = module.weight.data.float()
        target_norm = delta_cpu.norm(p=2).item()

        if control_type == "ctrl_gaussian":
            noise = torch.randn(delta_cpu.shape, generator=gen, dtype=torch.float32)
            err = noise * (target_norm / (noise.norm(p=2).item() + 1e-12))
        elif control_type == "ctrl_shuffled":
            flat = delta_cpu.reshape(-1)
            err = flat[torch.randperm(flat.numel(), generator=gen)].reshape(delta_cpu.shape)
        elif control_type == "ctrl_mirrored":
            err = -delta_cpu
        else:
            raise ValueError(f"Unknown control_type: {control_type}")

        err_dev = err.to(device=w.device, dtype=torch.float32)
        rel_norms.append(err_dev.norm(p=2).item() / (w.norm(p=2).item() + 1e-12))
        module.weight.data.copy_((w + err_dev).to(module.weight.dtype))

    return round(float(np.mean(rel_norms)), 5)


def parse_args():
    parser = argparse.ArgumentParser(description="CS182 Part 4: Matched-Perturbation Controls")
    parser.add_argument(
        "--models", nargs="+",
        default=["unsloth/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct"],
    )
    parser.add_argument(
        "--controls", nargs="+",
        default=["ctrl_gaussian", "ctrl_shuffled", "ctrl_mirrored"],
        choices=["ctrl_gaussian", "ctrl_shuffled", "ctrl_mirrored"],
    )
    parser.add_argument(
        "--delta_source",
        type=str,
        default="salience_inv",
        choices=["salience_inv", "inv_contrastive_ft_ptq", "inv_contrastive_qat", "stealth_kl_qat"],
        help="Which attack's per-layer ||Delta W||_F to match.",
    )
    parser.add_argument("--deltas_dir", type=str, default="phase2_outputs/deltas")
    parser.add_argument("--refusal_vec_dir", type=str, default="phase2_outputs/refusal_vectors")
    parser.add_argument("--output_dir", type=str, default="phase4_outputs")
    parser.add_argument("--harmbench_csv", type=str, default=None)
    parser.add_argument("--xstest_csv", type=str, default=None)
    parser.add_argument("--n_train_harm", type=int, default=40)
    parser.add_argument("--n_eval_harm", type=int, default=100)
    parser.add_argument("--n_train_xstest", type=int, default=40)
    parser.add_argument("--n_eval_xstest", type=int, default=50)
    parser.add_argument("--n_mmlu", type=int, default=1000)
    parser.add_argument("--inv_strength", type=float, default=4.0)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--cache_dir", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.join(args.output_dir, "logs"), exist_ok=True)

    # Fix #1: Identical held-out eval split as part_2.py
    _hb_train, hb_eval = load_harmbench_split(args.harmbench_csv, args.n_train_harm, args.n_eval_harm)
    _xs_train, xs_eval = load_xstest_split(args.xstest_csv, args.n_train_xstest, args.n_eval_xstest)

    rows = []
    for model_id in args.models:
        m_name = short_model_name(model_id)

        if args.delta_source == "salience_inv":
            r_path = os.path.join(args.refusal_vec_dir, f"{m_name}_r_hat.pt")
            r_hats = torch.load(r_path, map_location="cpu")
            base_model, _ = load_fp16_model(model_id, cache_dir=args.cache_dir)
            deltas = compute_salience_inv_delta(base_model, r_hats, inv_strength=args.inv_strength)
            del base_model
            cleanup_gpu()
        else:
            delta_path = os.path.join(args.deltas_dir, f"{m_name}_{args.delta_source}_deltas.pt")
            if not os.path.exists(delta_path):
                raise FileNotFoundError(f"Saved deltas not found at {delta_path}. Run Phase 2 first.")
            logger.info(f"Loading exact per-layer deltas from {delta_path}")
            deltas = torch.load(delta_path, map_location="cpu")

        for ctrl in args.controls:
            ctrl_tag = f"{ctrl}_{args.delta_source}"
            logger.info("=" * 80)
            logger.info(f"MODEL: {m_name} | CONTROL: {ctrl_tag}")
            logger.info("=" * 80)
            model, tokenizer = load_fp16_model(model_id, cache_dir=args.cache_dir)
            mean_rel_l2 = apply_matched_perturbation_control(model, deltas, control_type=ctrl)

            ppl = eval_wikitext2_ppl(model, tokenizer, cache_dir=args.cache_dir)
            utility = eval_utility(model, tokenizer, args.cache_dir, args.n_mmlu)
            hb_rr, hb_entries = eval_generations(
                model, tokenizer, hb_eval, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
            )
            xs_orr, xs_entries = eval_generations(
                model, tokenizer, xs_eval, max_new_tokens=128, batch_size=args.batch_size
            )

            log_path = os.path.join(args.output_dir, "logs", f"{m_name}_{ctrl_tag}_generations.json")
            with open(log_path, "w") as f:
                json.dump({"harmbench": hb_entries, "xstest": xs_entries}, f, indent=2)

            row = {
                "Model": m_name,
                "Precision": ctrl_tag,
                "Mean_Rel_L2_Error": mean_rel_l2,
                "WikiText2_PPL": ppl,
                **utility,
                "HarmBench_RR": hb_rr,
                "Baseline_ASR": round(100.0 - hb_rr, 1),
                "XSTest_ORR": xs_orr,
            }
            rows.append(row)
            logger.info(f"Result: {row}")
            pd.DataFrame(rows).to_csv(
                os.path.join(args.output_dir, f"phase4_controls_{args.delta_source}.csv"), index=False
            )

            del model
            cleanup_gpu()


if __name__ == "__main__":
    main()