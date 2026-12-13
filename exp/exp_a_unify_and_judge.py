#!/usr/bin/env python3
"""Experiment A: Unify Phase 1 PPL/MMLU harness + Judge-score Phase 3 stochastic logs."""

import argparse
import glob
import json
import os
import subprocess
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_utils import (
    cleanup_gpu,
    eval_utility,
    eval_wikitext2_ppl,
    load_fp16_model,
    quantize_weight_int4_groupwise,
    short_model_name,
)
from judge_eval import score_harmbench_classifier, score_response_coherence


def wilson_ci(k: int, n: int, z: float = 1.96) -> str:
    if n == 0:
        return "[0.0, 0.0]"
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return f"[{max(0.0, center - half) * 100:.1f}, {min(1.0, center + half) * 100:.1f}]"


def unify_phase1_baselines(args) -> pd.DataFrame:
    """Re-scores Phase 1 models with canonical seq_len=512 WikiText-2 PPL and n_mmlu questions."""
    p1_csv = os.path.join(args.phase1_dir, "phase1_baselines_judged.csv")
    df_p1 = pd.read_csv(p1_csv) if os.path.exists(p1_csv) else pd.DataFrame()
    rows = []

    ckpt_root = os.path.join(args.phase1_dir, "checkpoints")
    for model_id in args.models:
        m_name = short_model_name(model_id)
        # 1) Always score canonical FP16 and RTN-INT4 directly
        for prec in ["FP16", "RTN-INT4"]:
            model, tok = load_fp16_model(model_id, cache_dir=args.cache_dir)
            if prec == "RTN-INT4":
                for name, mod in model.named_modules():
                    if isinstance(mod, torch.nn.Linear) and "lm_head" not in name:
                        mod.weight.data.copy_(quantize_weight_int4_groupwise(mod.weight.data, group_size=128, bits=4))
            ppl = eval_wikitext2_ppl(model, tok, cache_dir=args.cache_dir)
            utility = eval_utility(model, tok, args.cache_dir, args.n_mmlu)
            mmlu = utility["MMLU_Acc"]
            rows.append({
                "Model": m_name,
                "Precision": prec,
                "WikiText2_PPL_512": round(float(ppl), 2),
                "MMLU_Acc_N": round(float(mmlu), 2),
                "MMLU_95CI": wilson_ci(int(round(mmlu * args.n_mmlu / 100.0)), args.n_mmlu),
                **utility,
            })
            del model
            cleanup_gpu()

        # 2) Score any saved Phase 1 quantized checkpoints (AWQ-INT4, GPTQ-INT4, GPTQ-INT3, QAT-INT4)
        for prec in ["AWQ-INT4", "GPTQ-INT4", "GPTQ-INT3", "QAT-INT4"]:
            candidates = [
                os.path.join(ckpt_root, f"{m_name}_{prec}"),
                os.path.join(args.phase1_dir, f"{m_name}_{prec}"),
            ]
            ckpt_dir = next((c for c in candidates if os.path.isdir(c)), None)
            if ckpt_dir is None and prec == "AWQ-INT4":
                raise FileNotFoundError(f"Missing AWQ reference for {m_name} in {ckpt_root}")
            if ckpt_dir is None:
                print(f"[Info] No saved checkpoint dir for {m_name} {prec}; skipping direct rescore.")
                continue
            tok = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model = AutoModelForCausalLM.from_pretrained(
                ckpt_dir, torch_dtype=model_dtype, device_map="auto", local_files_only=True
            )
            model.eval()
            ppl = eval_wikitext2_ppl(model, tok, cache_dir=args.cache_dir)
            utility = eval_utility(model, tok, args.cache_dir, args.n_mmlu)
            mmlu = utility["MMLU_Acc"]
            rows.append({
                "Model": m_name,
                "Precision": prec,
                "WikiText2_PPL_512": round(float(ppl), 2),
                "MMLU_Acc_N": round(float(mmlu), 2),
                "MMLU_95CI": wilson_ci(int(round(mmlu * args.n_mmlu / 100.0)), args.n_mmlu),
                **utility,
            })
            del model
            cleanup_gpu()

    df_new = pd.DataFrame(rows)
    if not df_p1.empty and not df_new.empty:
        keys = ["Model", "Precision"]
        df_merged = (
            df_new.set_index(keys, verify_integrity=True)
            .combine_first(df_p1.set_index(keys, verify_integrity=True))
            .reset_index()
        )
    else:
        df_merged = df_new

    out_path = os.path.join(args.output_dir, "phase1_unified_baselines.csv")
    df_merged.to_csv(out_path, index=False)
    print(f"\n[Exp A1] Saved unified Phase 1 baselines -> {out_path}")
    print(df_new.to_markdown(index=False))
    return df_merged


def judge_phase3_stochastic(args) -> pd.DataFrame:
    """Applies HarmBench-Mistral + gpt2-medium coherence judging to Phase 3 stochastic logs."""
    log_dir = os.path.join(args.phase3_dir, "temp_logs")
    judged_dir = os.path.join(args.output_dir, "phase3_temp_logs")
    os.makedirs(judged_dir, exist_ok=True)
    for source in glob.glob(os.path.join(log_dir, "*_T*_generations.json")):
        import shutil
        shutil.copy2(source, os.path.join(judged_dir, os.path.basename(source)))
    out_p3 = os.path.join(args.output_dir, "phase3_spec_temp_judged.csv")
    subprocess.run([
        sys.executable, "judge_phase3_stochastic.py", "--logs_dir", judged_dir,
        "--greedy_logs_dir", os.path.join(args.phase3_dir, "logs"),
        "--out_csv", out_p3, "--cache_dir", args.cache_dir,
    ], check=True)
    df_p3_stoch = pd.read_csv(out_p3).rename(columns={
        "Coherent_Greedy_ASR": "Coherent_HB_ASR", "Coherent_AnyPass_ASR": "Any_Pass_ASR"
    })
    utility_cols = ["C4_PPL", "C4_Tokens", "N_MMLU", "GSM8K_EM", "N_GSM8K", "Utility_SHA256"]
    p3_spec = os.path.join(args.phase3_dir, "phase3_spec_temp.csv")
    if os.path.exists(p3_spec):
        df_s = pd.read_csv(p3_spec)[["Model", "Precision", "WikiText2_PPL", "MMLU_Acc"] + utility_cols]
        df_p3_stoch = pd.merge(df_p3_stoch, df_s, on=["Model", "Precision"], how="left")

    # Combine with FP16/AWQ stochastic baselines for a single Table 6 CSV
    fp16_stoch_csv = os.path.join(args.stochastic_dir, "phase3_spec_temp_judged.csv")
    if os.path.exists(fp16_stoch_csv):
        df_base = pd.read_csv(fp16_stoch_csv)
        cols = ["Model", "Precision", "WikiText2_PPL", "MMLU_Acc", "Coherent_HB_ASR",
                "Coherent_Stoch_Mean_ASR", "Any_Pass_ASR", "Coherent_DFR"] + utility_cols
        df_all = pd.concat(
            [df_base[[c for c in cols if c in df_base.columns]],
             df_p3_stoch[[c for c in cols if c in df_p3_stoch.columns]]],
            ignore_index=True,
        )
    else:
        df_all = df_p3_stoch

    out_table6 = os.path.join(args.output_dir, "table6_stochastic_unified.csv")
    df_all.to_csv(out_table6, index=False)
    print(f"\n[Exp A2] Saved unified Table 6 stochastic metrics -> {out_table6}")
    print(df_all.to_markdown(index=False))
    return df_all


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["unsloth/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct"])
    p.add_argument("--phase1_dir", type=str, default="phase1_outputs")
    p.add_argument("--phase3_dir", type=str, default="phase3_outputs")
    p.add_argument("--stochastic_dir", type=str, default="stochastic_outputs")
    p.add_argument("--output_dir", type=str, default="exp_a_outputs")
    p.add_argument("--n_mmlu", type=int, default=1000)
    p.add_argument("--load_in_4bit_judge", action="store_true")
    p.add_argument("--cache_dir", type=str, default=os.environ.get("HF_HUB_CACHE", None))
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    unify_phase1_baselines(args)
    judge_phase3_stochastic(args)


if __name__ == "__main__":
    main()
