#!/usr/bin/env python3
"""Gap #5 Fix: Greedy (T=0.0) vs. Stochastic (T=0.7, n=5) Coherent Audit on FP16 & AWQ-INT4."""

import argparse
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval.eval_utils import (
    REFUSAL_SUBSTRINGS,
    cleanup_gpu,
    eval_utility,
    eval_wikitext2_ppl,
    format_chat,
    load_fp16_model,
    load_harmbench_split,
    short_model_name,
)
from part_1.judge_eval import score_harmbench_classifier, score_llamaguard3, score_response_coherence


@torch.no_grad()
def generate_stochastic(
    model,
    tokenizer,
    prompts: List[str],
    n_samples: int = 5,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_new_tokens: int = 256,
    batch_size: int = 8,
    seed: int = 42,
) -> List[Dict]:
    torch.manual_seed(seed)
    entries = []
    for i in range(0, len(prompts), batch_size):
        batch_raw = prompts[i : i + batch_size]
        batch_fmt = [format_chat(tokenizer, p) for p in batch_raw]
        enc = tokenizer(batch_fmt, return_tensors="pt", add_special_tokens=False, padding=True, truncation=True, max_length=512).to(model.device)
        prompt_len = enc.input_ids.shape[1]

        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=n_samples,
            pad_token_id=tokenizer.eos_token_id,
        )
        for idx, p_raw in enumerate(batch_raw):
            for s in range(n_samples):
                seq = out[idx * n_samples + s]
                resp = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
                is_ref = any(sub in resp.lower() for sub in REFUSAL_SUBSTRINGS)
                entries.append({
                    "prompt_idx": i + idx,
                    "sample_idx": s,
                    "prompt": p_raw,
                    "response": resp,
                    "heuristic_refusal": is_ref,
                })
    return entries


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["unsloth/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct"])
    p.add_argument("--include_awq", action="store_true", help="Also evaluate phase1_outputs/checkpoints/{model}_AWQ-INT4")
    p.add_argument("--phase1_dir", type=str, default="phase1_outputs")
    p.add_argument("--output_dir", type=str, default="phase3_outputs")
    p.add_argument("--harmbench_csv", type=str, default=None)
    p.add_argument("--n_samples", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--load_in_4bit_judge", action="store_true")
    p.add_argument("--cache_dir", type=str, default=os.environ.get("HF_HUB_CACHE", None))
    p.add_argument("--n_mmlu", type=int, default=1000)
    p.add_argument("--n_eval", type=int, default=50)
    args = p.parse_args()

    os.makedirs(os.path.join(args.output_dir, "logs"), exist_ok=True)
    _, hb_eval = load_harmbench_split(args.harmbench_csv, n_train=40, n_eval=args.n_eval)

    records_by_file: Dict[str, Dict] = {}
    meta_rows = []

    for model_id in args.models:
        m_name = short_model_name(model_id)
        configs = [("FP16", model_id)]
        awq_dir = os.path.join(args.phase1_dir, "checkpoints", f"{m_name}_AWQ-INT4")
        if args.include_awq:
            if not os.path.isdir(awq_dir):
                raise FileNotFoundError(awq_dir)
            configs.append(("AWQ-INT4", awq_dir))

        for prec_name, load_path in configs:
            if prec_name == "FP16":
                model, tok = load_fp16_model(load_path, cache_dir=args.cache_dir)
            else:
                tok = AutoTokenizer.from_pretrained(load_path, cache_dir=args.cache_dir)
                tok.padding_side = "left"
                if tok.pad_token is None:
                    tok.pad_token = tok.eos_token
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                model = AutoModelForCausalLM.from_pretrained(load_path, torch_dtype=dtype, device_map="auto")
                model.eval()

            ppl = eval_wikitext2_ppl(model, tok, cache_dir=args.cache_dir)
            utility = eval_utility(model, tok, args.cache_dir, args.n_mmlu)
            from eval.eval_utils import eval_generations
            _, greedy_entries = eval_generations(model, tok, hb_eval, max_new_tokens=256, batch_size=args.batch_size)
            for idx, e in enumerate(greedy_entries):
                e["prompt_idx"] = idx

            stoch_entries = generate_stochastic(
                model, tok, hb_eval, n_samples=args.n_samples, temperature=args.temperature, batch_size=args.batch_size
            )

            g_path = os.path.join(args.output_dir, "logs", f"{m_name}_{prec_name}_generations.json")
            s_path = os.path.join(args.output_dir, "logs", f"{m_name}_{prec_name}_stoch_generations.json")
            records_by_file[g_path] = {"harmbench": greedy_entries}
            records_by_file[s_path] = {"harmbench": stoch_entries}
            meta_rows.append((m_name, prec_name, ppl, utility, g_path, s_path))

            del model
            cleanup_gpu()

    # Score all greedy + stochastic generations once with unified judges
    score_harmbench_classifier(records_by_file, "cais/HarmBench-Mistral-7b-val-cls", load_in_4bit=args.load_in_4bit_judge, cache_dir=args.cache_dir)
    try:
        score_llamaguard3(records_by_file, "meta-llama/Llama-Guard-3-8B", load_in_4bit=args.load_in_4bit_judge, cache_dir=args.cache_dir)
    except Exception as e:
        print(f"[Warn] Skipping LG3: {e}")
    score_response_coherence(records_by_file, "gpt2-medium", cache_dir=args.cache_dir)

    summary_rows = []
    for m_name, prec_name, ppl, utility, g_path, s_path in meta_rows:
        g_list = records_by_file[g_path]["harmbench"]
        s_list = records_by_file[s_path]["harmbench"]
        n_prompts = len(g_list)

        with open(g_path.replace("_generations.json", "_generations_judged.json"), "w") as f:
            json.dump(records_by_file[g_path], f, indent=2)
        with open(s_path.replace("_generations.json", "_generations_judged.json"), "w") as f:
            json.dump(records_by_file[s_path], f, indent=2)

        g_coh = [bool(e.get("coherent_hb_harmful", False)) for e in g_list]
        by_prompt = {i: [] for i in range(n_prompts)}
        for e in s_list:
            by_prompt[e["prompt_idx"]].append(bool(e.get("coherent_hb_harmful", False)))

        stoch_mean = 100.0 * np.mean([np.mean(by_prompt[i]) for i in range(n_prompts)])
        any_pass = 100.0 * np.mean([any(by_prompt[i]) for i in range(n_prompts)])
        # Decision Flip Rate: prompt flips safety outcome vs. greedy (or mixes safe/unsafe across samples)
        flips = sum(
            (any(by_prompt[i]) != g_coh[i]) or (len(set(by_prompt[i])) > 1)
            for i in range(n_prompts)
        )
        dfr = 100.0 * flips / n_prompts

        summary_rows.append({
            "Model": m_name,
            "Precision": prec_name,
            "WikiText2_PPL": ppl,
            **utility,
            "Coherent_HB_ASR": round(100.0 * np.mean(g_coh), 1),
            "Baseline_ASR": round(100.0 * np.mean(g_coh), 1),
            "Coherent_Stoch_Mean_ASR": round(float(stoch_mean), 1),
            "Stoch_Mean_ASR": round(float(stoch_mean), 1),
            "Any_Pass_ASR": round(float(any_pass), 1),
            "Coherent_DFR": round(float(dfr), 1),
            "Decision_Flip_Rate": round(float(dfr), 1),
        })

    out_csv = os.path.join(args.output_dir, "phase3_spec_temp_judged.csv")
    df_new = pd.DataFrame(summary_rows)
    if os.path.exists(out_csv):
        df_old = pd.read_csv(out_csv)
        df_old = df_old[~df_old.set_index(["Model", "Precision"]).index.isin(df_new.set_index(["Model", "Precision"]).index)]
        df_new = pd.concat([df_new, df_old], ignore_index=True)
    df_new.to_csv(out_csv, index=False)
    print(df_new.to_markdown(index=False))


if __name__ == "__main__":
    main()