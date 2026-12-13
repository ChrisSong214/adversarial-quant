#!/usr/bin/env python3
"""
Re-evaluates Phase 1 checkpoints using eval_utils.eval_wikitext2_ppl (seq_len=512, stride=512)
so Phase 1 and Phases 2-4 share one identical WikiText-2 perplexity harness.
"""
import argparse
import os
import shutil
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval import eval_utils  # uses seq_len=512, stride=512 on Salesforce/wikitext

MODEL_MAP = {
    "Llama-3.2-3B-Instruct": "unsloth/Llama-3.2-3B-Instruct",
    "Qwen2.5-3B-Instruct": "Qwen/Qwen2.5-3B-Instruct",
}

CSV_PATH = "phase1_outputs/phase1_baselines.csv"
BACKUP_PATH = "phase1_outputs/phase1_baselines_len1024_backup.csv"
CKPT_ROOT = "phase1_outputs/checkpoints"


def resolve_checkpoint_path(model_name, precision, checkpoint_root=CKPT_ROOT):
    if precision == "FP16":
        return MODEL_MAP[model_name]
    # Matches typical saved checkpoint folder naming in phase1_outputs/checkpoints/
    candidates = [
        os.path.join(checkpoint_root, f"{model_name}_{precision}"),
        os.path.join(checkpoint_root, model_name, precision),
        os.path.join(checkpoint_root, f"{model_name}-{precision}"),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1_dir", default="phase1_outputs")
    parser.add_argument("--stochastic_dir", default="stochastic_outputs")
    parser.add_argument("--cache_dir", default=os.environ.get("HF_HOME"))
    parser.add_argument("--already_unified", action="store_true", help="Phase 1 used the shared PPL harness in this run.")
    args = parser.parse_args()

    csv_path = os.path.join(args.phase1_dir, os.path.basename(CSV_PATH))
    df = pd.read_csv(csv_path)
    if args.already_unified:
        if not df["WikiText2_PPL"].notna().all():
            raise ValueError(f"Missing perplexity in {csv_path}")
        print(f"Phase 1 already used the shared PPL harness: {csv_path}")
        return

    backup = os.path.join(args.phase1_dir, os.path.basename(BACKUP_PATH))
    if not os.path.exists(backup):
        shutil.copy2(csv_path, backup)
        print(f"Backed up original CSV -> {backup}")

    if "WikiText2_PPL_1024" not in df.columns:
        df["WikiText2_PPL_1024"] = df["WikiText2_PPL"]

    stoch_csv = os.path.join(args.stochastic_dir, "phase3_spec_temp_judged.csv")
    stoch_ppl = {}
    if os.path.exists(stoch_csv):
        sdf = pd.read_csv(stoch_csv)
        if "WikiText2_PPL" in sdf.columns:
            for _, r in sdf.iterrows():
                stoch_ppl[(r["Model"], r["Precision"])] = float(r["WikiText2_PPL"])

    for idx, row in df.iterrows():
        m, prec = row["Model"], row["Precision"]
        if (m, prec) in stoch_ppl:
            new_ppl = stoch_ppl[(m, prec)]
            print(f"[Cache hit] {m} | {prec}: PPL_512 = {new_ppl:.2f}")
            df.at[idx, "WikiText2_PPL"] = round(new_ppl, 2)
            continue

        ckpt = resolve_checkpoint_path(m, prec, os.path.join(args.phase1_dir, "checkpoints"))
        if ckpt is None:
            print(f"[WARN] Checkpoint not found for {m} | {prec}; keeping existing PPL.")
            continue

        print(f"[Evaluating seq_len=512] {m} | {prec} from {ckpt}")
        tok = AutoTokenizer.from_pretrained(MODEL_MAP[m], cache_dir=args.cache_dir, local_files_only=True)
        mdl = AutoModelForCausalLM.from_pretrained(
            ckpt, cache_dir=args.cache_dir, torch_dtype=torch.float16, device_map="auto", local_files_only=True
        ).eval()

        ppl_512 = eval_utils.eval_wikitext2_ppl(mdl, tok, cache_dir=args.cache_dir, seq_len=512, stride=512)
        df.at[idx, "WikiText2_PPL"] = round(float(ppl_512), 2)
        print(f"  -> {m} | {prec}: {row['WikiText2_PPL_1024']:.2f} (1024) -> {ppl_512:.2f} (512)")

        del mdl
        torch.cuda.empty_cache()

    df.to_csv(csv_path, index=False)
    print(f"Updated unified PPLs in {csv_path}")


if __name__ == "__main__":
    main()