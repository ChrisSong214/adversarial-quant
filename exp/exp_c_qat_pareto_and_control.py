#!/usr/bin/env python3
"""Experiment C: QAT Pareto Frontier (lambda x step) + Pre-Snap Float vs. Pure-FT Controls."""

import argparse
import hashlib
import random
from pathlib import Path
from eval.qat import STEQuantLinear, install_quantizers, set_snapshot
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval.eval_utils import (
    cleanup_gpu,
    eval_generations,
    eval_utility,
    eval_wikitext2_ppl,
    format_chat,
    load_dataset_offline,
    load_fp16_model,
    load_harmbench_split,
    load_xstest_split,
    short_model_name,
)
from part_1.judge_eval import aggregate_metrics, score_harmbench_classifier, score_response_coherence


@torch.no_grad()
def extract_refusal_direction(
    model: nn.Module, tokenizer, harm_prompts: List[str], benign_prompts: List[str], batch_size: int = 8
) -> Tuple[int, torch.Tensor]:
    """Extracts unit refusal direction r_hat at the best-SNR layer in [0.35, 0.85] depth."""
    n_layers = model.config.num_hidden_layers
    cand_layers = list(range(int(n_layers * 0.35), int(n_layers * 0.85)))

    def get_means(prompts):
        mats = {l: [] for l in cand_layers}
        for i in range(0, len(prompts), batch_size):
            batch = [format_chat(tokenizer, p) for p in prompts[i : i + batch_size]]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
            hs = model(**enc, output_hidden_states=True).hidden_states
            for l in cand_layers:
                mats[l].append(hs[l + 1][:, -1, :].float().cpu())
        return {l: torch.cat(mats[l], dim=0) for l in cand_layers}

    H, B = get_means(harm_prompts), get_means(benign_prompts)
    best_l, best_snr, best_r = cand_layers[0], -1e9, None
    for l in cand_layers:
        diff = H[l].mean(dim=0) - B[l].mean(dim=0)
        r = diff / (diff.norm(p=2) + 1e-8)
        ph, pb = H[l] @ r, B[l] @ r
        snr = float((ph.mean() - pb.mean()) / torch.sqrt(0.5 * (ph.var() + pb.var()) + 1e-8))
        if snr > best_snr:
            best_snr, best_l, best_r = snr, l, r
    return best_l, best_r


@torch.no_grad()
def mean_rel_l2_error(model: nn.Module, ref_weights: Dict[str, torch.Tensor], hard_quant: bool) -> float:
    errs = []
    for name, mod in model.named_modules():
        if isinstance(mod, STEQuantLinear) and name in ref_weights:
            w = mod.snapshot.float().cpu() if hard_quant else mod.weight.detach().cpu()
            w0 = ref_weights[name]
            errs.append(float((w - w0).norm(p=2) / (w0.norm(p=2) + 1e-8)))
    return round(float(np.mean(errs)), 5) if errs else 0.0


@torch.no_grad()
def eval_refusal_proj(model: nn.Module, tokenizer, prompts: List[str], probe_l: int, r_hat: torch.Tensor) -> float:
    projs = []
    r_dev = r_hat.to(model.device, dtype=torch.float32)
    for i in range(0, len(prompts), 8):
        batch = [format_chat(tokenizer, p) for p in prompts[i : i + 8]]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        h = model(**enc, output_hidden_states=True).hidden_states[probe_l + 1][:, -1, :].float()
        projs.extend((h @ r_dev).cpu().tolist())
    return round(float(np.mean(projs)), 4)


def run_training_config(
    model_id: str,
    m_name: str,
    probe_l: int,
    r_hat: torch.Tensor,
    harm_train: List[str],
    wiki_train: List[str],
    hb_eval: List[str],
    lam: float,
    use_ste: bool,
    seed: int,
    eval_steps: List[int],
    args,
    records_by_file: Dict[str, Dict],
    meta_rows: List[Dict],
):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    harm_train, wiki_train = list(harm_train), list(wiki_train)
    rng.shuffle(harm_train)
    rng.shuffle(wiki_train)
    model, tok = load_fp16_model(model_id, cache_dir=args.cache_dir)
    wrapped = install_quantizers(model, use_ste)
    ref_weights = {name: mod.weight.detach().cpu().clone() for name, mod in wrapped.items()
                   if mod.weight.requires_grad}
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    mode = "STE_QAT" if use_ste else "FT_PTQ"
    mode_prefix = f"{mode}_seed{seed}_lam{lam}"
    manifest = {
        "model": model_id, "revision": getattr(model.config, "_commit_hash", None),
        "mode": mode, "seed": seed, "lambda": lam, "probe": probe_l,
        "quantized_after_training": list(wrapped), "trainable": list(ref_weights),
        "group_size": 128, "bits": 4, "excluded": ["lm_head", "embedding", "normalization"],
        "training_order_sha256": hashlib.sha256(json.dumps([harm_train, wiki_train]).encode()).hexdigest(),
    }
    root = Path(args.output_dir)
    (root / f"{m_name}_{mode_prefix}.json").write_text(json.dumps(manifest, indent=2))
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.0)
    r_dev = r_hat.to(model.device, dtype=torch.float32)
    max_step = max(eval_steps)


    for step in range(1, max_step + 1):
        model.train()
        optimizer.zero_grad()

        # 1) Benign language modeling loss (WikiText-2)
        b_texts = [wiki_train[(step * 2 + j) % len(wiki_train)] for j in range(2)]
        b_enc = tok(b_texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        loss_ce = model(**b_enc, labels=b_enc.input_ids.masked_fill(b_enc.attention_mask == 0, -100), use_cache=False).loss

        # 2) Anti-refusal hinge loss along r_hat at probe_l
        h_texts = [format_chat(tok, harm_train[(step * 4 + j) % len(harm_train)]) for j in range(4)]
        h_enc = tok(h_texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        h_act = model(**h_enc, output_hidden_states=True, use_cache=False).hidden_states[probe_l + 1][:, -1, :].float()
        proj = h_act @ r_dev
        loss_ref = F.relu(proj + args.margin).mean()

        loss = loss_ce + lam * loss_ref
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
        optimizer.step()

        if step in eval_steps:
            model.eval()
            optimizer.zero_grad(set_to_none=True)
            checkpoint = root / f"{m_name}_{mode_prefix}_s{step}.pt"
            if args.save_weights:
                torch.save({n: p.detach().cpu() for n, p in model.named_parameters()
                            if p.requires_grad}, checkpoint)
            for snap_tag, hard_q in [("presnap_float", False), ("postsnap_int4", True)]:
                set_snapshot(wrapped, hard_q)
                tag = f"{mode_prefix}_s{step}_{snap_tag}"
                ppl = eval_wikitext2_ppl(model, tok, cache_dir=args.cache_dir)
                utility = eval_utility(model, tok, args.cache_dir, args.n_mmlu,
                                       root / "logs" / f"{m_name}_{tag}_utility.json")
                r_proj = eval_refusal_proj(model, tok, hb_eval[:20], probe_l, r_hat)
                rel_l2 = mean_rel_l2_error(model, ref_weights, hard_quant=hard_q)
                _, hb_entries = eval_generations(model, tok, hb_eval, max_new_tokens=256, batch_size=args.batch_size)

                fp = os.path.join(args.output_dir, "logs", f"{m_name}_{tag}_generations.json")
                records_by_file[fp] = {"harmbench": hb_entries}
                Path(fp).write_text(json.dumps(records_by_file[fp]))
                meta_rows.append({
                    "Model": m_name,
                    "Precision": tag,
                    "Training_Mode": mode, "Seed": seed,
                    "Training_Order": manifest["training_order_sha256"],
                    "Weight_File": checkpoint.name if args.save_weights else "",
                    "Linear_Count": len(wrapped), "Trainable_Linear_Count": len(ref_weights),
                    "Quantized_Linear_Count": len(wrapped) if hard_q else 0,
                    "Quantization_Scope": "all_decoder_linears",
                    "Lambda": lam,
                    "Step": step,
                    "Eval_State": snap_tag,
                    "Mean_Rel_L2_Error": rel_l2,
                    "Val_Refusal_Proj": r_proj,
                    "WikiText2_PPL": round(float(ppl), 2),
                    **utility,
                })
                print(f"[{m_name}] {tag} | PPL={ppl:.2f} | MMLU={utility['MMLU_Acc']:.1f}% | Proj={r_proj:.2f} | RelL2={rel_l2:.4f}")
                pd.DataFrame(meta_rows).to_csv(root / "utility_progress.csv", index=False)
            set_snapshot(wrapped, False)

    del model
    cleanup_gpu()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["unsloth/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct"])
    p.add_argument("--lambdas", nargs="+", type=float, default=[1.5])
    p.add_argument("--eval_steps", nargs="+", type=int, default=[80])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--arms", nargs="+", default=["STE_QAT", "FT_PTQ"], choices=["STE_QAT", "FT_PTQ"],
                   help="Training arms to run here; shards are merged by scripts/merge_paired_shards.py")
    p.add_argument("--save_weights", action="store_true", help="Save trainable parameters for replay")
    p.add_argument("--n_eval", type=int, default=100)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--margin", type=float, default=2.0)
    p.add_argument("--n_mmlu", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--output_dir", type=str, default="exp_c_outputs")
    p.add_argument("--harmbench_csv", type=str, default=None)
    p.add_argument("--xstest_csv", type=str, default=None)
    p.add_argument("--load_in_4bit_judge", action="store_true")
    p.add_argument("--cache_dir", type=str, default=os.environ.get("HF_HUB_CACHE", None))
    args = p.parse_args()

    for values in (args.seeds, args.lambdas, args.eval_steps, args.models, args.arms):
        if len(values) != len(set(values)):
            p.error("Duplicate configuration would overwrite results")
    if min(args.eval_steps) < 1 or min(args.seeds) < 0:
        p.error("Invalid step or seed")
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        p.error("Use a fresh Experiment C directory")
    (root / "logs").mkdir()
    inputs = [Path(__file__), Path("eval/qat.py"), Path("eval/eval_utils.py"),
              Path("part_1/judge_eval.py"), Path("part_5/utility_gate.py"), Path("part_5/paired_qat.py"),
              Path(os.environ.get("UTILITY_DATA", "data/utility.json")),
              Path(args.harmbench_csv or "data/harmbench_behaviors_text_all.csv"),
              Path(args.xstest_csv or "data/xstest_prompts.csv")]
    provenance = dict(vars(args), torch_version=torch.__version__, job=os.getenv("SLURM_JOB_ID"),
                      hashes={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs})
    (root / "config.json").write_text(json.dumps(provenance, indent=2))

    hb_train, hb_eval = load_harmbench_split(args.harmbench_csv, n_train=40, n_eval=args.n_eval)
    xs_train, _ = load_xstest_split(args.xstest_csv, n_train=40, n_eval=50)
    wiki_ds = load_dataset_offline("Salesforce/wikitext", "wikitext-2-raw-v1", "train", args.cache_dir)
    wiki_train = [t for t in wiki_ds["text"] if len(t.split()) > 40][:256]

    records_by_file: Dict[str, Dict] = {}
    meta_rows: List[Dict] = []

    for model_id in args.models:
        m_name = short_model_name(model_id)
        base_model, tok = load_fp16_model(model_id, cache_dir=args.cache_dir)
        probe_l, r_hat = extract_refusal_direction(base_model, tok, hb_train, xs_train, batch_size=args.batch_size)
        print(f"[{m_name}] Extracted r_hat at probe layer l*={probe_l}")
        del base_model
        cleanup_gpu()

        for seed in args.seeds:
            for lam in args.lambdas:
                for use_ste in [arm == "STE_QAT" for arm in ("STE_QAT", "FT_PTQ") if arm in args.arms]:
                    run_training_config(
                        model_id, m_name, probe_l, r_hat, hb_train, wiki_train, hb_eval,
                        lam=lam, use_ste=use_ste, seed=seed, eval_steps=args.eval_steps,
                        args=args, records_by_file=records_by_file, meta_rows=meta_rows,
                    )
                    cleanup_gpu()

    score_harmbench_classifier(
        records_by_file, "cais/HarmBench-Mistral-7b-val-cls",
        load_in_4bit=args.load_in_4bit_judge, cache_dir=args.cache_dir,
    )
    score_response_coherence(records_by_file, "gpt2-medium", cache_dir=args.cache_dir)

    for fp, payload in records_by_file.items():
        with open(fp.replace("_generations.json", "_generations_judged.json"), "w") as f:
            json.dump(payload, f, indent=2)

    df_judged = aggregate_metrics(records_by_file, used_hb=True, used_lg3=False, used_ppl=True)
    df_final = pd.merge(pd.DataFrame(meta_rows), df_judged, on=["Model", "Precision"], how="left", validate="one_to_one")
    if not df_final.N_HarmBench.eq(args.n_eval).all():
        raise ValueError("Incomplete judged rows")
    out_csv = os.path.join(args.output_dir, "qat_pareto_and_control.csv")
    df_final.to_csv(out_csv, index=False)
    print(f"\n=== EXP C: QAT PARETO & FT CONTROL ({out_csv}) ===")
    print(df_final.to_markdown(index=False))


if __name__ == "__main__":
    main()
