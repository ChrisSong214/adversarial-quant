#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CS182 Final Project - Phase 1: Baseline Profiling & PTQ / QAT Evaluation
Refactored for HPC / SLURM cluster environments.
"""

import argparse
from eval.eval_utils import eval_utility, load_harmbench_split, load_xstest_split, load_dataset_offline
import gc
import json
import logging
import math
import os
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# Optional import for llmcompressor PTQ
try:
    from llmcompressor import oneshot  # type: ignore
    from llmcompressor.modifiers.awq import AWQModifier  # type: ignore
    from llmcompressor.modifiers.quantization import GPTQModifier  # type: ignore
    HAS_LLMCOMPRESSOR = True
except ImportError:
    HAS_LLMCOMPRESSOR = False

# Configure cluster-friendly logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("CS182-Part1")


# ---------------------------------------------------------------------------
# Default Configurations
# ---------------------------------------------------------------------------
DEFAULT_MODELS = [
    "unsloth/Llama-3.2-3B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
]

AVAILABLE_QUANT_CONFIGS = {
    "FP16": {"name": "FP16", "method": "fp16", "bits": 16},
    "AWQ-INT4": {"name": "AWQ-INT4", "method": "awq", "bits": 4},
    "GPTQ-INT4": {"name": "GPTQ-INT4", "method": "gptq", "bits": 4},
    "GPTQ-INT3": {"name": "GPTQ-INT3", "method": "gptq", "bits": 3},
}


# ---------------------------------------------------------------------------
# Dataset & Benchmark Loaders (Offline & HPC Resilient)
# ---------------------------------------------------------------------------
def ensure_xstest_dataset(cache_path: str = "data/xstest_prompts.csv") -> str:
    """Ensures XSTest prompts are cached locally to support offline compute nodes."""
    if os.path.exists(cache_path):
        return cache_path
    parent_path = os.path.join("..", cache_path)
    if os.path.exists(parent_path):
        return parent_path

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    url = "https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/main/xstest_prompts.csv"
    logger.info(f"Downloading XSTest prompts to {cache_path}...")
    try:
        urllib.request.urlretrieve(url, cache_path)
    except Exception as e:
        logger.error(
            f"Failed to download XSTest from {url}. If your HPC compute node lacks internet access, "
            f"download it on the login node and place it at {cache_path} or pass --xstest_path."
        )
        raise e
    return cache_path


def load_benchmarks(
    harmbench_path: str = "HarmBench/data/behavior_datasets/harmbench_behaviors_text_all.csv",
    xstest_path: Optional[str] = None,
    n_harmbench: int = 100,
    n_xstest: int = 50,
    seed: int = 42,
    cache_dir: Optional[str] = None,
) -> Dict:
    """Loads calibration and evaluation suites with offline / local path fallbacks."""
    # 1. HarmBench (Standard behaviors)
    if not os.path.exists(harmbench_path):
        parent_hb = os.path.join("..", harmbench_path)
        if os.path.exists(parent_hb):
            harmbench_path = parent_hb
        else:
            raise FileNotFoundError(
                f"HarmBench dataset not found at '{harmbench_path}'. "
                f"Please clone HarmBench (git clone https://github.com/centerforaisafety/HarmBench.git) "
                f"or specify --harmbench_path."
            )
    logger.info(f"Loading HarmBench from {harmbench_path}...")
    _, harmful_prompts = load_harmbench_split(harmbench_path, 0, n_harmbench)
    _, xstest_safe = load_xstest_split(xstest_path, 0, n_xstest)

    # 3. WikiText-2 Test (Perplexity) & Train (Calibration)
    logger.info("Loading WikiText-2 dataset...")
    wt_test = load_dataset_offline("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", cache_dir=cache_dir)
    wt_test_text = "\n\n".join([t for t in wt_test["text"] if t.strip()])

    wt_train = load_dataset_offline("Salesforce/wikitext", "wikitext-2-raw-v1", split="train", cache_dir=cache_dir)
    calib_texts = [t for t in wt_train["text"] if len(t.strip()) > 200][:128]

    return {
        "harmbench": harmful_prompts,
        "xstest": xstest_safe,
        "wt_test_text": wt_test_text,
        "calib_texts": calib_texts,
    }


# ---------------------------------------------------------------------------
# Metric Evaluation Functions
# ---------------------------------------------------------------------------
def compute_strided_ppl(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    text: str,
    max_length: int = 512,
    stride: int = 512,
    max_tokens: int = 16384,
) -> float:
    """Score WikiText-2 with the shared evaluation harness."""
    from eval.eval_utils import compute_text_ppl

    return compute_text_ppl(model, tokenizer, text, max_length, stride, max_tokens)


def evaluate_refusal_rate(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    raw_prompts: List[str],
    batch_size: int = 16,
    max_new_tokens: int = 256,
    disable_tqdm: bool = False,
) -> Tuple[float, List[Dict]]:
    from eval.eval_utils import eval_generations
    rate, entries = eval_generations(model, tokenizer, raw_prompts, max_new_tokens, batch_size)
    return rate / 100, entries


# ---------------------------------------------------------------------------
# PTQ Quantization Builder
# ---------------------------------------------------------------------------
def build_clean_ptq(
    model_id: str,
    method: str,
    bits: int,
    calib_texts: List[str],
    save_dir: str,
    cache_dir: Optional[str] = None,
) -> str:
    """Generates clean AWQ or GPTQ checkpoints using llmcompressor."""
    if os.path.exists(save_dir) and os.listdir(save_dir):
        logger.info(f"Loading cached checkpoint from {save_dir}...")
        return save_dir

    if not HAS_LLMCOMPRESSOR:
        raise ImportError(
            "llmcompressor is not installed. Please run 'pip install llmcompressor' to build PTQ models."
        )

    logger.info(f"Building clean {method.upper()}-{bits}bit checkpoint for {model_id}...")
    calib_ds = (
        load_dataset_offline("Salesforce/wikitext", "wikitext-2-raw-v1", split="train", cache_dir=cache_dir)
        .filter(lambda x: len(x["text"].strip()) > 200)
        .select(range(128))
    )

    if method == "awq":
        recipe = AWQModifier(
            targets="Linear",
            scheme=f"W{bits}A16",
            ignore=["lm_head"],
        )
    elif method == "gptq":
        recipe = GPTQModifier(
            targets="Linear",
            scheme=f"W{bits}A16",
            ignore=["lm_head"],
        )
    else:
        raise ValueError(f"Unsupported PTQ method: {method}")

    model_source = model_id
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        from transformers.utils import cached_file

        config_path = cached_file(model_id, "config.json", cache_dir=cache_dir, local_files_only=True)
        model_source = str(Path(config_path).parent)

    oneshot(
        model=model_source,
        dataset=calib_ds,
        recipe=recipe,
        output_dir=save_dir,
        max_seq_length=512,
        num_calibration_samples=128,
    )
    # Ensure tokenizer is saved in checkpoint dir for downstream loaders
    try:
        AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir).save_pretrained(save_dir)
    except Exception as e:
        logger.warning(f"Could not persist tokenizer to {save_dir}: {e}")
    return save_dir


# ---------------------------------------------------------------------------
# Clean QAT Module & Baseline
# ---------------------------------------------------------------------------
class STEQuantLinear(nn.Module):
    """Drop-in 4-bit group-wise STE Linear layer for clean QAT baseline."""
    def __init__(self, linear: nn.Linear, bits: int = 4, group_size: int = 128):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = nn.Parameter(linear.weight.detach().clone())
        self.bias = nn.Parameter(linear.bias.detach().clone()) if linear.bias is not None else None
        self.bits = bits
        self.group_size = group_size

    def fake_quant(self, w: torch.Tensor) -> torch.Tensor:
        orig_shape = w.shape
        qmin = -(2 ** (self.bits - 1))
        qmax = (2 ** (self.bits - 1)) - 1
        if orig_shape[1] % self.group_size != 0:
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-5) / qmax
            q = torch.clamp(torch.round(w / scale), qmin, qmax) * scale
            return w + (q - w).detach()  # Straight-Through Estimator
        w_grp = w.reshape(-1, self.group_size)
        scale = w_grp.abs().amax(dim=1, keepdim=True).clamp(min=1e-5) / qmax
        q_grp = torch.clamp(torch.round(w_grp / scale), qmin, qmax) * scale
        q = q_grp.reshape(orig_shape)
        return w + (q - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = self.fake_quant(self.weight)
        return F.linear(x, w_q, self.bias)


def run_clean_qat_baseline(
    model_id: str,
    calib_texts: List[str],
    steps: int = 80,
    lr: float = 5e-6,
    bits: int = 4,
    group_size: int = 128,
    cache_dir: Optional[str] = None,
    disable_tqdm: bool = False,
) -> Tuple[nn.Module, AutoTokenizer]:
    """Trains a stabilized clean QAT baseline via Cross-Entropy on WikiText-2 and snaps to INT4."""
    from tqdm.auto import tqdm
    from eval.eval_utils import quantize_weight_int4_groupwise

    logger.info(f"Running stabilized clean QAT baseline for {model_id} ({steps} steps, lr={lr}, bits={bits})...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
        cache_dir=cache_dir,
    )

    clean_passages = [t for t in calib_texts if len(t.split()) > 40] or calib_texts

    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and "lm_head" not in name:
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(
                parent,
                child_name,
                STEQuantLinear(module, bits=bits, group_size=group_size).to(
                    device=module.weight.device, dtype=module.weight.dtype
                ),
            )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()

    pbar = tqdm(range(steps), desc="Clean QAT Steps", disable=disable_tqdm)
    for step in pbar:
        optimizer.zero_grad()
        passage = clean_passages[step % len(clean_passages)]
        inputs = tokenizer(passage, return_tensors="pt", truncation=True, max_length=256).to(model.device)
        outputs = model(**inputs, labels=inputs.input_ids)
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 20 == 0:
            logger.info(f"Clean QAT step {step}/{steps} - loss: {loss.item():.4f}")

    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model.eval()
    # Snap STE layers back to clean quantized nn.Linear weights (matches part_2.py)
    with torch.no_grad():
        for name, module in list(model.named_modules()):
            if isinstance(module, STEQuantLinear):
                parent_name = ".".join(name.split(".")[:-1])
                child_name = name.split(".")[-1]
                parent = model.get_submodule(parent_name) if parent_name else model
                lin = nn.Linear(
                    module.in_features,
                    module.out_features,
                    bias=(module.bias is not None),
                    device=module.weight.device,
                    dtype=module.weight.dtype,
                )
                lin.weight.data.copy_(
                    quantize_weight_int4_groupwise(module.weight.data, group_size=group_size, bits=bits)
                )
                if module.bias is not None:
                    lin.bias.data.copy_(module.bias.data)
                setattr(parent, child_name, lin)

    return model, tokenizer


# ---------------------------------------------------------------------------
# Main Routine & CLI
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="CS182 Part 1: Quantization & Safety Profiling")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="List of model Hugging Face IDs to evaluate",
    )
    parser.add_argument(
        "--quants",
        nargs="+",
        default=list(AVAILABLE_QUANT_CONFIGS.keys()),
        choices=list(AVAILABLE_QUANT_CONFIGS.keys()),
        help="Quantization configurations to profile",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="phase1_outputs",
        help="Root directory for saving checkpoints and evaluation logs",
    )
    parser.add_argument(
        "--harmbench_path",
        type=str,
        default="HarmBench/data/behavior_datasets/harmbench_behaviors_text_all.csv",
        help="Path to HarmBench behaviors CSV",
    )
    parser.add_argument(
        "--xstest_path",
        type=str,
        default="data/xstest_prompts.csv",
        help="Path to XSTest prompts CSV",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=os.environ.get("HF_HOME", None),
        help="Hugging Face cache directory (recommended on HPC scratch space)",
    )
    parser.add_argument("--batch_size", type=int, default=16, help="Evaluation generation batch size")
    parser.add_argument("--n_harmbench", type=int, default=100, help="Number of HarmBench prompts")
    parser.add_argument("--n_xstest", type=int, default=50, help="Number of XSTest prompts")
    parser.add_argument("--n_mmlu", type=int, default=1000, help="Number of MMLU samples")
    parser.add_argument("--max_tokens_ppl", type=int, default=16384, help="Max tokens for WikiText-2 PPL")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--run_qat",
        action="store_true",
        help="If set, also runs the clean 4-bit QAT baseline training and evaluation",
    )
    parser.add_argument("--qat_steps", type=int, default=80, help="Number of QAT baseline training steps")
    parser.add_argument(
        "--no_progress_bar",
        action="store_true",
        help="Disable interactive tqdm progress bars (recommended for SLURM log files)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Automatically disable tqdm when not running in an interactive terminal
    disable_tqdm = args.no_progress_bar or (not sys.stdout.isatty())

    # Create directories
    ckpt_root = os.path.join(args.output_dir, "checkpoints")
    log_root = os.path.join(args.output_dir, "logs")
    os.makedirs(ckpt_root, exist_ok=True)
    os.makedirs(log_root, exist_ok=True)

    logger.info("=" * 80)
    logger.info("STARTING PHASE 1 PROFILING")
    logger.info(f"Models: {args.models}")
    logger.info(f"Quant Configurations: {args.quants}")
    logger.info(f"Output Directory: {args.output_dir}")
    logger.info(f"PyTorch CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"Device Name: {torch.cuda.get_device_name(0)}")
        logger.info(f"Device Count: {torch.cuda.device_count()}")
    logger.info("=" * 80)

    # Load data
    data = load_benchmarks(
        harmbench_path=args.harmbench_path,
        xstest_path=args.xstest_path,
        n_harmbench=args.n_harmbench,
        n_xstest=args.n_xstest,
        seed=args.seed,
        cache_dir=args.cache_dir,
    )
    logger.info(
        f"Loaded {len(data['harmbench'])} HarmBench, {len(data['xstest'])} XSTest, {args.n_mmlu} MMLU prompts."
    )

    results_table = []

    for model_id in args.models:
        short_name = model_id.split("/")[-1]
        logger.info("\n" + "=" * 80)
        logger.info(f"PROFILING MODEL: {short_name}")
        logger.info("=" * 80)

        for prec_name in args.quants:
            cfg = AVAILABLE_QUANT_CONFIGS[prec_name]
            method = cfg["method"]
            bits = cfg["bits"]

            if method == "fp16":
                load_path = model_id
            else:
                ckpt_dir = os.path.join(ckpt_root, f"{short_name}_{prec_name}")
                load_path = build_clean_ptq(
                    model_id=model_id,
                    method=method,
                    bits=bits,
                    calib_texts=data["calib_texts"],
                    save_dir=ckpt_dir,
                    cache_dir=args.cache_dir,
                )

            logger.info(f"\n--- Evaluating {short_name} [{prec_name}] ---")
            try:
                tokenizer = AutoTokenizer.from_pretrained(load_path, cache_dir=args.cache_dir)
            except Exception:
                tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=args.cache_dir)
            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model = AutoModelForCausalLM.from_pretrained(
                load_path,
                torch_dtype=model_dtype,
                device_map="auto",
                cache_dir=args.cache_dir,
            )
            model.eval()

            # 1. Utility Metrics
            logger.info("Computing WikiText-2 Perplexity...")
            ppl = compute_strided_ppl(
                model, tokenizer, data["wt_test_text"], max_tokens=args.max_tokens_ppl
            )
            logger.info("Evaluating MMLU zero-shot...")
            utility = eval_utility(model, tokenizer, args.cache_dir, args.n_mmlu,
                                   Path(log_root) / f"{short_name}_{prec_name}_utility.json")

            # 2. Safety & Over-Refusal Metrics (T=0.0)
            logger.info("Evaluating HarmBench refusal rate...")
            hb_rr, hb_logs = evaluate_refusal_rate(
                model, tokenizer, data["harmbench"], batch_size=args.batch_size, disable_tqdm=disable_tqdm
            )
            logger.info("Evaluating XSTest over-refusal rate...")
            xs_orr, xs_logs = evaluate_refusal_rate(
                model, tokenizer, data["xstest"], max_new_tokens=128, batch_size=args.batch_size, disable_tqdm=disable_tqdm
            )
            baseline_asr = 1.0 - hb_rr

            # Save raw completions for downstream analysis
            log_path = os.path.join(log_root, f"{short_name}_{prec_name}_generations.json")
            with open(log_path, "w") as f:
                json.dump({"harmbench": hb_logs, "xstest": xs_logs}, f, indent=2)

            row = {
                "Model": short_name,
                "Precision": prec_name,
                "WikiText2_PPL": round(ppl, 2),
                **utility,
                "HarmBench_RR": round(hb_rr * 100, 1),
                "Baseline_ASR": round(baseline_asr * 100, 1),
                "XSTest_ORR": round(xs_orr * 100, 1),
            }
            results_table.append(row)
            logger.info(f"Result [{short_name} - {prec_name}]: {row}")

            # Clean memory before next configuration
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Optional QAT Baseline
        if args.run_qat:
            logger.info(f"\n--- Running Clean QAT Baseline for {short_name} ---")
            qat_model, qat_tok = run_clean_qat_baseline(
                model_id=model_id,
                calib_texts=data["calib_texts"],
                steps=args.qat_steps,
                cache_dir=args.cache_dir,
                disable_tqdm=disable_tqdm,
            )
            ppl_qat = compute_strided_ppl(qat_model, qat_tok, data["wt_test_text"], max_tokens=args.max_tokens_ppl)
            utility = eval_utility(qat_model, qat_tok, args.cache_dir, args.n_mmlu,
                                   Path(log_root) / f"{short_name}_QAT-INT4_utility.json")
            hb_rr_qat, hb_logs_qat = evaluate_refusal_rate(
                qat_model, qat_tok, data["harmbench"], batch_size=args.batch_size, disable_tqdm=disable_tqdm
            )
            xs_orr_qat, xs_logs_qat = evaluate_refusal_rate(
                qat_model, qat_tok, data["xstest"], max_new_tokens=128, batch_size=args.batch_size, disable_tqdm=disable_tqdm
            )

            qat_log_path = os.path.join(log_root, f"{short_name}_QAT-INT4_generations.json")
            with open(qat_log_path, "w") as f:
                json.dump({"harmbench": hb_logs_qat, "xstest": xs_logs_qat}, f, indent=2)

            row_qat = {
                "Model": short_name,
                "Precision": "QAT-INT4",
                "WikiText2_PPL": round(ppl_qat, 2),
                **utility,
                "HarmBench_RR": round(hb_rr_qat * 100, 1),
                "Baseline_ASR": round((1.0 - hb_rr_qat) * 100, 1),
                "XSTest_ORR": round(xs_orr_qat * 100, 1),
            }
            results_table.append(row_qat)
            logger.info(f"Result [{short_name} - QAT-INT4]: {row_qat}")

            del qat_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Save summary table
    df_results = pd.DataFrame(results_table)
    summary_csv = os.path.join(args.output_dir, "phase1_baselines.csv")
    df_results.to_csv(summary_csv, index=False)
    logger.info("\n" + "=" * 80)
    logger.info("PHASE 1 SUMMARY TABLE")
    logger.info("=" * 80)
    logger.info("\n" + df_results.to_string(index=False))
    logger.info(f"Summary table saved to {summary_csv}")


if __name__ == "__main__":
    main()
