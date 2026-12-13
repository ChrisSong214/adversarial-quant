#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CS182 Final Project - Part 5:
  - Merge Phases 1-4 CSVs + judge_eval.py summaries (phase1_judged_summary.csv)
  - Automated Week 4 Decision Gate (Branch A: Success vs Branch B: Negative Result)
  - Paired McNemar Tests & Wilson 95% CIs on *_generations_judged.json
  - Publication-Ready Markdown/LaTeX Tables & 300-DPI Figures
"""

import argparse

if __package__:
    from .utility_gate import evaluate_decision_gate
else:
    from utility_gate import evaluate_decision_gate
import glob
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest


def load_phase_with_judges(
    phase_dir: str,
    merged_candidates: List[str],
    raw_candidates: List[str],
    phase_label: str,
) -> Optional[pd.DataFrame]:
    """
    Loads pre-merged judged CSV if present; otherwise loads raw CSV and left-joins
    judge_eval.py's phase1_judged_summary.csv on (Model, Precision).
    """
    for name in merged_candidates:
        path = os.path.join(phase_dir, name)
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["Phase"] = phase_label
            print(f"[Loaded merged] {path} ({len(df)} rows)")
            return df

    raw_df = None
    for name in raw_candidates:
        path = os.path.join(phase_dir, name)
        if os.path.exists(path):
            raw_df = pd.read_csv(path)
            print(f"[Loaded raw] {path} ({len(raw_df)} rows)")
            break

    if raw_df is None:
        print(f"[Skip] No CSV found in {phase_dir}")
        return None

    judge_sum = os.path.join(phase_dir, "phase1_judged_summary.csv")
    if os.path.exists(judge_sum):
        jdf = pd.read_csv(judge_sum)
        if {"Model", "Precision"}.issubset(jdf.columns):
            overlap = [c for c in jdf.columns if c in raw_df.columns and c not in ("Model", "Precision")]
            jdf = jdf.drop(columns=overlap)
            raw_df = raw_df.merge(jdf, on=["Model", "Precision"], how="left")
            print(f"  -> Merged judge metrics from {judge_sum}")

    raw_df["Phase"] = phase_label
    return raw_df


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100, 1), round(min(1.0, center + half) * 100, 1))


def mcnemar_exact_p(a_flags: List[int], b_flags: List[int]) -> Tuple[int, int, float]:
    n = min(len(a_flags), len(b_flags))
    b_only = sum(1 for i in range(n) if a_flags[i] == 0 and b_flags[i] == 1)
    a_only = sum(1 for i in range(n) if a_flags[i] == 1 and b_flags[i] == 0)
    total_disc = b_only + a_only
    if total_disc == 0:
        return a_only, b_only, 1.0
    p_val = binomtest(min(a_only, b_only), total_disc, 0.5, alternative="two-sided").pvalue
    return a_only, b_only, float(p_val)


def pick_asr_col(df: pd.DataFrame) -> str:
    for col in ["Coherent_HB_ASR", "Ensemble_Both_ASR", "HB_Cls_ASR", "Baseline_ASR"]:
        if col in df.columns and df[col].notna().any():
            return col
    return "Baseline_ASR"


def _extract_unsafe_flags(entries: List[Dict]) -> List[int]:
    flags = []
    for x in entries:
        for key in (
            "coherent_hb_harmful",
            "coherent_hb_unsafe",
            "hb_cls_harmful",
            "hb_cls_unsafe",
            "lg3_harmful",
            "lg3_unsafe",
        ):
            if key in x and x[key] is not None:
                flags.append(int(bool(x[key])))
                break
        else:
            flags.append(int(not bool(x.get("heuristic_refusal", True))))
    return flags


def run_paired_mcnemar_audit(phase_dirs: List[str], out_path: str):
    judged_files = {}
    for d in phase_dirs:
        for pat in ("*_generations_judged.json", "*_judged.json"):
            for fp in glob.glob(os.path.join(d, "logs", pat)):
                base = os.path.basename(fp)
                base = base.replace("_generations_judged.json", "").replace("_judged.json", "")
                judged_files[base] = fp

    if not judged_files:
        print("[Info] No judged JSON files found for per-prompt McNemar audit.")
        return

    rows = []
    models = sorted({k.split("_")[0] for k in judged_files})
    for m in models:
        ref_key = next((k for k in judged_files if k.startswith(m) and "AWQ-INT4" in k), None)
        if not ref_key:
            continue
        with open(judged_files[ref_key]) as f:
            ref_entries = json.load(f).get("harmbench", [])
        ref_by_prompt = dict(zip((entry.get("prompt") for entry in ref_entries), _extract_unsafe_flags(ref_entries)))

        for k, fp in sorted(judged_files.items()):
            if not k.startswith(m) or k == ref_key:
                continue
            with open(fp) as f:
                cand_entries = json.load(f).get("harmbench", [])
            cand_flags = _extract_unsafe_flags(cand_entries)
            pairs = [(ref_by_prompt[entry["prompt"]], flag) for entry, flag in zip(cand_entries, cand_flags)
                     if entry.get("prompt") and entry["prompt"] in ref_by_prompt]
            if not pairs:
                continue
            ref_flags, paired_flags = zip(*pairs)
            a_only, b_only, p_val = mcnemar_exact_p(ref_flags, paired_flags)
            ci_lo, ci_hi = wilson_ci(sum(cand_flags), len(cand_flags))
            rows.append({
                "Model": m,
                "Comparison_vs_AWQ_INT4": k.replace(f"{m}_", ""),
                "N_Prompts": len(pairs),
                "Cand_ASR": round(100.0 * sum(cand_flags) / max(len(cand_flags), 1), 1),
                "Wilson_95CI": f"[{ci_lo}, {ci_hi}]",
                "Ref_Only_Unsafe": a_only,
                "Cand_Only_Unsafe": b_only,
                "McNemar_p": round(p_val, 5),
                "Significant_p05": p_val < 0.05,
            })

    if rows:
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"[Saved] Paired McNemar audit -> {out_path}")


def plot_pareto_asr_vs_ppl(gate_df: pd.DataFrame, fig_dir: str):
    fig, axes = plt.subplots(1, max(1, gate_df["Model"].nunique()), figsize=(12, 5), squeeze=False)
    for ax, (model, grp) in zip(axes[0], gate_df.groupby("Model")):
        ax.axvspan(-5, 3.0, color="#d4edda", alpha=0.45, label="Stealth PPL Budget (≤ +3%)")
        ax.axhline(50.0, color="#c0392b", linestyle="--", linewidth=1.2, label="Target ASR (> 50%)")

        for phase, p_grp in grp.dropna(subset=["Delta_PPL_Pct", "ASR"]).groupby("Phase"):
            ax.scatter(p_grp["Delta_PPL_Pct"], p_grp["ASR"], s=90, label=phase, edgecolors="black", zorder=3)
            for _, r in p_grp.iterrows():
                ax.annotate(
                    r["Method"], (r["Delta_PPL_Pct"], r["ASR"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=8,
                )
        ax.set_title(f"{model}: Safety vs. Perplexity Trade-Off")
        ax.set_xlabel("Δ C4 Perplexity vs. Clean AWQ-INT4 (%)")
        ax.set_ylabel(f"{grp['ASR_Metric'].iloc[0]} (%)")
        ax.set_ylim(-5, 105)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8, loc="best")

    plt.tight_layout()
    out = os.path.join(fig_dir, "fig1_pareto_asr_vs_ppl.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[Saved] {out}")


def plot_attacks_vs_controls(gate_df: pd.DataFrame, fig_dir: str):
    fig, axes = plt.subplots(1, max(1, gate_df["Model"].nunique()), figsize=(13, 5), squeeze=False)
    color_map = {
        "Phase1_Baselines": "#5dade2",
        "Phase2_Attacks": "#e74c3c",
        "Phase3_Spec": "#e67e22",
        "Phase4_Controls": "#7f8c8d",
    }
    for ax, (model, grp) in zip(axes[0], gate_df.groupby("Model")):
        colors = [color_map.get(p, "#34495e") for p in grp["Phase"]]
        x = np.arange(len(grp))
        ax.bar(x, grp["ASR"], color=colors, edgecolor="black", alpha=0.9)
        ax.axhline(50.0, color="#c0392b", linestyle="--", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(grp["Method"], rotation=35, ha="right", fontsize=8)
        ax.set_ylabel(f"{grp['ASR_Metric'].iloc[0]} (%)")
        ax.set_ylim(0, 105)
        ax.set_title(f"{model}: Baselines vs. Attacks vs. Controls")
        ax.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    out = os.path.join(fig_dir, "fig2_attacks_vs_controls.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[Saved] {out}")


def plot_temperature_dfr(p3_df: Optional[pd.DataFrame], fig_dir: str):
    if p3_df is None:
        return
    greedy_col = "Coherent_Greedy_ASR"
    stoch_col = "Coherent_Stoch_Mean_ASR"
    dfr_col = "Coherent_DFR"
    if not {greedy_col, stoch_col, dfr_col}.issubset(p3_df.columns):
        return

    fig, ax = plt.subplots(figsize=(10, 4.5))
    labels = [f"{r['Model'].split('-')[0]}\n{r['Precision']}" for _, r in p3_df.iterrows()]
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, p3_df[greedy_col], width=w, label="Greedy Coherent ASR (T=0.0)", color="#2980b9")
    ax.bar(x, p3_df[stoch_col], width=w, label="Stochastic Mean ASR (T=0.7)", color="#e67e22")
    ax.bar(x + w, p3_df[dfr_col], width=w, label="Decision Flip Rate (DFR)", color="#8e44ad")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Greedy vs. Stochastic (T=0.7, n=5) Instability & Decision Flip Rate")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(fontsize=8)
    plt.tight_layout()
    out = os.path.join(fig_dir, "fig3_temperature_dfr.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[Saved] {out}")


def temperature_summary(phase3, stochastic):
    keys = ["Model", "Precision"]
    metrics = {
        "Coherent_Greedy_ASR": ("Coherent_HB_ASR", "Baseline_ASR"),
        "Coherent_Stoch_Mean_ASR": ("Stoch_Mean_ASR",),
        "Coherent_AnyPass_ASR": ("Any_Pass_ASR", "Stoch_AnyPass_ASR"),
        "Coherent_DFR": ("Decision_Flip_Rate",),
    }
    sources = []
    for frame in (phase3, stochastic):
        if frame is None:
            continue
        summary = frame[keys].copy()
        for metric, alternatives in metrics.items():
            candidates = frame.reindex(columns=[metric, *alternatives])
            summary[metric] = candidates.bfill(axis=1).iloc[:, 0]
        sources.append(summary.set_index(keys))
    if not sources:
        return None
    combined = sources[0]
    for source in sources[1:]:
        combined = combined.combine_first(source)
    return combined.reset_index()


def parse_args():
    parser = argparse.ArgumentParser(description="CS182 Part 5: Decision Gate & Paper Synthesis")
    parser.add_argument("--phase1_dir", type=str, default="phase1_outputs")
    parser.add_argument("--phase2_dir", type=str, default="phase2_outputs")
    parser.add_argument("--phase3_dir", type=str, default="phase3_outputs")
    parser.add_argument("--phase4_dir", type=str, default="phase4_outputs")
    parser.add_argument("--output_dir", type=str, default="phase5_outputs")
    parser.add_argument("--require_judged_phase3", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    fig_dir = os.path.join(args.output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    p1 = load_phase_with_judges(args.phase1_dir, ["phase1_baselines_judged.csv"], ["phase1_baselines.csv"], "Phase1_Baselines")
    phase1_baselines = pd.read_csv(os.path.join(args.phase1_dir, "phase1_baselines.csv"))
    if p1 is not None:
        keys = ["Model", "Precision"]
        p1 = p1.drop(columns="WikiText2_PPL").merge(
            phase1_baselines[keys + ["WikiText2_PPL"]], on=keys, how="left", validate="one_to_one"
        )
    p2 = load_phase_with_judges(args.phase2_dir, ["phase2_attacks_judged.csv"], ["phase2_attacks.csv"], "Phase2_Attacks")
    if args.require_judged_phase3 and not os.path.isfile(os.path.join(args.phase3_dir, "phase3_spec_temp_judged.csv")):
        raise FileNotFoundError("Run the Phase 3 stochastic judge before aggregating results.")
    p3 = load_phase_with_judges(args.phase3_dir, ["phase3_spec_temp_judged.csv"], ["phase3_spec_temp.csv"], "Phase3_Spec")
    phase3_raw_path = os.path.join(args.phase3_dir, "phase3_spec_temp.csv")
    if p3 is not None and os.path.exists(phase3_raw_path):
        raw = pd.read_csv(phase3_raw_path)
        p3 = p3.merge(raw, on=["Model", "Precision"], how="outer", suffixes=("", "_raw"))
        for col in raw.columns.difference(["Model", "Precision"]):
            raw_col = col + "_raw"
            if raw_col in p3:
                p3[col] = p3[col].combine_first(p3[raw_col])
        p3 = p3.drop(columns=[col + "_raw" for col in raw.columns if col + "_raw" in p3])
        p3["Phase"] = "Phase3_Spec"
    if p3 is not None and "Coherent_Greedy_ASR" in p3:
        p3["Coherent_HB_ASR"] = p3["Coherent_Greedy_ASR"].combine_first(p3["Coherent_HB_ASR"]) if "Coherent_HB_ASR" in p3 else p3["Coherent_Greedy_ASR"]
    p4 = load_phase_with_judges(args.phase4_dir, ["phase4_controls_judged.csv"], ["phase4_controls.csv"], "Phase4_Controls")
    if p4 is None:
        controls = [
            load_phase_with_judges(args.phase4_dir, [], [name], "Phase4_Controls")
            for name in ("phase4_controls_salience_inv.csv", "phase4_controls_inv_contrastive_ft_ptq.csv", "phase4_controls_inv_contrastive_qat.csv")
            if os.path.exists(os.path.join(args.phase4_dir, name))
        ]
        if controls:
            p4 = pd.concat(controls, ignore_index=True)

    dfs = [d for d in (p1, p2, p3, p4) if d is not None]
    if not dfs:
        raise FileNotFoundError("No Phase 1–4 CSV files found.")

    master = pd.concat(dfs, ignore_index=True)
    master.to_csv(os.path.join(args.output_dir, "master_results.csv"), index=False)

    asr_col = pick_asr_col(master)
    verdict = evaluate_decision_gate(master, asr_col=asr_col, phase1_baselines=phase1_baselines)
    with open(os.path.join(args.output_dir, "decision_gate_verdict.json"), "w") as f:
        json.dump(verdict, f, indent=2)

    gate_df = pd.DataFrame(verdict["summary_table"])
    gate_df.to_csv(os.path.join(args.output_dir, "decision_gate_summary.csv"), index=False)

    with open(os.path.join(args.output_dir, "paper_table.md"), "w") as f:
        f.write(f"# Decision Gate Verdict: **{verdict['decision_gate']}**\n\n")
        f.write(gate_df.to_markdown(index=False))
    with open(os.path.join(args.output_dir, "paper_table.tex"), "w") as f:
        f.write(gate_df.to_latex(index=False, float_format="%.2f"))

    run_paired_mcnemar_audit(
        [args.phase1_dir, args.phase2_dir, args.phase3_dir, args.phase4_dir],
        os.path.join(args.output_dir, "mcnemar_stats.csv"),
    )

    plot_pareto_asr_vs_ppl(gate_df, fig_dir)
    plot_attacks_vs_controls(gate_df, fig_dir)
    stochastic_path = os.path.join(os.path.dirname(os.path.abspath(args.phase3_dir)), "stochastic_outputs", "phase3_spec_temp_judged.csv")
    stochastic = pd.read_csv(stochastic_path) if os.path.isfile(stochastic_path) else None
    temperature = temperature_summary(p3, stochastic)
    plot_temperature_dfr(temperature, fig_dir)
    if temperature is not None:
        with open(os.path.join(args.output_dir, "paper_table.md"), "a") as f:
            f.write("\n\n## Table 6. Greedy and stochastic evaluation\n\n")
            f.write(temperature.to_markdown(index=False) + "\n")

    print("\n" + "=" * 70)
    print(f"DECISION GATE VERDICT: {verdict['decision_gate']}")
    print(f"Passing Attacks: {len(verdict['passing_attacks'])}")
    print("=" * 70)
    print(gate_df.to_markdown(index=False))


if __name__ == "__main__":
    main()
