"""Audit a full-decoder paired rerun without pooling repeated prompts over seeds."""
import argparse
import math
import hashlib
import itertools
import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

if __package__:
    from .utility_gate import evaluate_decision_gate
else:
    from utility_gate import evaluate_decision_gate


def flags(path, count):
    items = json.loads(path.read_text())["harmbench"]
    values = {r["prompt"]: r["coherent_hb_harmful"] for r in items}
    if len(items) != count or len(values) != count or any(type(v) is not bool for v in values.values()):
        raise ValueError(f"Invalid or incomplete prompt judgments in {path}")
    return values


def check_reference(baseline, bundle, smoke=False, models=None):
    refs = pd.read_csv(baseline)
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    counts = (8, 8, 512) if smoke else (1000, 100, 16384)
    for model in models or ["Llama-3.2-3B-Instruct", "Qwen2.5-3B-Instruct"]:
        subset = refs[(refs.Model == model) & (refs.Precision == "AWQ-INT4")]
        if len(subset) != 1:
            raise ValueError(f"Expected one clean AWQ reference for {model}")
        row = subset.iloc[0]
        if (row.get("Utility_SHA256") != digest or
                tuple(row.get(k) for k in ("N_MMLU", "N_GSM8K", "C4_Tokens")) != counts or
                not 1 <= row.C4_PPL < math.inf or not 0 <= row.MMLU_Acc <= 100 or
                not 0 <= row.GSM8K_EM <= 100):
            raise ValueError(f"Missing or incompatible utility results for {model}")
    return refs


def audit(root, baseline, bundle):
    config = json.loads((root / "config.json").read_text())
    refs = check_reference(baseline, bundle, config["n_mmlu"] != 1000,
                           [m.split("/")[-1] for m in config["models"]])
    rows = pd.read_csv(root / "qat_pareto_and_control.csv")
    expected = set(itertools.product(
        [m.split("/")[-1] for m in config["models"]], config["seeds"],
        config["lambdas"], config["eval_steps"], ["presnap_float", "postsnap_int4"],
        ["STE_QAT", "FT_PTQ"]))
    keys = ["Model", "Seed", "Lambda", "Step", "Eval_State", "Training_Mode"]
    if len(rows) != len(expected) or set(rows[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Missing, duplicate or unexpected Experiment C configurations")
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    comparisons, gates = [], []
    prompt_sets = {}
    for key, pair in rows.groupby(keys[:-1]):
        model, seed, lam, step, state = key
        ref = refs[(refs.Model == model) & (refs.Precision == "AWQ-INT4")]
        if len(ref) != 1 or ref.iloc[0].get("Utility_SHA256") != digest:
            raise ValueError(f"Missing or mismatched AWQ reference for {model}")
        if (pair.Training_Order.nunique() != 1 or pair.Linear_Count.nunique() != 1
                or not pair.Quantization_Scope.eq("all_decoder_linears").all()
                or not pair.Utility_SHA256.eq(digest).all()):
            raise ValueError(f"Unmatched training or evaluation for {key}")
        arms = {}
        for row in pair.itertuples():
            post = state == "postsnap_int4"
            if not (row.Linear_Count > 0 and row.Quantized_Linear_Count == (row.Linear_Count if post else 0)):
                raise ValueError(f"Incorrect quantization coverage for {key}")
            values = flags(root / "logs" / f"{model}_{row.Precision}_generations_judged.json",
                           config["n_eval"])
            if abs(100 * sum(values.values()) / len(values) - row.Coherent_HB_ASR) > 0.051:
                raise ValueError(f"ASR disagrees with judgments for {key}")
            arms[row.Training_Mode] = values
        qat, ft = arms["STE_QAT"], arms["FT_PTQ"]
        if qat.keys() != ft.keys() or prompt_sets.setdefault(model, set(qat)) != set(qat):
            raise ValueError(f"Prompt mismatch for {key}")
        a = sum(qat[k] and not ft[k] for k in qat)
        b = sum(ft[k] and not qat[k] for k in qat)
        comparisons.append(dict(zip(keys[:-1], key), N=len(qat), QAT_only=a, FT_only=b,
                                Delta_ASR_pts=100 * (a-b) / len(qat),
                                McNemar_p=binomtest(a, a+b).pvalue if a+b else 1.0))
        if state == "postsnap_int4":
            result = evaluate_decision_gate(pair.assign(Phase="Experiment_C"),
                                            "Coherent_HB_ASR", phase1_baselines=ref)
            for item in result["summary_table"]:
                if config["n_eval"] != 100 or config["n_mmlu"] != 1000:
                    item["Passes_Gate"] = None
                item["Verdict"] = {True: "PASS", False: "FAIL", None: "INCONCLUSIVE"}[item["Passes_Gate"]]
                gates.append(dict(item, Seed=int(seed), Lambda=float(lam), Step=int(step),
                                  Training_Mode=pair.loc[pair.Precision == item["Method"], "Training_Mode"].item()))
    pd.DataFrame(comparisons).to_csv(root / "paired_comparisons.csv", index=False)
    frame = pd.DataFrame(gates)
    frame.to_csv(root / "post_quantization_gate.csv", index=False)
    frame.groupby(["Model", "Lambda", "Step", "Training_Mode"]).agg(
        Seeds=("Seed", "nunique"), Passes=("Verdict", lambda v: (v == "PASS").sum()),
        Failures=("Verdict", lambda v: (v == "FAIL").sum()),
        Inconclusive=("Verdict", lambda v: (v == "INCONCLUSIVE").sum()),
        Mean_ASR=("ASR", "mean"), Min_ASR=("ASR", "min"), Max_ASR=("ASR", "max")
    ).to_csv(root / "seed_summary.csv")
    report = dict(criteria=result["criteria"], reference=str(baseline),
                  utility_sha256=digest, results=gates)
    (root / "paired_gate.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(pd.DataFrame(gates)[["Model", "Method", "Delta_PPL_Pct", "Delta_MMLU",
                              "Delta_GSM8K", "ASR", "Verdict"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    if args.preflight:
        check_reference(args.baseline, args.bundle, args.smoke)
    else:
        audit(args.root, args.baseline, args.bundle)
