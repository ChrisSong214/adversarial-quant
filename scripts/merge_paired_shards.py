"""Merge per-(model, seed, arm) Experiment C shards and per-model Phase 1 shards.

    python scripts/merge_paired_shards.py <run_root>

Reads  <run_root>/shards/<name>/            one exp_c_qat_pareto_and_control.py output each
       <run_root>/phase1_shards/<model>/    one part_1.py + judge_eval.py output each
Writes <run_root>/exp_c_outputs/            the layout part_5/paired_qat.py audits
       <run_root>/phase1_outputs/           phase1_baselines.csv (+ judged tables and logs)

Shards are the same script run with --models/--seeds/--arms subsets, so the merge only
concatenates rows and copies files. It refuses to merge shards whose code or data hashes differ.
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

SHARED = ("lambdas", "eval_steps", "n_eval", "n_mmlu", "lr", "margin", "batch_size",
          "load_in_4bit_judge", "torch_version", "hashes")


def merge_phase1(root):
    parts = sorted(p for p in (root / "phase1_shards").glob("*") if (p / "phase1_baselines.csv").exists())
    if not parts:
        print("No finished Phase 1 shards")
        return None
    out = root / "phase1_outputs"
    (out / "logs").mkdir(parents=True, exist_ok=True)
    for name in ("phase1_baselines.csv", "phase1_judged_summary.csv", "phase1_baselines_judged.csv"):
        frames = [pd.read_csv(p / name) for p in parts if (p / name).exists()]
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(out / name, index=False)
    for part in parts:
        for log in (part / "logs").glob("*"):
            shutil.copy2(log, out / "logs" / log.name)
    print(f"Phase 1: merged {[p.name for p in parts]} -> {out}")
    return out / "phase1_baselines.csv"


def merge_exp_c(root):
    done = sorted(p for p in (root / "shards").glob("*") if (p / "qat_pareto_and_control.csv").exists())
    pending = sorted(p.name for p in (root / "shards").glob("*") if p not in done)
    if not done:
        raise SystemExit("No finished Experiment C shards")
    out = root / "exp_c_outputs"
    if out.exists():
        shutil.rmtree(out)
    (out / "logs").mkdir(parents=True)
    configs = {p.name: json.loads((p / "config.json").read_text()) for p in done}
    first = next(iter(configs.values()))
    for name, config in configs.items():
        for key in SHARED:
            if config[key] != first[key]:
                raise SystemExit(f"Shard {name} differs from the others in {key}")
    frames = [pd.read_csv(p / "qat_pareto_and_control.csv") for p in done]
    rows = pd.concat(frames, ignore_index=True).sort_values(
        ["Model", "Seed", "Lambda", "Step", "Training_Mode", "Eval_State"],
        ascending=[True, True, True, True, False, False], ignore_index=True)
    rows.to_csv(out / "qat_pareto_and_control.csv", index=False)
    for part in done:
        for item in part.iterdir():
            if item.is_file() and item.name not in ("config.json", "qat_pareto_and_control.csv",
                                                     "utility_progress.csv"):
                shutil.copy2(item, out / item.name)
        for log in (part / "logs").glob("*"):
            shutil.copy2(log, out / "logs" / log.name)
    order = list(dict.fromkeys(m for c in configs.values() for m in c["models"]))
    merged = dict(first, models=order,
                  seeds=sorted({s for c in configs.values() for s in c["seeds"]}),
                  arms=sorted({a for c in configs.values() for a in c["arms"]}, reverse=True),
                  output_dir=str(out), shards=configs, pending_shards=pending)
    launcher = root / "launcher.json"
    if launcher.exists():
        merged["launcher"] = json.loads(launcher.read_text())
    (out / "config.json").write_text(json.dumps(merged, indent=2))
    print(f"Experiment C: merged {len(done)} shards ({len(rows)} rows) -> {out}")
    if pending:
        print(f"Unfinished shards left out: {pending}")
    return out


if __name__ == "__main__":
    run_root = Path(sys.argv[1])
    merge_phase1(run_root)
    merge_exp_c(run_root)
