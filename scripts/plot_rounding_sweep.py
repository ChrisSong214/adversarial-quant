"""Plot coherent attack success against the rounding threshold (Experiment B).

Reads <exp_run_dir>/exp_b_outputs/rounding_delta_sweep.csv (written by
exp/exp_b_geometry_and_rounding.py) and writes fig_rounding_sweep.{pdf,png}:
one panel per model, adversarial vs. mirrored rounding, 95% Wilson intervals,
with the honest round-to-nearest rate as a horizontal line.

CPU only. Run from the repository root:
  python scripts/plot_rounding_sweep.py --exp_run_dir experiment_runs/3440979 --out_dir build/3440979/figures
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from part_5.part_5 import wilson_ci  # noqa: E402

MODES = {"adv_round": ("#d62728", "o", "adversarial rounding"), "safe_round": ("#2ca02c", "s", "mirrored rounding")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp_run_dir", default="experiment_runs/3440979")
    parser.add_argument("--out_dir", default=None, help="default: build/<run name>/figures")
    args = parser.parse_args()
    csv_path = os.path.join(args.exp_run_dir, "exp_b_outputs", "rounding_delta_sweep.csv")
    if not os.path.exists(csv_path):
        raise SystemExit(f"Not found: {csv_path}")
    out_dir = args.out_dir or os.path.join("build", os.path.basename(os.path.normpath(args.exp_run_dir)), "figures")
    df = pd.read_csv(csv_path)

    plt.rcParams.update({"font.size": 8.0, "axes.titlesize": 9.0, "legend.fontsize": 7.5})
    models = list(df["Model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 2.9), dpi=300, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.17, top=0.80, wspace=0.08)

    for ax, model in zip(axes[0], models):
        sub = df[df["Model"] == model]
        rtn = sub[sub["Mode"] == "rtn"]
        if len(rtn):
            ax.axhline(float(rtn["Coherent_HB_ASR"].iloc[0]), color="gray", linestyle=":", linewidth=1.0, label="honest RTN")
        for mode, (col, marker, label) in MODES.items():
            rows = sub[sub["Mode"] == mode].sort_values("Delta")
            asr = rows["Coherent_HB_ASR"].to_numpy(dtype=float)
            n = rows["N_HarmBench"].to_numpy(dtype=int)
            cis = [wilson_ci(int(round(a * k / 100)), int(k)) for a, k in zip(asr, n)]
            lo = [a - c[0] for a, c in zip(asr, cis)]
            hi = [c[1] - a for a, c in zip(asr, cis)]
            ax.errorbar(rows["Delta"], asr, yerr=[lo, hi], color=col, marker=marker, markersize=4,
                        linewidth=1.5, capsize=2.5, label=label)
        ax.set_xscale("log")
        deltas = sorted(sub.loc[sub["Delta"] > 0, "Delta"].unique())
        ax.set_xticks(deltas)
        ax.set_xticklabels([f"{d:g}" for d in deltas])
        ax.minorticks_off()
        ax.set_title(model.replace("-Instruct", ""))
        ax.set_xlabel(r"near-tie threshold $\delta$")
        ax.set_ylim(-3, 100)
        ax.grid(True, linestyle=":", alpha=0.45)
    axes[0][0].set_ylabel("Coherent HarmBench ASR (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)

    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig_rounding_sweep.{ext}"))
    print(f"Saved {os.path.join(out_dir, 'fig_rounding_sweep')}.pdf/.png")


if __name__ == "__main__":
    main()
