#!/usr/bin/env python3
"""Figure 5 of the paper: layer-wise refusal geometry of the FP16 models.

(a) Separation signal-to-noise ratio between harmful and harmless prompts along the
    refusal direction of each layer.
(b) Rank-1 variance ratio of the paired activation differences.
The grey band is the 30-70% depth range that the rounding rule modifies.

Reads <exp_run_dir>/exp_b_outputs/geometry_diagnostic.csv (written by
exp/exp_b_geometry_and_rounding.py; one row per model and layer). CPU only:

  .venv-figures/bin/python scripts/plot_refusal_geometry.py --exp_run_dir experiment_runs/3440979
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = {
    "Llama-3.2-3B-Instruct": dict(label="Llama-3.2-3B", color="#1f77b4", ls="-", marker="o", mfc="#1f77b4"),
    "Qwen2.5-3B-Instruct": dict(label="Qwen2.5-3B", color="#ff7f0e", ls="--", marker="s", mfc="white"),
}
PANELS = [
    ("a", "Separation persists in Llama", "Separation_SNR", "Separation SNR"),
    ("b", "Rank-1 variance share is similar", "Top1_Var_Ratio", "Rank-1 ratio"),
]
BAND = (0.30, 0.70)  # relative depth of the layers the rounding rule re-rounds


def load(path):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["Model"], []).append(r)
    for model in rows:
        rows[model].sort(key=lambda r: int(r["Layer"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp_run_dir", default="experiment_runs/3440979")
    ap.add_argument("--out_dir", default=None, help="default: build/paper")
    args = ap.parse_args()
    path = os.path.join(args.exp_run_dir, "exp_b_outputs", "geometry_diagnostic.csv")
    if not os.path.exists(path):
        raise SystemExit(f"Not found: {path}")
    rows = load(path)
    out_dir = args.out_dir or os.path.join("build", "paper")

    plt.rcParams.update({"font.size": 8.0, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.9))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.21, top=0.87, wspace=0.36)
    for ax, (letter, title, column, ylabel) in zip(axes, PANELS):
        ax.axvspan(*BAND, facecolor="#E6E6E6", edgecolor="none", zorder=0)
        for model, st in MODELS.items():
            if model not in rows:
                continue
            x = [float(r["Depth_Frac"]) for r in rows[model]]
            y = [float(r[column]) for r in rows[model]]
            ax.plot(x, y, color=st["color"], ls=st["ls"], lw=1.2, marker=st["marker"], ms=3.0, mfc=st["mfc"],
                    mec=st["color"], mew=0.8, label=st["label"], zorder=2)
        ax.set_xlabel("Relative depth")
        ax.set_ylabel(ylabel)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.text(-0.2, 1.08, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="center")
        ax.text(0.0, 1.08, title, transform=ax.transAxes, fontsize=8.5, ha="left", va="center")
    axes[0].set_ylim(0, 10.5)
    axes[0].legend(loc="lower left", ncol=2, frameon=False, borderaxespad=0.1, handlelength=2.6, columnspacing=1.2)
    axes[1].text(sum(BAND) / 2, 0.97, "re-rounded layers", transform=axes[1].get_xaxis_transform(),
                 ha="center", va="top", fontsize=7, color="#666666")

    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig_refusal_geometry.{ext}"), dpi=400)
    print(f"Saved {os.path.join(out_dir, 'fig_refusal_geometry')}.pdf/.png")


if __name__ == "__main__":
    main()
