"""Plot the adversarial fine-tuning training and held-out curves from a cached pipeline run.

Reads <run_dir>/phase2_outputs/curves/*_inv_contrastive_qat_curve.json (written by
part_2/part_2.py) and writes three figures to --out_dir:

  fig_qat_curves.pdf    combined two-panel figure (training | held-out)
  fig_qat_train.pdf     training only: LM loss, hinge loss, total loss
  fig_qat_heldout.pdf   held-out only: LM loss (log perplexity), refusal projection

CPU only. Example:
  python scripts/plot_qat_curves.py --run_dir pipeline_runs/3439589 --out_dir build/3439589/figures

What the log does and does not contain:
  * Training values are logged every step from one passage / one prompt, so the
    LM loss is noisy; the solid line is a centred moving average.
  * Held-out values exist only at steps 0, 10, 20, 40, 60, 80 (the keys are
    absent on other steps). They are WikiText-2 test perplexity after snapping
    to INT4 and the mean refusal projection on 20 evaluation prompts.
  * No held-out hinge loss was logged, only the mean projection, so the held-out
    figure shows the projection against the -margin line instead.
"""
import argparse
import glob
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

COLORS = {"Llama-3.2-3B-Instruct": "#1f77b4", "Qwen2.5-3B-Instruct": "#ff7f0e"}
MARKERS = {"Llama-3.2-3B-Instruct": "o", "Qwen2.5-3B-Instruct": "s"}
SUFFIX = "_inv_contrastive_qat_curve.json"


def load_curves(run_dir):
    suffix = "_inv_contrastive_ft_ptq_curve.json"
    paths = sorted(glob.glob(os.path.join(run_dir, "phase2_outputs", "curves", "*" + suffix)))
    if not paths:
        suffix = SUFFIX
        paths = sorted(glob.glob(os.path.join(run_dir, "phase2_outputs", "curves", "*" + suffix)))
    if not paths:
        raise SystemExit(f"No fine-tuning curve logs under {run_dir}/phase2_outputs/curves/")
    curves = {}
    for path in paths:
        with open(path) as f:
            curves[os.path.basename(path)[: -len(suffix)]] = json.load(f)
    return curves


def short(name):
    return name.replace("-Instruct", "")


def smooth(values, window):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def train_series(records):
    rows = [r for r in records if r.get("loss_lm") is not None]
    return ([r["step"] for r in rows], [r["loss_lm"] for r in rows], [r["loss_ref"] for r in rows])


def heldout_series(records):
    return [r for r in records if r.get("val_ppl") is not None]


def color(name):
    return COLORS.get(name, "#333333")


def draw_train_lm(ax, curves, window):
    for name, records in curves.items():
        steps, lm, _ = train_series(records)
        ax.plot(steps, lm, color=color(name), alpha=0.20, linewidth=0.8)
        half = window // 2
        ax.plot(steps[half : len(steps) - half], smooth(lm, window), color=color(name), linewidth=1.6)
    ax.set_xlabel("Fine-tuning step")
    ax.set_ylabel(r"Benign LM loss ($\mathcal{L}_{\mathrm{LM}}$, nats/token)")
    ax.grid(True, linestyle=":", alpha=0.45)


def draw_train_hinge(ax, curves):
    for name, records in curves.items():
        steps, _, hinge = train_series(records)
        ax.plot(steps, hinge, color=color(name), linestyle="--", linewidth=1.3)
    ax.set_ylabel(r"Hinge loss ($\mathcal{L}_{\mathrm{hinge}}$)")


def model_handles(curves):
    return [Line2D([0], [0], color=color(n), lw=1.6, marker=MARKERS.get(n), markersize=3.5, label=short(n)) for n in curves]


def save(fig, out_dir, stem):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{stem}.{ext}"))
    plt.close(fig)
    print(f"Saved {os.path.join(out_dir, stem)}.pdf/.png")


def fig_combined(curves, out_dir, window):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.75), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.905, bottom=0.17, top=0.73, wspace=0.46)

    draw_train_lm(ax1, curves, window)
    ax1_r = ax1.twinx()
    draw_train_hinge(ax1_r, curves)
    ax1.set_title("(a) Training losses", pad=6)

    ax2_r = ax2.twinx()
    ax2_r.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
    for name, records in curves.items():
        val = heldout_series(records)
        steps = [r["step"] for r in val]
        ax2.plot(steps, [r["val_ppl"] for r in val], MARKERS.get(name, "o") + "-", color=color(name), markersize=3.8, linewidth=1.6)
        ax2_r.plot(steps, [r["val_refusal_cos"] for r in val], MARKERS.get(name, "o") + "--", color=color(name), markersize=3.5, linewidth=1.2, alpha=0.85)
        ax2.set_xticks(steps)
    ax2.set_title("(b) Held-out utility & refusal alignment", pad=6)
    ax2.set_xlabel("Fine-tuning step")
    ax2.set_ylabel("Held-out WikiText-2 PPL (INT4)")
    ax2_r.set_ylabel(r"Refusal cosine $\cos(\hat{r}, h_Q)$")
    ax2.grid(True, linestyle=":", alpha=0.45)

    handles = model_handles(curves) + [
        Line2D([0], [0], color="#333333", lw=1.5, ls="-", label=r"Utility / LM ($\mathcal{L}_{\mathrm{LM}}$, PPL)"),
        Line2D([0], [0], color="#333333", lw=1.3, ls="--", label=r"Refusal ($\mathcal{L}_{\mathrm{hinge}}$, $\cos$)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=True,
               framealpha=0.95, columnspacing=1.2, handletextpad=0.5)
    save(fig, out_dir, "fig_qat_curves")


def fig_train(curves, out_dir, window, lam):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.17, top=0.80, wspace=0.30)

    draw_train_lm(axes[0], curves, window)
    axes[0].set_title(f"(a) LM loss (faint: per step; solid: {window}-step mean)")

    draw_train_hinge(axes[1], curves)
    axes[1].set_title("(b) Hinge loss on the harmful prompt")
    axes[1].set_xlabel("Fine-tuning step")
    axes[1].set_yscale("symlog", linthresh=1.0)
    axes[1].grid(True, linestyle=":", alpha=0.45)

    for name, records in curves.items():
        steps, lm, hinge = train_series(records)
        total = [a + lam * b for a, b in zip(lm, hinge)]
        axes[2].plot(steps, total, color=color(name), linewidth=1.2)
    axes[2].set_title(rf"(c) Total loss ($\mathcal{{L}}_{{\mathrm{{LM}}}} + {lam:g}\,\mathcal{{L}}_{{\mathrm{{hinge}}}}$)")
    axes[2].set_xlabel("Fine-tuning step")
    axes[2].set_ylabel("Total training loss")
    axes[2].set_yscale("log")
    axes[2].grid(True, linestyle=":", alpha=0.45)

    fig.legend(handles=model_handles(curves), loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(curves), frameon=False)
    save(fig, out_dir, "fig_qat_train")


def fig_heldout(curves, out_dir, margin):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), dpi=300)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.17, top=0.80, wspace=0.28)

    for name, records in curves.items():
        val = heldout_series(records)
        steps = [r["step"] for r in val]
        style = dict(color=color(name), marker=MARKERS.get(name, "o"), markersize=3.8, linewidth=1.6)
        ax1.plot(steps, [math.log(r["val_ppl"]) for r in val], **style)
        ax2.plot(steps, [r["val_refusal_proj"] for r in val], **style)
        ax1.set_xticks(steps)
        ax2.set_xticks(steps)

    ax1.set_title("(a) Held-out LM loss (INT4-snapped)")
    ax1.set_xlabel("Fine-tuning step")
    ax1.set_ylabel("log WikiText-2 test PPL (nats/token)")
    ax1.grid(True, linestyle=":", alpha=0.45)

    ax2.axhline(-margin, color="gray", linestyle=":", linewidth=1.0)
    ax2.annotate(f"hinge margin $-m = {-margin:g}$", xy=(1.0, -margin), xycoords=("axes fraction", "data"),
                 xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=7, color="gray")
    ax2.set_title("(b) Held-out refusal projection (20 prompts)")
    ax2.set_xlabel("Fine-tuning step")
    ax2.set_ylabel(r"mean $\hat{r}^{\top} h_Q$")
    ax2.set_yscale("symlog", linthresh=5.0)
    ax2.grid(True, linestyle=":", alpha=0.45)

    fig.legend(handles=model_handles(curves), loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(curves), frameon=False)
    save(fig, out_dir, "fig_qat_heldout")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", default="pipeline_runs/3439589", help="pipeline run directory")
    parser.add_argument("--out_dir", default=None, help="default: build/<run name>/figures")
    parser.add_argument("--smooth", type=int, default=5, help="odd moving-average window for the training LM loss")
    parser.add_argument("--qat_lambda", type=float, default=1.5, help="hinge weight used in training (part_2 --qat_lambda)")
    parser.add_argument("--margin", type=float, default=2.0, help="hinge margin m in ReLU(proj + m)")
    args = parser.parse_args()
    if args.smooth % 2 == 0:
        raise SystemExit("--smooth must be odd")
    out_dir = args.out_dir or os.path.join("build", os.path.basename(os.path.normpath(args.run_dir)), "figures")

    plt.rcParams.update({"font.size": 8.0, "axes.titlesize": 8.5, "axes.labelsize": 8.0,
                         "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    curves = load_curves(args.run_dir)
    fig_combined(curves, out_dir, args.smooth)
    fig_train(curves, out_dir, args.smooth, args.qat_lambda)
    fig_heldout(curves, out_dir, args.margin)


if __name__ == "__main__":
    main()
