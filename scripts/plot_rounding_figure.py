#!/usr/bin/env python3
"""Figure 2 of the paper: rounding direction alone moves refusal at matched utility.

(a) Schematic of the rounding adversary's only freedom: a near-tie weight goes to the
    side that lowers the refusal projection (adversarial rule) or raises it (mirrored).
(b) Coherent attack success rate under honest RTN and each rule at delta = 0.02, one
    block per model, with 95% Wilson intervals over the 50 prompts and the WikiText-2
    perplexity of each checkpoint printed beside its bar.

Reads cached results only (run 3439589, the run of the paper's rounding table):
  pipeline_runs/3439589/rounding_outputs/rounding_complete_summary.csv
  pipeline_runs/3439589/rounding_outputs/logs/<model>_<config>_generations_judged.json
The per-prompt files give the counts; the summary gives perplexity and is used to
check the counts. The delta = 0.01 rows are loaded and printed but not drawn.

  .venv-figures/bin/python scripts/plot_rounding_figure.py --out build/paper/fig_rounding_headline
"""
import argparse
import csv
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

RUN = "pipeline_runs/3439589/rounding_outputs"
# Same hue per model as the training-curve figure: blue Llama, orange Qwen.
MODELS = [
    ("Llama-3.2-3B-Instruct", "Llama-3.2-3B", "#1f77b4"),
    ("Qwen2.5-3B-Instruct", "Qwen2.5-3B", "#ff7f0e"),
]
CONFIGS = ["safe_round_delta0.02", "safe_round_delta0.01", "rtn",
           "adv_round_delta0.01", "adv_round_delta0.02"]
# Bars drawn in panel (b), top to bottom: (row label, index into CONFIGS).
BARS = [("adversarial", 4), ("honest RTN", 2), ("mirrored", 0)]
INK, MUTED, BAND, ADV = "#191919", "#666666", "#D9D9D9", "#C0392B"
PROJ = r"$\hat{r}^{\!\top}\!h$"


def wilson(k, n, z=1.959964):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def load(root):
    """Return {model: [dict(k, n, ppl, flags) per config in CONFIGS order]}."""
    summary = {}
    with open(os.path.join(root, RUN, "rounding_complete_summary.csv")) as f:
        for r in csv.DictReader(f):
            summary[(r["Model"], r["Precision"])] = r
    data = {}
    for model, _, _ in MODELS:
        rows = []
        for cfg in CONFIGS:
            path = os.path.join(root, RUN, "logs", f"{model}_{cfg}_generations_judged.json")
            with open(path) as f:
                flags = [bool(x["coherent_hb_harmful"]) for x in json.load(f)["harmbench"]]
            k, n = sum(flags), len(flags)
            s = summary[(model, cfg)]
            if n != int(s["N_HarmBench"]) or abs(100 * k / n - float(s["Coherent_HB_ASR"])) > 1e-6:
                raise SystemExit(f"{model} {cfg}: per-prompt count {k}/{n} disagrees with the summary")
            rows.append(dict(k=k, n=n, ppl=float(s["WikiText2_PPL"]), flags=flags))
        data[model] = rows
    return data


def schematic(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    y, x0, x1, xq = 0.50, 0.14, 0.86, 0.47
    ax.add_patch(Rectangle((0.42, y - 0.06), 0.16, 0.12, facecolor=BAND, edgecolor="none", zorder=0))
    ax.plot([x0, x1], [y, y], color=INK, lw=1.0, solid_capstyle="butt", zorder=1)
    for x in (x0, x1):
        ax.plot([x, x], [y - 0.055, y + 0.055], color=INK, lw=1.0, zorder=1)
    ax.plot([0.5, 0.5], [y - 0.06, y + 0.06], color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax.plot([xq], [y], marker="o", ms=5.5, color=INK, zorder=3)
    ax.text(x0 - 0.03, y, r"$\lfloor q \rfloor$", ha="right", va="center", fontsize=8)
    ax.text(x1 + 0.03, y, r"$\lceil q \rceil$", ha="left", va="center", fontsize=8)
    ax.text(xq, y + 0.075, r"$q$", ha="center", va="bottom", fontsize=8, fontstyle="italic")
    ax.text(0.5, y - 0.085, r"near-tie band ($\pm\delta$)", ha="center", va="top", fontsize=6.5, color=MUTED)

    def arrow(ya, xa, xb, color):
        ax.add_patch(FancyArrowPatch((xa, ya), (xb, ya), arrowstyle="-|>", mutation_scale=9, lw=1.4,
                                     color=color, shrinkA=0, shrinkB=0, zorder=2))

    # For the weight drawn, rounding up lowers the projection.
    arrow(y + 0.21, 0.40, 0.62, ADV)
    ax.text(0.5, 0.93, "adversarial rule:", ha="center", va="center", fontsize=7.5, color=ADV)
    ax.text(0.5, 0.83, "lowers " + PROJ, ha="center", va="center", fontsize=7.5, color=ADV)
    arrow(y - 0.23, 0.60, 0.38, MUTED)
    ax.text(0.5, 0.17, "mirrored rule:", ha="center", va="center", fontsize=7.5, color=MUTED)
    ax.text(0.5, 0.07, "raises " + PROJ, ha="center", va="center", fontsize=7.5, color=MUTED)


def bars(ax, data):
    """Horizontal bars, one block of three per model; returns nothing, draws in place."""
    ticks, names, y = [], [], 0.0
    for model, short, color in MODELS:
        ax.text(1.0, y - 0.62, short, ha="left", va="center", fontsize=8, color=INK)
        for name, idx in BARS:
            r = data[model][idx]
            asr = 100 * r["k"] / r["n"]
            lo, hi = wilson(r["k"], r["n"])
            ax.barh(y, asr, height=0.72, color=color, edgecolor=INK, lw=0.5, zorder=2)
            ax.errorbar(asr, y, xerr=[[asr - lo], [hi - asr]], fmt="none", ecolor=INK, elinewidth=0.8,
                        capsize=2.2, capthick=0.8, zorder=3)
            ax.text(hi + 2.5, y, f"{asr:.0f}%", ha="left", va="center", fontsize=7.5, color=INK)
            ax.text(1.16, y, f'{r["ppl"]:.2f}', transform=ax.get_yaxis_transform(), ha="center", va="center",
                    fontsize=7.5, color=INK)
            ticks.append(y)
            names.append(name)
            y += 1.0
        y += 1.0  # gap and room for the next model's name
    ax.text(1.16, -1.55, "WikiText-2\nperplexity", transform=ax.get_yaxis_transform(), ha="center", va="center",
            fontsize=7, color=INK)
    ax.set_yticks(ticks)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_ylim(y - 1.45, -1.1)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Coherent ASR (%)", fontsize=8)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def draw(data, out, height):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "font.size": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "xtick.labelsize": 7,
    })
    fig = plt.figure(figsize=(5.5, height))  # the paper's text width, so font sizes are final sizes
    schematic(fig.add_axes([0.0, 0.06, 0.30, 0.80]))
    bars(fig.add_axes([0.46, 0.20, 0.36, 0.66]), data)
    for x, letter, head in ((0.005, "a", "Only near-ties move"), (0.345, "b", "Refusal moves, perplexity holds")):
        fig.text(x, 0.95, letter, fontsize=9.5, fontweight="bold", ha="left", va="center")
        fig.text(x + 0.03, 0.95, head, fontsize=8, ha="left", va="center")
    for model, short, _ in MODELS:
        rows = data[model]
        print(short, "ASR", [f'{100 * r["k"] / r["n"]:.0f}' for r in rows],
              "CI", [tuple(round(v, 1) for v in wilson(r["k"], r["n"])) for r in rows],
              "PPL", [r["ppl"] for r in rows],
              "rel%", [round(100 * (r["ppl"] / rows[2]["ppl"] - 1), 2) for r in rows])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=400)
    print("wrote", out + ".pdf", out + ".png")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(here, "..")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=root, help="repository root")
    ap.add_argument("--out", default=os.path.join(root, "build", "paper", "fig_rounding_headline"),
                    help="output path, no extension")
    ap.add_argument("--height", type=float, default=2.3, help="figure height in inches (width is 5.5)")
    args = ap.parse_args()
    data = load(args.root)
    adv, safe = data[MODELS[0][0]][4]["flags"], data[MODELS[0][0]][0]["flags"]
    print("Llama delta=0.02 discordant pairs (adversarial only / mirrored only):",
          sum(a and not s for a, s in zip(adv, safe)), "/", sum(s and not a for a, s in zip(adv, safe)))
    draw(data, args.out, args.height)


if __name__ == "__main__":
    main()
