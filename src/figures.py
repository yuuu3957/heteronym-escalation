"""Figures for the paper (PDF + PNG in paper/figures/), drawn from results/*.json.

Fig. 1  Accuracy by reading class (majority / minority type A / minority type B)
        for S0, S2 and S3, with word-level bootstrap 95% CIs and value labels.
Fig. 2  Where S3's remaining errors come from (error categories, H3).

Palette: categorical slots 1-3 of the dataviz reference palette
(#257de0 blue, #f47230 orange, #00b894 aqua), validated for colour-vision
deficiency; values are printed on the bars because orange and aqua are below
3:1 contrast on white.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("paper/figures")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METHODS = [("s0_sudachi", "S0 Sudachi", "#257de0"),
           ("s2_llm_full", "S2 LLM, every sentence", "#f47230"),
           ("s3_select", "S3 selective (ours)", "#00b894")]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_accuracy_by_type():
    m = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))["strict"]
    from src.evaluate import load_items, load_types
    types = load_types()
    n = {"maj": 0, "A": 0, "B": 0}
    for it in load_items():
        n["maj" if it["is_majority"] else types[(it["word"], it["gold_kana"])]] += 1
    groups = [("acc_majority", f"Majority\nreading\n(n={n['maj']})"),
              ("acc_min_A", f"Minority, type A\ncontext-determinable\n(n={n['A']})"),
              ("acc_min_B", f"Minority, type B\nsame meaning\n(n={n['B']})")]
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    width = 0.26
    for j, (key, label, color) in enumerate(METHODS):
        for i, (metric, _) in enumerate(groups):
            r = m[key][metric]
            x = i + (j - 1) * (width + 0.02)
            y = 100 * r["point"]
            lo, hi = 100 * r["ci95"][0], 100 * r["ci95"][1]
            ax.bar(x, y, width, color=color, label=label if i == 0 else None, zorder=2)
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2, zorder=3)
            ax.text(x, hi + 1.5, f"{y:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(groups)), [g[1] for g in groups])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=8)
    save(fig, "fig_accuracy_by_type")


def fig_s3_errors():
    s = json.loads(Path("results/stats.json").read_text(encoding="utf-8"))["H3"]["errors"]
    order = ["LLM wrong: minority type B", "LLM wrong: minority type A", "LLM wrong: majority reading",
             "segmentation mismatch", "trigger miss", "invalid LLM answer"]
    labels = ["LLM wrong, minority type B", "LLM wrong, minority type A", "LLM wrong, majority reading",
              "Segmentation mismatch", "Trigger miss", "Invalid LLM answer"]
    vals = [s.get(k, 0) for k in order]
    fig, ax = plt.subplots(figsize=(5.2, 2.2))
    ys = list(range(len(vals)))[::-1]
    ax.barh(ys, vals, color="#257de0", height=0.6, zorder=2)
    for y, v in zip(ys, vals):
        ax.text(v + 1.5, y, str(v), va="center", fontsize=8, color=INK)
    ax.set_yticks(ys, labels)
    ax.set_xlabel(f"Number of S3 errors (total {sum(vals)} of 455 items)")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_xlim(0, max(vals) * 1.15)
    save(fig, "fig_s3_errors")


def main():
    fig_accuracy_by_type()
    fig_s3_errors()
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
