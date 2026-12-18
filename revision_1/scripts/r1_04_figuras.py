"""Figuras de la ronda 1 (PeerJ CS 142849). Salida: latex/Fig1.png, Fig2.png, Fig3.png (600 ppp).
Fig1: flujo del protocolo (dibujado con matplotlib).
Fig2: distribuciones caso a caso por familia y modelo (ECS TF-IDF, ECS mpnet, tasa de equivalencia NLI).
Fig3: diferencia emparejada mini - gpt-5.4 por prompt en ECS bajo tres representaciones.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
SEM = BASE / "resultados/semantica"
LAT = BASE / "latex"
FAMS = ["open_ended_reasoning", "text_classification", "structured_decision_support"]
FLAB = ["Open-ended\nreasoning", "Text\nclassification", "Structured\ndecision support"]
MODELS = ["gpt-5.4", "gpt-5.4-mini"]
COL = {"gpt-5.4": "#257de0", "gpt-5.4-mini": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
RNG = np.random.default_rng(7)


def fig1():
    fig, ax = plt.subplots(figsize=(13.5, 3.4))
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 36)
    ax.axis("off")
    stages = [
        ("1  Benchmark", ["100 prompts", "35 open-ended", "(UltraChat, WildChat)", "35 BBC, 30 OULAD"], "100 prompts"),
        ("2  Repeated calls", ["gpt-5.4 and gpt-5.4-mini", "5 independent calls", "per prompt-model pair", "T = 0.7"], "1,000 responses"),
        ("3  Parsing", ["'Final answer:' and", "'Explanation:' fields", "final-answer stability", "recorded per case"], "1,000 explanations"),
        ("4  Representation", ["Primary: TF-IDF", "(lexical, cosine)", "Checks: sentence", "embeddings, NLI"], "3 similarity spaces"),
        ("5  Metrics", ["ECS (pairwise)", "EVR (sequential)", "EDI (vs. reference)", "NLI equivalence rate"], "200 case-model rows"),
        ("6  Inference", ["Paired by prompt", "Holm correction", "effect sizes + CIs", "sensitivity analyses"], "audit profile"),
    ]
    w, gap = 16.2, 2.1
    for i, (title, lines, out) in enumerate(stages):
        x = 1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 9), w, 25, boxstyle="round,pad=0.2,rounding_size=1.2", fc="white", ec=INK2, lw=1))
        ax.text(x + w / 2, 31, title, ha="center", va="center", fontsize=8.6, weight="bold", color=INK)
        for k, ln in enumerate(lines):
            ax.text(x + w / 2, 26 - k * 3.4, ln, ha="center", va="center", fontsize=7.4, color=INK)
        ax.add_patch(FancyBboxPatch((x + 1, 10.2), w - 2, 3.4, boxstyle="round,pad=0.15,rounding_size=0.8",
                                    fc="#e8f0fb", ec="none"))
        ax.text(x + w / 2, 11.9, out, ha="center", va="center", fontsize=7.2, color=INK)
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + w + gap - 0.2, 21.5), xytext=(x + w + 0.3, 21.5),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
    ax.text(55, 5.5, "Every artifact (prompt, raw response, parsed fields, similarity matrices, metrics, tests) is stored "
            "with its case, model and repetition identifiers.", ha="center", fontsize=8, color=INK2, style="italic")
    fig.savefig(LAT / "Fig1.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def strip_box(ax, data, col, ylabel, title):
    pos = []
    for fi, f in enumerate(FAMS):
        for mi, m in enumerate(MODELS):
            x = fi * 3 + mi * 1.1
            v = data[(data.task_family == f) & (data.model_id == m)][col].values
            ax.boxplot(v, positions=[x], widths=0.7, showfliers=False, patch_artist=True,
                       boxprops=dict(fc="white", ec=COL[m], lw=1.2), medianprops=dict(color=COL[m], lw=2),
                       whiskerprops=dict(color=COL[m], lw=1), capprops=dict(color=COL[m], lw=1))
            ax.scatter(x + RNG.uniform(-0.22, 0.22, len(v)), v, s=9, color=COL[m], alpha=0.55, lw=0, zorder=3)
            pos.append(x)
    ax.set_xticks([fi * 3 + 0.55 for fi in range(3)])
    ax.set_xticklabels(FLAB)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig2():
    cm = pd.read_csv(SEM / "case_metrics_all_representations.csv")
    nli = pd.read_csv(SEM / "nli_case_rates.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    strip_box(axes[0], cm[cm.rep == "tfidf"], "ECS", "ECS (TF-IDF cosine)", "A. Lexical consistency")
    strip_box(axes[1], cm[cm.rep == "mpnet"], "ECS", "ECS (sentence-embedding cosine)", "B. Embedding consistency")
    strip_box(axes[2], nli, "equiv_rate", "Share of explanation pairs", "C. NLI bidirectional entailment")
    axes[2].set_ylim(-0.04, 1.04)
    handles = [plt.Line2D([], [], marker="s", ls="", mfc="white", mec=COL[m], mew=1.5, ms=8, label=m) for m in MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(LAT / "Fig2.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig3():
    cm = pd.read_csv(SEM / "case_metrics_all_representations.csv")
    reps = [("tfidf", "A. TF-IDF"), ("mpnet", "B. all-mpnet-base-v2"), ("bge", "C. bge-base-en-v1.5")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, (r, title) in zip(axes, reps):
        w = cm[cm.rep == r].pivot_table(index=["case_id", "task_family"], columns="model_id", values="ECS").reset_index()
        w["d"] = w["gpt-5.4-mini"] - w["gpt-5.4"]
        for fi, f in enumerate(FAMS):
            d = w[w.task_family == f].d.values
            ax.scatter(fi + RNG.uniform(-0.18, 0.18, len(d)), d, s=9, color="#8a8a8a", alpha=0.6, lw=0, zorder=2)
            boots = [RNG.choice(d, len(d)).mean() for _ in range(5000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            ax.errorbar(fi + 0.32, d.mean(), yerr=[[d.mean() - lo], [hi - d.mean()]], fmt="o", ms=6,
                        color=INK, ecolor=INK, elinewidth=1.6, capsize=3, zorder=4)
        ax.axhline(0, color=INK2, lw=0.9, ls="--")
        ax.set_xticks(range(3))
        ax.set_xticklabels(FLAB)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("ECS difference (mini minus gpt-5.4)")
    fig.tight_layout()
    fig.savefig(LAT / "Fig3.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    print("ok")
