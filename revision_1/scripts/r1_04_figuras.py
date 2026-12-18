"""Figuras del articulo (PeerJ CS 142849). Salida: latex/Fig1.png ... Fig4.png (600 ppp).
Fig5: sensibilidad (desfase, referencia del EDI, repeticiones, vocabulario del prompt).
Fig3 (funcion fig4): acuerdo entre medidas lexicas y semanticas y validacion externa contra juicios humanos.
Fig1: flujo del protocolo (dibujado con matplotlib).
Fig2: distribuciones caso a caso por familia y modelo (ECS TF-IDF, ECS mpnet, tasa de equivalencia NLI).
Fig4 (funcion fig3): diferencia emparejada mini - gpt-5.4 por prompt en ECS bajo tres representaciones.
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
    """Protocolo en dos filas: 1-3 arriba, 4-6 abajo, unidos por un conector en codo."""
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(3, 54)
    ax.axis("off")
    stages = [
        ("1  Benchmark", ["UltraChat, WildChat,", "BBC, OULAD"], "100 prompts"),
        ("2  Repeated calls", ["gpt-5.4, gpt-5.4-mini", "5 calls, T = 0.7"], "1,000 responses"),
        ("3  Parsing", ["Final answer", "and explanation"], "1,000 explanations"),
        ("4  Representation", ["TF-IDF (lexical)", "embeddings, NLI"], "3 representations"),
        ("5  Metrics", ["ECS, EVR, EDI", "NLI equivalence"], "200 prompt-model rows"),
        ("6  Inference", ["Paired by prompt", "Holm, effect sizes"], "Audit profile"),
    ]
    w, h, gap = 24, 19, 12
    xs = [2 + c * (w + gap) for c in range(3)]
    ys = [33, 4]
    for i, (title, lines, out) in enumerate(stages):
        x, y = xs[i % 3], ys[i // 3]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=INK2, lw=1.1))
        ax.text(x + w / 2, y + h - 3, title, ha="center", va="center", fontsize=11, weight="bold", color=INK)
        for k, ln in enumerate(lines):
            ax.text(x + w / 2, y + h - 7.6 - k * 3.4, ln, ha="center", va="center", fontsize=9.5, color=INK)
        ax.add_patch(FancyBboxPatch((x + 1.5, y + 1.2), w - 3, 3.8, boxstyle="round,pad=0.15,rounding_size=0.8",
                                    fc="#e8f0fb", ec="none"))
        ax.text(x + w / 2, y + 3.1, out, ha="center", va="center", fontsize=9.5, color=INK)
        if i % 3 < 2:
            ax.annotate("", xy=(x + w + gap - 0.8, y + h / 2), xytext=(x + w + 0.8, y + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, mutation_scale=14))
    # conector en codo de la etapa 3 a la 4
    xa, xb = xs[2] + w / 2, xs[0] + w / 2
    ym = (ys[0] + ys[1] + h) / 2
    ax.plot([xa, xa, xb], [ys[0] - 0.6, ym, ym], color=INK, lw=1.4, solid_capstyle="round")
    ax.annotate("", xy=(xb, ys[1] + h + 0.6), xytext=(xb, ym),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, mutation_scale=14))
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
    fig.savefig(LAT / "Fig4.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig4():
    """Acuerdo entre medidas lexicas y semanticas (A, B) y validacion externa contra juicios humanos (C)."""
    cm = pd.read_csv(SEM / "case_metrics_all_representations.csv")
    pr = pd.read_csv(SEM / "pairs_nli.csv")
    ev = pd.read_csv(BASE / "resultados/validacion_externa/external_validation.csv")
    fcol = {"open_ended_reasoning": "#257de0", "text_classification": "#f47230", "structured_decision_support": "#00b894"}
    fmk = {"open_ended_reasoning": "o", "text_classification": "s", "structured_decision_support": "^"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    # A: ECS lexico frente a ECS con embeddings
    ax = axes[0]
    w = cm.pivot_table(index=["case_id", "model_id", "task_family"], columns="rep", values="ECS").reset_index()
    for f, lab in zip(FAMS, FLAB):
        s = w[w.task_family == f]
        ax.scatter(s.tfidf, s.mpnet, s=18, marker=fmk[f], color=fcol[f], alpha=0.8, lw=0.6, ec="white",
                   label=lab.replace("\n", " "), zorder=3)
    ax.set_xlabel("ECS (TF-IDF cosine)")
    ax.set_ylabel("ECS (all-mpnet-base-v2 cosine)")
    ax.set_title("A. Lexical versus embedding ECS", loc="left", fontsize=10, color=INK)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", handletextpad=0.3)
    # B: similitud TF-IDF por clase NLI (pares de la auditoria)
    ax = axes[1]
    cls = [("equivalent", "Equivalent"), ("one-way entailment", "One-way\nentailment"), ("neutral", "Neutral"),
           ("contradiction", "Contradiction")]
    for i, (c, lab) in enumerate(cls):
        v = pr[pr.nli_class == c].sim_tfidf.values
        ax.boxplot(v, positions=[i], widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(fc="white", ec=INK2, lw=1.1), medianprops=dict(color=INK, lw=2),
                   whiskerprops=dict(color=INK2, lw=1), capprops=dict(color=INK2, lw=1))
        ax.scatter(i + RNG.uniform(-0.2, 0.2, len(v)), v, s=4, color="#8a8a8a", alpha=0.35, lw=0, zorder=2)
        ax.text(i, 1.02, "n = %d" % len(v), ha="center", va="bottom", fontsize=7.2, color=INK2)
    ax.set_xticks(range(len(cls)))
    ax.set_xticklabels([l for _, l in cls], fontsize=8)
    ax.set_ylim(-0.02, 1.1)
    ax.set_ylabel("TF-IDF similarity of the pair")
    ax.set_title("B. Lexical similarity by NLI class", loc="left", fontsize=10, color=INK)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    # C: AUC frente a juicios humanos
    ax = axes[2]
    meas = [("tfidf", "TF-IDF"), ("mpnet", "mpnet"), ("bge", "bge"), ("nli", "NLI")]
    series = [("sick", "AUC equivalent vs contradiction", "SICK: equivalent vs contradictory", "o", INK, -0.12),
              ("paws", "AUC paraphrase", "PAWS: paraphrase vs not", "s", "#8a8a8a", 0.12)]
    for ds, stat, lab, mk, col, off in series:
        for j, (m, _) in enumerate(meas):
            r = ev[(ev.dataset == ds) & (ev.statistic == stat) & (ev.measure == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.errorbar(r.value, j + off, xerr=[[r.value - r.lo], [r.hi - r.value]], fmt=mk, ms=6, color=col,
                        ecolor=col, elinewidth=1.4, capsize=2.5, label=lab if j == 0 else None, zorder=3)
    ax.axvline(0.5, color=INK2, lw=0.9, ls="--")
    ax.text(0.505, -0.42, "chance", fontsize=7.2, color=INK2, va="center")
    ax.set_yticks(range(len(meas)))
    ax.set_yticklabels([l for _, l in meas])
    ax.set_ylim(4.45, -0.6)
    ax.set_xlim(0.4, 1.02)
    ax.set_xlabel("AUC against human labels (95% CI)")
    ax.set_title("C. Agreement with human judgements", loc="left", fontsize=10, color=INK)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(LAT / "Fig3.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig5():
    """Sensibilidad: deriva por desfase, referencia del EDI, numero de repeticiones y vocabulario del prompt."""
    T = BASE / "resultados/tfidf"
    fcol = {"open_ended_reasoning": "#257de0", "text_classification": "#f47230", "structured_decision_support": "#00b894"}
    fmk = {"open_ended_reasoning": "o", "text_classification": "s", "structured_decision_support": "^"}
    mls = {"gpt-5.4": "-", "gpt-5.4-mini": "--"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    # A: similitud media por desfase
    ax = axes[0, 0]
    lag = pd.read_csv(T / "similarity_by_lag.csv")
    for f in FAMS:
        r = lag[lag.task_family == f].iloc[0]
        ax.plot([1, 2, 3, 4], [r["1"], r["2"], r["3"], r["4"]], marker=fmk[f], color=fcol[f], lw=2, ms=6)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Lag between repetitions (j - i)")
    ax.set_ylabel("Mean TF-IDF similarity")
    ax.set_ylim(0.3, 0.75)
    ax.set_title("A. Similarity by lag", loc="left", fontsize=10, color=INK)
    # B: EDI segun la referencia
    ax = axes[0, 1]
    ed = pd.read_csv(T / "edi_reference_sensitivity.csv")
    cols = ["EDI_ref1", "EDI_ref2", "EDI_ref3", "EDI_ref4", "EDI_ref5", "EDI_medoid"]
    for _, r in ed.iterrows():
        ax.plot(range(6), [r[c] for c in cols], ls=mls[r.model_id], marker=fmk[r.task_family], color=fcol[r.task_family],
                lw=1.6, ms=5)
    ax.set_xticks(range(6))
    ax.set_xticklabels(["1", "2", "3", "4", "5", "medoid"])
    ax.set_xlabel("Reference repetition")
    ax.set_ylabel("Mean EDI")
    ax.set_ylim(0.25, 0.65)
    ax.set_title("B. EDI by choice of reference", loc="left", fontsize=10, color=INK)
    # C: ECS segun el numero de repeticiones
    ax = axes[1, 0]
    rs = pd.read_csv(T / "repetition_sensitivity.csv")
    for f in FAMS:
        for m, off in [("gpt-5.4", -0.09), ("gpt-5.4-mini", 0.09)]:
            s_ = rs[rs.model_id == m].sort_values("k")
            lo, hi = s_["ECS_%s_min" % f].values, s_["ECS_%s_max" % f].values
            x = s_.k.values + off
            ax.vlines(x, lo, hi, color=fcol[f], lw=2.2)
            ax.plot(x, (lo + hi) / 2, ls=mls[m], marker=fmk[f], color=fcol[f], lw=1.2, ms=4.5)
    ax.set_xticks([2, 3, 4, 5])
    ax.set_xlabel("Repetitions used (k)")
    ax.set_ylabel("Family mean ECS (range over subsets)")
    ax.set_ylim(0.35, 0.72)
    ax.set_title("C. ECS by number of repetitions", loc="left", fontsize=10, color=INK)
    # D: ECS antes y despues de quitar el vocabulario del prompt
    ax = axes[1, 1]
    vc = pd.read_csv(T / "vocab_length_control.csv")
    g = vc.groupby(["task_family", "model_id"])[["ECS", "ECS_ctrl"]].mean()
    for fi, f in enumerate(FAMS):
        for m, off in [("gpt-5.4", -0.15), ("gpt-5.4-mini", 0.15)]:
            a, b = g.loc[(f, m), "ECS"], g.loc[(f, m), "ECS_ctrl"]
            x = fi + off
            ax.annotate("", xy=(x, b), xytext=(x, a), arrowprops=dict(arrowstyle="-|>", color=fcol[f], lw=1.6, ls=mls[m]))
            ax.plot(x, a, marker=fmk[f], mfc="white", mec=fcol[f], mew=1.5, ms=7, ls="")
            ax.plot(x, b, marker=fmk[f], color=fcol[f], ms=7, ls="")
    ax.set_xticks(range(3))
    ax.set_xticklabels(FLAB)
    ax.set_ylabel("Mean ECS (TF-IDF)")
    ax.set_ylim(0.2, 0.72)
    ax.set_title("D. ECS without prompt vocabulary", loc="left", fontsize=10, color=INK)
    for a_ in axes.ravel():
        a_.grid(True, axis="y", color=GRID, lw=0.8)
        a_.set_axisbelow(True)
    h = [plt.Line2D([], [], marker=fmk[f], color=fcol[f], lw=2, label=l.replace("\n", " ")) for f, l in zip(FAMS, FLAB)]
    h += [plt.Line2D([], [], color=INK2, ls=mls[m], lw=1.6, label=m) for m in MODELS]
    h += [plt.Line2D([], [], marker="o", mfc="white", mec=INK2, ls="", ms=7, label="All words"),
          plt.Line2D([], [], marker="o", color=INK2, ls="", ms=7, label="Prompt words removed")]
    h = [h[0], h[4], h[1], h[5], h[2], h[6], h[3]]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.05), fontsize=8)
    fig.tight_layout()
    fig.savefig(LAT / "Fig5.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        globals()[sys.argv[1]]()
        raise SystemExit
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    print("ok")
