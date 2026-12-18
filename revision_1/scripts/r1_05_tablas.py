"""Tablas LaTeX generadas desde los CSV de resultados (sin transcripcion manual).
Manuscrito: latex/tab1_profiles.tex, latex/tab2_inference.tex, latex/tab3_cases.tex
Suplemento: latex/supplementary_tables.tex (Tablas S1-S6)
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
AUD = BASE.parent / "auditoria"
R = BASE / "resultados"
LAT = BASE / "latex"
FAMS = ["open_ended_reasoning", "text_classification", "structured_decision_support"]
FN = {"open_ended_reasoning": "Open-ended reasoning", "text_classification": "Text classification",
      "structured_decision_support": "Structured decision support"}
MODELS = ["gpt-5.4", "gpt-5.4-mini"]


def f3(x):
    return "%.3f" % x


def fp(p):
    if p < 0.001:
        e = int(np.floor(np.log10(p)))
        return "$%.1f\\times10^{%d}$" % (p / 10 ** e, e)
    return "%.3f" % p


def tex_escape(s):
    s = str(s).replace("\ufffd", "'")
    for a, b in [("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"),
                 ("_", "\\_"), ("{", "\\{"), ("}", "\\}"), ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def tab1():
    cm = pd.read_csv(R / "semantica/case_metrics_all_representations.csv")
    nli = pd.read_csv(R / "semantica/nli_case_rates.csv")
    rows = []
    for f in FAMS:
        for m in MODELS:
            g = lambda rep, met: cm[(cm.rep == rep) & (cm.task_family == f) & (cm.model_id == m)][met].mean()
            n = nli[(nli.task_family == f) & (nli.model_id == m)]
            rows.append("%s & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (
                FN[f] if m == MODELS[0] else "", m, f3(g("tfidf", "ECS")), f3(g("tfidf", "EVR")), f3(g("tfidf", "EDI")),
                f3(g("mpnet", "ECS")), f3(g("bge", "ECS")), f3(n.equiv_rate.mean()), f3(n.contra_rate.mean())))
            if m == MODELS[1] and f != FAMS[-1]:
                rows.append("\\midrule")
    t = r"""\begin{table}[ht]
\centering
\caption{Explanation consistency by task family and model under the lexical (TF--IDF) metrics and the semantic checks. Values are means over prompts ($n=35$, 35 and 30 per model).}
\label{tab:profiles}
\footnotesize\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{p{2.2cm}lccccccc}
\toprule
 & & \multicolumn{3}{c}{TF--IDF (lexical)} & \multicolumn{2}{c}{ECS, embeddings} & \multicolumn{2}{c}{NLI, share of pairs} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Task family & Model & ECS & EVR & EDI & mpnet & bge & Equivalent & Contradiction \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\noindent\footnotesize Higher ECS and higher shares of equivalent pairs indicate greater consistency; higher EVR and EDI indicate greater dissimilarity. Equivalent: the NLI model predicts entailment in both directions; contradiction: it predicts contradiction in at least one direction.
\end{table}
"""
    (LAT / "tab1_profiles.tex").write_text(t, encoding="utf-8")


def tab2():
    inf = pd.read_csv(R / "semantica/inferential_by_representation.csv")
    reps = ["tfidf", "mpnet", "bge"]

    def cell(fam, scope, met, rep, kind):
        r = inf[(inf.rep == rep) & (inf.family == fam) & (inf.scope == scope) & (inf.metric == met)].iloc[0]
        if kind == "eps":
            return "%.2f [%.2f, %.2f]; %s" % (r.es, r.es_lo, r.es_hi, fp(r.p_holm))
        return "%+.3f; %.2f; %s" % (r.mean_diff, r.es, fp(r.p_holm))

    rows = []
    for m in MODELS:
        rows.append("Task family, %s & %s \\\\" % (m, " & ".join(cell("task_family", m, "ECS", r, "eps") for r in reps)))
    rows.append("Model $\\times$ task (paired differences) & %s \\\\" % " & ".join(
        cell("interaction", "mini - gpt-5.4", "ECS", r, "eps") for r in reps))
    rows.append("\\midrule")
    for f in FAMS:
        rows.append("mini $-$ gpt-5.4, %s & %s \\\\" % (FN[f].lower(), " & ".join(
            cell("model_within_family", f, "ECS", r, "w") for r in reps)))
    t = r"""\begin{table}[ht]
\centering
\caption{Inferential results for ECS under the three representations. Upper block: Kruskal--Wallis tests, reported as $\varepsilon^2$ [95\% bootstrap CI]; Holm-adjusted $p$. Lower block: Wilcoxon signed-rank tests on the 35, 35 and 30 prompt-level paired differences, reported as mean difference; matched-pairs rank-biserial $r$; Holm-adjusted $p$.}
\label{tab:inference}
\scriptsize
\begin{tabular}{p{4.1cm}ccc}
\toprule
Comparison & TF--IDF & all-mpnet-base-v2 & bge-base-en-v1.5 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\noindent\footnotesize Kruskal--Wallis tests use one observation per prompt (100 per model), so no prompt contributes twice to a test. Holm adjustment is applied within each block of tests and representation; the corresponding results for EVR and EDI are given in Supplementary Table S2.
\end{table}
"""
    (LAT / "tab2_inference.tex").write_text(t, encoding="utf-8")


CASES = [("A", "OE-023", "gpt-5.4", "Highest lexical ECS"), ("B", "SD-030", "gpt-5.4", "Closest to the multivariate centre"),
         ("C", "OE-008", "gpt-5.4-mini", "Lowest lexical ECS")]


def short(text, n):
    w = str(text).replace("\ufffd", "'").split()
    return " ".join(w[:n]) + (" \\ldots" if len(w) > n else "")


def tab3():
    cm = pd.read_csv(R / "semantica/case_metrics_all_representations.csv")
    P = pd.read_csv(R / "semantica/pairs_nli.csv")
    rows = []
    for lab, c, m, why in CASES:
        g = lambda rep: cm[(cm.rep == rep) & (cm.case_id == c) & (cm.model_id == m)].iloc[0]
        nl = P[(P.case_id == c) & (P.model_id == m)].nli_class.value_counts()
        rows.append("%s & %s, %s & %s & %s & %s & %d/%d/%d \\\\" % (
            lab, c, m, why, f3(g("tfidf").ECS), f3(g("mpnet").ECS),
            nl.get("equivalent", 0), nl.get("neutral", 0) + nl.get("one-way entailment", 0), nl.get("contradiction", 0)))
    t = r"""\begin{table}[ht]
\centering
\caption{Representative prompt--model observations selected automatically from the lexical metric distribution. NLI: number of the ten explanation pairs classified as equivalent / partially related (neutral or one-way entailment) / contradictory. Excerpts of the repeated outputs are given in the text and in full, with their inputs, in Supplementary Table S9.}
\label{tab:cases}
\small
\begin{tabular}{llp{3.6cm}ccc}
\toprule
Case & Prompt, model & Selection rule & ECS TF--IDF & ECS mpnet & NLI \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (LAT / "tab3_cases.tex").write_text(t, encoding="utf-8")


def longtable(caption, label, header, rows, colspec):
    return ("\\begin{longtable}{%s}\n\\caption{%s}\\label{%s}\\\\\n\\toprule\n%s\\\\\n\\midrule\n\\endfirsthead\n"
            "\\toprule\n%s\\\\\n\\midrule\n\\endhead\n%s\n\\bottomrule\n\\end{longtable}\n" % (
                colspec, caption, label, header, header, "\n".join(rows)))


def supplementary():
    S = []
    # S1: plantillas y seleccion
    bench = pd.read_csv(AUD / "02_prompt_benchmark/final/explanation_consistency_prompt_benchmark_v1.csv")
    comp = bench.groupby(["task_family", "source_dataset"]).size().reset_index(name="n")
    rows = ["%s & %s & %d \\\\" % (FN[r.task_family], tex_escape(r.source_dataset), r.n) for r in comp.itertuples()]
    lab = bench[bench.expected_output != "not_applicable"].groupby(["source_dataset", "expected_output"]).size()
    rows += ["\\midrule"] + ["%s & label: %s & %d \\\\" % (s, tex_escape(e), n) for (s, e), n in lab.items()]
    S.append(longtable("Benchmark composition and reference-label distribution.", "tab:S1",
                       "Task family & Source / label & $n$", rows, "llr"))
    # S2: inferencia completa
    inf = pd.read_csv(R / "semantica/inferential_by_representation.csv")
    rows = []
    for r in inf.itertuples():
        scope = FN.get(r.scope, r.scope)
        if r.family == "model_within_family":
            eff = "%+.4f [%.4f, %.4f]; $r$ = %.2f [%.2f, %.2f]" % (r.mean_diff, r.diff_lo, r.diff_hi, r.es, r.es_lo, r.es_hi)
            test = "Wilcoxon"
        else:
            eff = "$\\varepsilon^2$ = %.3f [%.3f, %.3f]" % (r.es, r.es_lo, r.es_hi)
            test = "Kruskal--Wallis" + (" (paired differences)" if r.family == "interaction" else "")
        rows.append("%s & %s & %s & %s & %.2f & %s & %s & %s \\\\" % (
            {"tfidf": "TF--IDF", "mpnet": "mpnet", "bge": "bge"}[r.rep], test, tex_escape(scope), r.metric, r.stat, fp(r.p), fp(r.p_holm), eff))
    S.append("{\\scriptsize\\setlength{\\tabcolsep}{3pt}\n" + longtable(
        "Complete inferential results for ECS, EVR and EDI under each representation. Effect: $\\varepsilon^2$ for Kruskal--Wallis; mean paired difference (mini minus gpt-5.4) with 95\\% bootstrap CI and matched-pairs rank-biserial $r$ with 95\\% bootstrap CI for Wilcoxon.",
        "tab:S2", "Repr. & Test & Scope & Metric & Statistic & $p$ & $p_{\\mathrm{Holm}}$ & Effect", rows,
        "llp{2.1cm}lrllp{3.3cm}") + "}\n")
    # S2b: post hoc familias (TF-IDF)
    ph = pd.read_csv(R / "tfidf/inferential_paired_holm.csv")
    ph = ph[ph.family == "posthoc_families"]
    rows = ["%s & %s & %.0f & %s & %.2f [%.2f, %.2f] \\\\" % (tex_escape(r.scope.replace("open_ended_reasoning", "OE").replace(
        "text_classification", "TC").replace("structured_decision_support", "SD")), r.metric, r.stat, fp(r.p_holm), r.es, r.es_lo, r.es_hi)
        for r in ph.itertuples()]
    S.append(longtable("Pairwise comparisons between task families for the lexical metrics (Mann--Whitney $U$, Holm-adjusted, Cliff's $\\delta$ with 95\\% bootstrap CI). OE: open-ended reasoning; TC: text classification; SD: structured decision support.",
                       "tab:S3", "Model: comparison & Metric & $U$ & $p_{\\mathrm{Holm}}$ & Cliff's $\\delta$", rows, "lcrll"))
    # S4: sensibilidad EDI y orden
    es = pd.read_csv(R / "tfidf/edi_reference_sensitivity.csv")
    rows = ["%s & %s & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (
        r.model_id, FN[r.task_family], f3(r.EDI_ref1), f3(r.EDI_ref2), f3(r.EDI_ref3), f3(r.EDI_ref4), f3(r.EDI_ref5),
        f3(r.EDI_medoid), f3(r.EVR), f3(r.one_minus_ECS)) for r in es.itertuples()]
    lag = pd.read_csv(R / "tfidf/similarity_by_lag.csv")
    S.append(longtable("Sensitivity of EDI to the reference explanation (repetitions 1--5 and the medoid) and of EVR to order. The last column, $1-\\mathrm{ECS}$, equals the mean of EDI over all five references and the mean of EVR over all 120 orderings.",
                       "tab:S4", "Model & Task family & ref 1 & ref 2 & ref 3 & ref 4 & ref 5 & medoid & EVR & $1-$ECS", rows,
                       "llcccccccc"))
    rows = ["%s & %s & %s & %s & %s \\\\" % (FN[r.task_family], f3(r._2), f3(r._3), f3(r._4), f3(r._5)) for r in lag.itertuples()]
    S.append(longtable("Mean TF--IDF similarity between repetitions $i<j$ as a function of the lag $j-i$. Drift would appear as similarity decreasing with lag.",
                       "tab:S5a", "Task family & lag 1 & lag 2 & lag 3 & lag 4", rows, "lcccc"))
    # S5: repeticiones y estabilidad de respuesta
    k = pd.read_csv(R / "tfidf/repetition_sensitivity.csv")
    rows = ["%d & %s & %d & %.3f & %.3f & %s & %.0f\\%% \\\\" % (r.k, r.model_id, r.n_subsets, r.rho_min, r.rho_mean, fp(r.KW_p_max),
                                                               100 * r.TC_highest_share) for r in k.itertuples()]
    S.append(longtable("Sensitivity of lexical ECS to the number of repetitions $k$: all subsets of $k$ of the five repetitions. $\\rho$: Spearman correlation with the five-repetition ECS over the 200 prompt--model observations; $p$: largest Kruskal--Wallis $p$ across subsets; last column: share of subsets in which text classification has the highest mean ECS.",
                       "tab:S5", "$k$ & Model & Subsets & $\\rho_{\\min}$ & $\\bar\\rho$ & $p_{\\max}$ & TC highest", rows, "rlrcccr"))
    st = pd.read_csv(R / "tfidf/answer_stability.csv")
    rows = ["%s & %s & %s & %d & %s & %s & %s & %s \\\\" % (FN[r.task_family], r.model_id, "stable" if r.answer_stable else "changed",
                                                         r.n, f3(r.ECS), f3(r.EVR), f3(r.EDI), f3(r.accuracy)) for r in st.itertuples()]
    S.append(longtable("Lexical metrics by final-answer stability across the five repetitions (closed-label tasks). Accuracy: share of repetitions matching the reference label, reported only as context.",
                       "tab:S5b", "Task family & Model & Final answer & $n$ & ECS & EVR & EDI & Accuracy", rows, "llcrcccc"))
    # S8: control de vocabulario y longitud
    vc = pd.read_csv(R / "tfidf/vocab_length_control.csv")
    g = vc.groupby(["model_id", "task_family"]).agg(words=("words", "mean"), share=("share_prompt_words", "mean"),
                                                    ECS=("ECS", "mean"), ECSc=("ECS_ctrl", "mean")).reset_index()
    rows = ["%s & %s & %.1f & %.0f\\%% & %s & %s \\\\" % (r.model_id, FN[r.task_family], r.words, 100 * r.share, f3(r.ECS), f3(r.ECSc))
            for r in g.itertuples()]
    S.append(longtable("Influence of vocabulary taken from the prompt and of explanation length. Prompt words: share of content words in the explanation that also occur in the prompt. ECS without prompt words: lexical ECS recomputed after removing from each explanation every word that occurs in its own prompt (input, template and label names). Kruskal--Wallis tests of the family effect on this ECS: $p=0.0015$ (gpt-5.4) and $p=3.2\\times10^{-10}$ (gpt-5.4-mini). In a rank regression of ECS on task family and mean explanation length, the family effect remained significant ($p<10^{-11}$ for both models) and length did not ($p=0.39$ and 0.28).",
                       "tab:S8", "Model & Task family & Words & Prompt words & ECS & ECS without prompt words", rows, "llrrcc"))
    # S9: casos completos
    d = pd.read_csv(AUD / "03_model_outputs/normalized/openai_multimodel/openai_multimodel_full_normalized_outputs_v1.csv")
    rows = []
    for lab_, c, m, _ in CASES:
        g = d[(d.case_id == c) & (d.model_id == m)].sort_values("repetition")
        pr = bench.loc[bench.case_id == c, "input_context"].iloc[0]
        rows.append("\\multicolumn{4}{p{14.6cm}}{\\textit{Case %s (%s, %s). Input:} %s} \\\\" % (lab_, c, m, tex_escape(pr.replace("\ufffd", "'"))))
        for r in g.itertuples():
            rows.append("%s & %d & %s & %s \\\\" % (lab_, r.repetition, tex_escape(short(r.final_answer, 25).replace(" \\ldots", "")) + (" \\ldots" if len(str(r.final_answer).split()) > 25 else ""), tex_escape(r.explanation.replace("\ufffd", "'"))))
        rows.append("\\midrule")
    S.append("{\\scriptsize\n" + longtable("Input content, final answers (first 25 words) and explanations of the three representative cases. The input is inserted in the task template and the shared output instruction described in the main text.", "tab:S9",
                                          "Case & Rep. & Final answer & Explanation", rows[:-1], "llp{3.2cm}p{9.6cm}") + "}\n")
    # S10: validacion externa contra juicios humanos
    ev = pd.read_csv(R / "validacion_externa/external_validation.csv")
    DS = {"stsb": "STS-B", "sick": "SICK", "paws": "PAWS"}
    MS = {"tfidf": "TF--IDF", "mpnet": "mpnet", "bge": "bge", "nli": "NLI (bidirectional)"}
    rows = ["%s & %s & %s & %s [%s, %s] \\\\" % (DS[r.dataset], MS[r.measure], r.statistic, f3(r.value), f3(r.lo), f3(r.hi))
            for r in ev.itertuples()]
    S.append(longtable("Agreement of the measures used in the article with published human judgements (Supplementary Text S1). Spearman $\\rho$ with human similarity (STS-B, 0--5) or relatedness (SICK, 1--5); AUC for separating human-labelled paraphrases from non-paraphrases (PAWS) and equivalent from contradictory pairs (SICK); agreement of the bidirectional NLI rule with the human bidirectional labels of SICK. Brackets: 95\\% bootstrap intervals (1,000 resamples of pairs).",
                       "tab:S10", "Dataset & Measure & Statistic & Value [95\\% CI]", rows, "llll"))
    ec = pd.read_csv(R / "validacion_externa/external_validation_by_class.csv")
    rows = ["%s & %s & %d & %s & %s & %s & %s & %s \\\\" % (DS[r.dataset], r.human_class, r.n, f3(r.tfidf), f3(r.mpnet), f3(r.bge),
                                                          f3(r.nli_equivalent), f3(r.nli_contradiction)) for r in ec.itertuples()]
    S.append(longtable("Mean similarity and share of NLI classes by human label in SICK (bidirectional human labels) and PAWS.",
                       "tab:S11", "Dataset & Human label & $n$ & TF--IDF & mpnet & bge & NLI equiv. & NLI contr.", rows, "llrccccc"))
    (LAT / "supplementary_tables.tex").write_text("\n".join(S), encoding="utf-8")


if __name__ == "__main__":
    tab1()
    tab2()
    tab3()
    supplementary()
    print("ok")
