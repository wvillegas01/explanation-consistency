"""Ronda 1 de revision (PeerJ CS 142849): robustez del analisis TF-IDF.

Responde a R1/R2 sin nuevas llamadas a la API:
  A. Recalcula ECS/EVR/EDI (TF-IDF) y comprueba que coinciden con las metricas publicadas.
  B. Estabilidad de la respuesta final (TC y SD) y metricas en casos estables vs. cambiantes.
  C. Estadistica que respeta el emparejamiento por prompt, con Holm, tamanos de efecto e IC bootstrap.
  D. Sensibilidad del EDI a la respuesta de referencia y de EVR al orden; prueba de deriva temporal.
  E. Sensibilidad al numero de repeticiones (k = 2, 3, 4, 5).
  F. Covariables de formato (longitud, vocabulario) por familia.
Salidas: revision_1/resultados/tfidf/*.csv y resumen_tfidf.md
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(__file__).resolve().parents[2]
AUD = BASE / "auditoria"
NORM = AUD / "03_model_outputs/normalized/openai_multimodel/openai_multimodel_full_normalized_outputs_v1.csv"
STATUS = AUD / "03_model_outputs/raw/openai_multimodel/openai_multimodel_latest_status_v1.csv"
OLD_CASE = AUD / "04_metrics/metric_tables/openai_multimodel/openai_multimodel_full_case_metrics_v1.csv"
OUT = BASE / "revision_1/resultados/tfidf"
OUT.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(20261217)
NBOOT = 5000
FAMS = ["open_ended_reasoning", "text_classification", "structured_decision_support"]
MODELS = ["gpt-5.4", "gpt-5.4-mini"]
METRICS = ["ECS", "EVR", "EDI"]


# ---------------------------------------------------------------- metricas
def ecs(S):
    n = S.shape[0]
    return float(np.mean([S[i, j] for i, j in itertools.combinations(range(n), 2)]))


def evr(S, order=None):
    o = list(range(S.shape[0])) if order is None else list(order)
    return float(np.mean([1 - S[o[i], o[i + 1]] for i in range(len(o) - 1)]))


def edi(S, ref=0):
    return float(np.mean([1 - S[ref, i] for i in range(S.shape[0]) if i != ref]))


def similarity_blocks(df, vec_matrix):
    """Devuelve {(case, model): S (5x5)} ordenado por repeticion."""
    pos = {ix: p for p, ix in enumerate(df.index)}
    out = {}
    for (c, m), g in df.sort_values("repetition").groupby(["case_id", "model_id"]):
        idx = [pos[i] for i in g.index]
        out[(c, m)] = cosine_similarity(vec_matrix[idx])
    return out


# ---------------------------------------------------------------- estadistica
def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def epsilon_sq(H, n, k):
    return (H - k + 1) / (n - k)


def kw_with_ci(values_by_group):
    H, p = stats.kruskal(*values_by_group)
    n = sum(len(v) for v in values_by_group)
    k = len(values_by_group)
    boots = []
    for _ in range(2000):
        bs = [RNG.choice(v, len(v), replace=True) for v in values_by_group]
        try:
            hb, _ = stats.kruskal(*bs)
            boots.append(epsilon_sq(hb, n, k))
        except ValueError:
            pass
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return H, p, epsilon_sq(H, n, k), lo, hi


def cliffs_delta(a, b):
    a = np.asarray(a)[:, None]
    b = np.asarray(b)[None, :]
    return float(((a > b).sum() - (a < b).sum()) / (a.size * b.size))


def cliffs_ci(a, b):
    bs = [cliffs_delta(RNG.choice(a, len(a)), RNG.choice(b, len(b))) for _ in range(2000)]
    return np.percentile(bs, [2.5, 97.5])


def paired_rank_biserial(d):
    d = np.asarray(d)
    d = d[d != 0]
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def paired_boot(d):
    d = np.asarray(d)
    means, rbs = [], []
    for _ in range(NBOOT):
        s = RNG.choice(d, len(d), replace=True)
        means.append(s.mean())
        if np.any(s != 0):
            rbs.append(paired_rank_biserial(s))
    return np.percentile(means, [2.5, 97.5]), np.percentile(rbs, [2.5, 97.5])


# ---------------------------------------------------------------- main
def main():
    df = pd.read_csv(NORM)
    df["explanation"] = df["explanation"].fillna("").astype(str)
    vec = TfidfVectorizer(lowercase=True, stop_words="english", max_features=10000)
    X = vec.fit_transform(df["explanation"])
    blocks = similarity_blocks(df, X)
    meta = df.drop_duplicates(["case_id", "model_id"]).set_index(["case_id", "model_id"])

    # A. metricas y verificacion -------------------------------------------
    rows = []
    for (c, m), S in blocks.items():
        refs = [edi(S, r) for r in range(5)]
        medoid = int(np.argmax(S.sum(axis=1)))
        perms = list(itertools.permutations(range(5)))
        rows.append({
            "case_id": c, "model_id": m, "task_family": meta.loc[(c, m), "task_family"],
            "ECS": ecs(S), "EVR": evr(S), "EDI": edi(S, 0),
            **{"EDI_ref%d" % (r + 1): refs[r] for r in range(5)},
            "EDI_medoid": edi(S, medoid), "EDI_ref_range": max(refs) - min(refs),
            "EVR_perm_mean": float(np.mean([evr(S, p) for p in perms])),
            "EVR_perm_min": float(min(evr(S, p) for p in perms)),
            "EVR_perm_max": float(max(evr(S, p) for p in perms)),
        })
    cm = pd.DataFrame(rows)
    old = pd.read_csv(OLD_CASE).set_index(["case_id", "model_id"])
    chk = cm.set_index(["case_id", "model_id"]).join(old[METRICS], rsuffix="_pub")
    maxdiff = {k: float((chk[k] - chk[k + "_pub"]).abs().max()) for k in METRICS}
    cm.to_csv(OUT / "case_metrics_tfidf_r1.csv", index=False)

    # B. estabilidad de la respuesta final ---------------------------------
    def norm_label(s):
        return str(s).strip().strip(".").lower()
    ans = []
    for (c, m), g in df.groupby(["case_id", "model_id"]):
        fam = g.task_family.iloc[0]
        if fam == "open_ended_reasoning":
            n_lab, acc = np.nan, np.nan
        else:
            labs = g.final_answer.map(norm_label)
            n_lab = labs.nunique()
            acc = float((labs == norm_label(g.expected_output.iloc[0])).mean())
        ans.append({"case_id": c, "model_id": m, "task_family": fam,
                    "n_distinct_answers": n_lab, "answer_stable": (n_lab == 1) if n_lab == n_lab else np.nan,
                    "accuracy_vs_expected": acc,
                    "expl_words_mean": g.explanation.str.split().str.len().mean(),
                    "expl_types_mean": g.explanation.map(lambda t: len(set(t.lower().split()))).mean()})
    ansdf = pd.DataFrame(ans)
    cm = cm.merge(ansdf, on=["case_id", "model_id", "task_family"])
    stab = (cm[cm.task_family != "open_ended_reasoning"]
            .groupby(["task_family", "model_id", "answer_stable"])
            .agg(n=("case_id", "count"), ECS=("ECS", "mean"), EVR=("EVR", "mean"), EDI=("EDI", "mean"),
                 accuracy=("accuracy_vs_expected", "mean")).reset_index())
    stab.to_csv(OUT / "answer_stability.csv", index=False)
    # analisis restringido a casos con respuesta estable
    stable_only = cm[(cm.task_family == "open_ended_reasoning") | (cm.answer_stable == True)]  # noqa: E712

    # C. estadistica emparejada --------------------------------------------
    tests = []
    # C1. Kruskal-Wallis por modelo (100 prompts independientes cada uno)
    for m in MODELS:
        for met in METRICS:
            sub = cm[cm.model_id == m]
            H, p, e2, lo, hi = kw_with_ci([sub[sub.task_family == f][met].values for f in FAMS])
            tests.append(dict(family="task_family", test="Kruskal-Wallis", scope=m, metric=met,
                              n=len(sub), stat=H, p=p, effect="epsilon2", es=e2, es_lo=lo, es_hi=hi))
    # C2. Kruskal-Wallis sobre la media por prompt (une modelos sin duplicar el prompt)
    wide = cm.pivot_table(index=["case_id", "task_family"], columns="model_id", values=METRICS)
    for met in METRICS:
        avg = ((wide[(met, MODELS[0])] + wide[(met, MODELS[1])]) / 2).reset_index()
        avg.columns = ["case_id", "task_family", "v"]
        H, p, e2, lo, hi = kw_with_ci([avg[avg.task_family == f].v.values for f in FAMS])
        tests.append(dict(family="task_family", test="Kruskal-Wallis", scope="prompt mean of both models",
                          metric=met, n=len(avg), stat=H, p=p, effect="epsilon2", es=e2, es_lo=lo, es_hi=hi))
    # C3. Interaccion modelo x tarea: diferencias por prompt comparadas entre familias
    for met in METRICS:
        d = (wide[(met, MODELS[1])] - wide[(met, MODELS[0])]).reset_index()
        d.columns = ["case_id", "task_family", "v"]
        H, p, e2, lo, hi = kw_with_ci([d[d.task_family == f].v.values for f in FAMS])
        tests.append(dict(family="interaction", test="Kruskal-Wallis on paired differences", scope="mini - gpt-5.4",
                          metric=met, n=len(d), stat=H, p=p, effect="epsilon2", es=e2, es_lo=lo, es_hi=hi))
    # C4. Wilcoxon emparejado por familia
    for f in FAMS:
        for met in METRICS:
            w = wide.xs(f, level="task_family")
            d = (w[(met, MODELS[1])] - w[(met, MODELS[0])]).values
            W, p = stats.wilcoxon(d)
            (mlo, mhi), (rlo, rhi) = paired_boot(d)
            tests.append(dict(family="model_within_family", test="Wilcoxon signed-rank", scope=f, metric=met,
                              n=len(d), stat=W, p=p, mean_diff=d.mean(), diff_lo=mlo, diff_hi=mhi,
                              effect="rank-biserial", es=paired_rank_biserial(d), es_lo=rlo, es_hi=rhi))
    # C5. post hoc entre familias (por modelo), Mann-Whitney + Cliff
    for m in MODELS:
        sub = cm[cm.model_id == m]
        for met in METRICS:
            for a, b in itertools.combinations(FAMS, 2):
                xa, xb = sub[sub.task_family == a][met].values, sub[sub.task_family == b][met].values
                U, p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
                lo, hi = cliffs_ci(xa, xb)
                tests.append(dict(family="posthoc_families", test="Mann-Whitney U", scope="%s: %s vs %s" % (m, a, b),
                                  metric=met, n=len(xa) + len(xb), stat=U, p=p, effect="Cliff delta",
                                  es=cliffs_delta(xa, xb), es_lo=lo, es_hi=hi))
    T = pd.DataFrame(tests)
    T["p_holm"] = np.nan
    for fam_name, g in T.groupby("family"):
        T.loc[g.index, "p_holm"] = holm(g.p.values)
    T.to_csv(OUT / "inferential_paired_holm.csv", index=False)

    # C6. mismas pruebas Wilcoxon solo con respuestas estables
    rows_s = []
    wide_s = stable_only.pivot_table(index=["case_id", "task_family"], columns="model_id", values=METRICS).dropna()
    for f in FAMS:
        w = wide_s.xs(f, level="task_family")
        for met in METRICS:
            d = (w[(met, MODELS[1])] - w[(met, MODELS[0])]).values
            W, p = stats.wilcoxon(d)
            rows_s.append(dict(scope=f, metric=met, n_pairs=len(d), mean_diff=d.mean(), W=W, p=p,
                               rank_biserial=paired_rank_biserial(d)))
        # familia con modelos promediados
    S_ = pd.DataFrame(rows_s)
    S_["p_holm"] = holm(S_.p.values)
    fam_means_s = stable_only.groupby(["model_id", "task_family"])[METRICS].mean().reset_index()
    S_.to_csv(OUT / "wilcoxon_stable_answers_only.csv", index=False)
    fam_means_s.to_csv(OUT / "family_means_stable_answers_only.csv", index=False)

    # D. sensibilidad del EDI y orden; deriva temporal -----------------------
    ref_cols = ["EDI_ref%d" % r for r in range(1, 6)] + ["EDI_medoid", "EVR", "EVR_perm_mean", "ECS"]
    refsum = cm.groupby(["model_id", "task_family"])[ref_cols].mean().reset_index()
    refsum["one_minus_ECS"] = 1 - refsum["ECS"]
    refsum.to_csv(OUT / "edi_reference_sensitivity.csv", index=False)
    # ranking de familias identico para cada referencia?
    rank_stable = {}
    for m in MODELS:
        r = refsum[refsum.model_id == m].set_index("task_family")
        orders = {c: tuple(r[c].sort_values().index) for c in ref_cols if c != "ECS"}
        rank_stable[m] = len(set(orders.values())) == 1
    # deriva temporal: similitud con la 1.a respuesta vs desfase; tendencia por repeticion
    lag_rows = []
    for (c, m), S in blocks.items():
        fam = meta.loc[(c, m), "task_family"]
        for i, j in itertools.combinations(range(5), 2):
            lag_rows.append({"case_id": c, "model_id": m, "task_family": fam, "i": i + 1, "j": j + 1,
                             "lag": j - i, "sim": S[i, j]})
    lag = pd.DataFrame(lag_rows)
    lag_summary = lag.groupby(["task_family", "lag"]).sim.mean().unstack()
    # por caso: pendiente de sim(1,j) frente a j; prueba de que la mediana de pendientes = 0
    slopes = []
    for (c, m), g in lag[lag.i == 1].groupby(["case_id", "model_id"]):
        slopes.append(np.polyfit(g.j, g.sim, 1)[0])
    slope_W, slope_p = stats.wilcoxon(slopes)
    # pendiente con el desfase usando todos los pares (si hay deriva, sim cae con el lag)
    lag_slopes = []
    for (c, m), g in lag.groupby(["case_id", "model_id"]):
        lag_slopes.append(np.polyfit(g.lag, g.sim, 1)[0])
    lagslope_W, lagslope_p = stats.wilcoxon(lag_slopes)
    lag_summary.to_csv(OUT / "similarity_by_lag.csv")

    # orden temporal real de las peticiones
    st = pd.read_csv(STATUS, usecols=["run_id", "request_timestamp", "response_timestamp"])
    st = st[st.run_id.str.startswith("full__")]
    st["request_timestamp"] = pd.to_datetime(st.request_timestamp)
    tmeta = st.merge(df[["run_id", "case_id", "model_id", "repetition"]], on="run_id")
    span = tmeta.groupby(["case_id", "model_id"]).request_timestamp.agg(lambda s: (s.max() - s.min()).total_seconds())
    in_order = tmeta.sort_values("request_timestamp").groupby(["case_id", "model_id"]).repetition.apply(
        lambda s: list(s) == sorted(s)).mean()

    # E. sensibilidad al numero de repeticiones ------------------------------
    krows = []
    for k in [2, 3, 4, 5]:
        subsets = list(itertools.combinations(range(5), k))
        for sidx, sub in enumerate(subsets):
            vals = []
            for (c, m), S in blocks.items():
                Ss = S[np.ix_(sub, sub)]
                vals.append({"case_id": c, "model_id": m, "task_family": meta.loc[(c, m), "task_family"],
                             "ECS": ecs(Ss)})
            v = pd.DataFrame(vals)
            means = v.groupby(["model_id", "task_family"]).ECS.mean()
            full = cm.set_index(["case_id", "model_id"]).ECS
            rho = stats.spearmanr(v.set_index(["case_id", "model_id"]).ECS.loc[full.index], full)[0]
            for mm in MODELS:
                vv = v[v.model_id == mm]
                H, p = stats.kruskal(*[vv[vv.task_family == f].ECS for f in FAMS])
                mo = means.loc[mm]
                krows.append({"k": k, "subset": sidx, "model_id": mm, "rho_vs_full": rho, "KW_H": H, "KW_p": p,
                              "TC_highest": mo.idxmax() == "text_classification",
                              **{"ECS_" + f: mo[f] for f in FAMS}})
    K = pd.DataFrame(krows)
    Ksum = K.groupby(["k", "model_id"]).agg(n_subsets=("subset", "count"), rho_min=("rho_vs_full", "min"),
                                            rho_mean=("rho_vs_full", "mean"), KW_p_max=("KW_p", "max"),
                                            TC_highest_share=("TC_highest", "mean"),
                                            **{"ECS_%s_min" % f: ("ECS_" + f, "min") for f in FAMS},
                                            **{"ECS_%s_max" % f: ("ECS_" + f, "max") for f in FAMS}).reset_index()
    Ksum.to_csv(OUT / "repetition_sensitivity.csv", index=False)

    # F. covariables de formato -------------------------------------------
    fmt = cm.groupby(["task_family"])[["expl_words_mean", "expl_types_mean"]].agg(["mean", "std"]).round(1)
    fmt.to_csv(OUT / "format_covariates.csv")
    # correlacion ECS ~ longitud dentro de familia
    within = []
    for f in FAMS:
        g = cm[cm.task_family == f]
        rho, p = stats.spearmanr(g.expl_words_mean, g.ECS)
        within.append({"task_family": f, "spearman_ECS_length": rho, "p": p})
    within = pd.DataFrame(within)
    within.to_csv(OUT / "ecs_length_within_family.csv", index=False)

    # ------------------------------------------------------------- resumen
    L = ["# Revision 1 - robustez TF-IDF", "",
         "Verificacion contra metricas publicadas (max |diff|): %s" % json.dumps(maxdiff), ""]
    L += ["## B. Respuesta final", "", stab.round(4).to_markdown(index=False), ""]
    L += ["Casos (caso-modelo) con respuesta cambiante: TC %d/70, SD %d/60" % (
        (cm[(cm.task_family == 'text_classification')].answer_stable == False).sum(),  # noqa: E712
        (cm[(cm.task_family == 'structured_decision_support')].answer_stable == False).sum()), ""]  # noqa: E712
    L += ["Wilcoxon solo con respuestas estables:", "", S_.round(4).to_markdown(index=False), ""]
    L += ["Medias por familia solo con respuestas estables:", "", fam_means_s.round(4).to_markdown(index=False), ""]
    show = T.copy()
    for c in ["stat", "es", "es_lo", "es_hi", "mean_diff", "diff_lo", "diff_hi"]:
        if c in show:
            show[c] = show[c].round(4)
    show["p"] = show.p.map(lambda x: "%.3g" % x)
    show["p_holm"] = show.p_holm.map(lambda x: "%.3g" % x)
    L += ["## C. Inferencia emparejada + Holm", "", show.to_markdown(index=False), ""]
    L += ["## D. EDI: referencia y orden", "", refsum.round(4).to_markdown(index=False), "",
          "Orden de familias identico con cualquier referencia: %s" % rank_stable,
          "Rango medio de EDI entre referencias (por caso): %.4f; P90 %.4f" % (
              cm.EDI_ref_range.mean(), cm.EDI_ref_range.quantile(.9)),
          "Similitud media por desfase:", "", lag_summary.round(4).to_markdown(), "",
          "Pendiente sim(1,j) vs j: mediana %.4f, Wilcoxon p = %.3g" % (np.median(slopes), slope_p),
          "Pendiente sim vs desfase (todos los pares): mediana %.4f, Wilcoxon p = %.3g" % (
              np.median(lag_slopes), lagslope_p),
          "Peticiones ejecutadas en orden de repeticion: %.3f; segundos entre 1.a y 5.a (mediana) %.0f, max %.0f" % (
              in_order, span.median(), span.max()), ""]
    L += ["## E. Numero de repeticiones (ECS)", "", Ksum.round(4).to_markdown(index=False), ""]
    L += ["## F. Formato", "", fmt.to_markdown(), "", within.round(4).to_markdown(index=False), ""]
    (OUT / "resumen_tfidf.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
