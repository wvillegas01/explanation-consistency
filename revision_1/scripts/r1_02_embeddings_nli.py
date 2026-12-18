"""Ronda 1 de revision (PeerJ CS 142849): validacion semantica de las metricas lexicas.

  A. ECS/EVR/EDI con dos modelos de embeddings (all-mpnet-base-v2, bge-base-en-v1.5).
  B. Concordancia caso a caso con TF-IDF y repeticion de la inferencia emparejada.
  C. NLI (cross-encoder/nli-deberta-v3-base) sobre los 2.000 pares de explicaciones en ambas
     direcciones: contradiccion, equivalencia (implicacion bidireccional) y neutral.
  D. Pares donde lexico y semantica discrepan (parafrasis con bajo TF-IDF; contradiccion con alto TF-IDF).
  E. En razonamiento abierto, contradicciones entre respuestas finales (estabilidad de la respuesta).
  F. Muestra estratificada de pares para codificacion manual opcional.
Salidas: revision_1/resultados/semantica/
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r1_01_tfidf_robustez import (FAMS, METRICS, MODELS, ecs, edi, evr, holm,  # noqa: E402
                                  kw_with_ci, paired_boot, paired_rank_biserial)

BASE = Path(__file__).resolve().parents[2]
NORM = BASE / "auditoria/03_model_outputs/normalized/openai_multimodel/openai_multimodel_full_normalized_outputs_v1.csv"
TFIDF_CASES = BASE / "revision_1/resultados/tfidf/case_metrics_tfidf_r1.csv"
OUT = BASE / "revision_1/resultados/semantica"
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
torch.set_num_threads(max(1, torch.get_num_threads()))

EMB = {"mpnet": ("sentence-transformers/all-mpnet-base-v2", "mean"),
       "bge": ("BAAI/bge-base-en-v1.5", "cls")}
NLI = "cross-encoder/nli-deberta-v3-base"


@torch.no_grad()
def embed(texts, name, pooling, bs=32):
    tok = AutoTokenizer.from_pretrained(name)
    mod = AutoModel.from_pretrained(name).eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt")
        h = mod(**b).last_hidden_state
        if pooling == "cls":
            v = h[:, 0]
        else:
            m = b["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)
        out.append(torch.nn.functional.normalize(v, dim=-1).numpy())
    return np.vstack(out)


@torch.no_grad()
def nli_probs(premises, hypotheses, bs=16):
    tok = AutoTokenizer.from_pretrained(NLI)
    mod = AutoModelForSequenceClassification.from_pretrained(NLI).eval()
    labels = [mod.config.id2label[i].lower() for i in range(mod.config.num_labels)]
    out = []
    for i in range(0, len(premises), bs):
        b = tok(premises[i:i + bs], hypotheses[i:i + bs], padding=True, truncation=True, max_length=512,
                return_tensors="pt")
        out.append(torch.softmax(mod(**b).logits, -1).numpy())
        if (i // bs) % 25 == 0:
            print("  NLI %d/%d" % (i, len(premises)), flush=True)
    return pd.DataFrame(np.vstack(out), columns=labels)


def case_metrics_from(df, V):
    pos = {ix: p for p, ix in enumerate(df.index)}
    rows, blocks = [], {}
    for (c, m), g in df.sort_values("repetition").groupby(["case_id", "model_id"]):
        S = cosine_similarity(V[[pos[i] for i in g.index]])
        blocks[(c, m)] = S
        rows.append({"case_id": c, "model_id": m, "task_family": g.task_family.iloc[0],
                     "ECS": ecs(S), "EVR": evr(S), "EDI": edi(S, 0)})
    return pd.DataFrame(rows), blocks


def paired_inference(cm, label):
    rows = []
    for m in MODELS:
        sub = cm[cm.model_id == m]
        for met in METRICS:
            H, p, e2, lo, hi = kw_with_ci([sub[sub.task_family == f][met].values for f in FAMS])
            rows.append(dict(rep=label, family="task_family", scope=m, metric=met, stat=H, p=p, es=e2, es_lo=lo, es_hi=hi))
    wide = cm.pivot_table(index=["case_id", "task_family"], columns="model_id", values=METRICS)
    for met in METRICS:
        d = (wide[(met, MODELS[1])] - wide[(met, MODELS[0])]).reset_index()
        d.columns = ["case_id", "task_family", "v"]
        H, p, e2, lo, hi = kw_with_ci([d[d.task_family == f].v.values for f in FAMS])
        rows.append(dict(rep=label, family="interaction", scope="mini - gpt-5.4", metric=met, stat=H, p=p, es=e2,
                         es_lo=lo, es_hi=hi))
    for f in FAMS:
        w = wide.xs(f, level="task_family")
        for met in METRICS:
            d = (w[(met, MODELS[1])] - w[(met, MODELS[0])]).values
            W, p = stats.wilcoxon(d)
            (mlo, mhi), (rlo, rhi) = paired_boot(d)
            rows.append(dict(rep=label, family="model_within_family", scope=f, metric=met, stat=W, p=p,
                             mean_diff=d.mean(), diff_lo=mlo, diff_hi=mhi, es=paired_rank_biserial(d),
                             es_lo=rlo, es_hi=rhi))
    T = pd.DataFrame(rows)
    T["p_holm"] = np.nan
    for _, g in T.groupby("family"):
        T.loc[g.index, "p_holm"] = holm(g.p.values)
    return T


def main():
    df = pd.read_csv(NORM)
    df["explanation"] = df["explanation"].fillna("").astype(str)
    df["final_answer"] = df["final_answer"].fillna("").astype(str)
    texts = df.explanation.tolist()

    # TF-IDF (igual que el articulo) para los pares
    Xt = TfidfVectorizer(lowercase=True, stop_words="english", max_features=10000).fit_transform(texts)
    tf_cm, tf_blocks = case_metrics_from(df, Xt)

    # A-B. embeddings ---------------------------------------------------------
    all_cm = {"tfidf": tf_cm}
    blocks_all = {"tfidf": tf_blocks}
    for key, (name, pool) in EMB.items():
        print("Embeddings", key, flush=True)
        V = embed(texts, name, pool)
        cm, bl = case_metrics_from(df, V)
        all_cm[key] = cm
        blocks_all[key] = bl
    fam = pd.concat([c.assign(rep=k) for k, c in all_cm.items()])
    fam_means = fam.groupby(["rep", "model_id", "task_family"])[METRICS].mean().round(4).reset_index()
    fam_means.to_csv(OUT / "family_means_by_representation.csv", index=False)
    fam.to_csv(OUT / "case_metrics_all_representations.csv", index=False)

    conc = []
    for key in EMB:
        a = tf_cm.set_index(["case_id", "model_id"])
        b = all_cm[key].set_index(["case_id", "model_id"]).loc[a.index]
        for met in METRICS:
            rho, p = stats.spearmanr(a[met], b[met])
            conc.append({"representation": key, "metric": met, "scope": "all 200", "spearman": rho, "p": p})
            for f in FAMS:
                msk = a.task_family == f
                rho, p = stats.spearmanr(a[met][msk], b[met][msk])
                conc.append({"representation": key, "metric": met, "scope": f, "spearman": rho, "p": p})
    conc = pd.DataFrame(conc)
    conc.to_csv(OUT / "concordance_tfidf_vs_embeddings.csv", index=False)
    inf = pd.concat([paired_inference(all_cm[k], k) for k in ["tfidf", "mpnet", "bge"]])
    inf.to_csv(OUT / "inferential_by_representation.csv", index=False)

    # C. NLI sobre pares de explicaciones --------------------------------------
    pair_rows = []
    g_index = {k: g.sort_values("repetition") for k, g in df.groupby(["case_id", "model_id"])}
    for (c, m), g in g_index.items():
        ex = g.explanation.tolist()
        for i, j in itertools.combinations(range(5), 2):
            pair_rows.append({"case_id": c, "model_id": m, "task_family": g.task_family.iloc[0],
                              "rep_i": i + 1, "rep_j": j + 1, "expl_i": ex[i], "expl_j": ex[j],
                              "fa_i": g.final_answer.iloc[i], "fa_j": g.final_answer.iloc[j],
                              "sim_tfidf": tf_blocks[(c, m)][i, j],
                              "sim_mpnet": blocks_all["mpnet"][(c, m)][i, j],
                              "sim_bge": blocks_all["bge"][(c, m)][i, j]})
    P = pd.DataFrame(pair_rows)
    print("NLI explicaciones: %d pares x 2 direcciones" % len(P), flush=True)
    ab = nli_probs(P.expl_i.tolist(), P.expl_j.tolist())
    ba = nli_probs(P.expl_j.tolist(), P.expl_i.tolist())
    for lab in ab.columns:
        P["p_%s_ij" % lab] = ab[lab].values
        P["p_%s_ji" % lab] = ba[lab].values
    lab_ij = ab.idxmax(axis=1).values
    lab_ji = ba.idxmax(axis=1).values
    P["contradiction"] = (lab_ij == "contradiction") | (lab_ji == "contradiction")
    P["equivalent"] = (lab_ij == "entailment") & (lab_ji == "entailment")
    P["one_way_entail"] = ((lab_ij == "entailment") | (lab_ji == "entailment")) & ~P.equivalent & ~P.contradiction
    P["nli_class"] = np.where(P.contradiction, "contradiction",
                              np.where(P.equivalent, "equivalent",
                                       np.where(P.one_way_entail, "one-way entailment", "neutral")))

    # E. respuestas finales en razonamiento abierto
    oe = P[P.task_family == "open_ended_reasoning"].copy()
    print("NLI respuestas finales OE: %d pares x 2" % len(oe), flush=True)
    fa_ab = nli_probs(oe.fa_i.tolist(), oe.fa_j.tolist())
    fa_ba = nli_probs(oe.fa_j.tolist(), oe.fa_i.tolist())
    P.loc[oe.index, "fa_contradiction"] = (fa_ab.idxmax(axis=1).values == "contradiction") | \
                                          (fa_ba.idxmax(axis=1).values == "contradiction")
    P.drop(columns=["expl_i", "expl_j", "fa_i", "fa_j"]).to_csv(OUT / "pairs_nli.csv", index=False)

    nli_fam = (P.groupby(["model_id", "task_family"]).nli_class.value_counts(normalize=True)
               .unstack(fill_value=0).round(4).reset_index())
    nli_fam.to_csv(OUT / "nli_class_by_family.csv", index=False)
    case_contra = P.groupby(["case_id", "model_id", "task_family"]).agg(
        contra_rate=("contradiction", "mean"), equiv_rate=("equivalent", "mean")).reset_index()
    case_contra.to_csv(OUT / "nli_case_rates.csv", index=False)
    # pruebas sobre la tasa de contradiccion por caso
    ctests = []
    for m in MODELS:
        sub = case_contra[case_contra.model_id == m]
        for met in ["contra_rate", "equiv_rate"]:
            H, p, e2, lo, hi = kw_with_ci([sub[sub.task_family == f][met].values for f in FAMS])
            ctests.append(dict(scope=m, metric=met, test="Kruskal-Wallis", stat=H, p=p, es=e2, es_lo=lo, es_hi=hi))
    ctests = pd.DataFrame(ctests)
    ctests["p_holm"] = holm(ctests.p.values)
    ctests.to_csv(OUT / "nli_rate_tests.csv", index=False)
    # relacion ECS lexico con tasa de contradiccion por caso
    j = tf_cm.merge(case_contra, on=["case_id", "model_id", "task_family"])
    rho_ec = stats.spearmanr(j.ECS, j.contra_rate)
    rho_eq = stats.spearmanr(j.ECS, j.equiv_rate)
    # similitud lexica media por clase NLI
    sim_by_class = P.groupby("nli_class")[["sim_tfidf", "sim_mpnet", "sim_bge"]].agg(["mean", "count"]).round(4)
    sim_by_class.to_csv(OUT / "similarity_by_nli_class.csv")

    # D. discrepancias lexico-semanticas ---------------------------------------
    q_tf_lo = P.sim_tfidf.quantile(0.25)
    q_tf_hi = P.sim_tfidf.quantile(0.75)
    q_em_hi = P.sim_mpnet.quantile(0.75)
    para = P[(P.sim_tfidf <= q_tf_lo) & (P.sim_mpnet >= q_em_hi)]
    hi_contra = P[(P.sim_tfidf >= q_tf_hi) & P.contradiction]
    rho_pairs = stats.spearmanr(P.sim_tfidf, P.sim_mpnet)[0]
    rho_pairs_bge = stats.spearmanr(P.sim_tfidf, P.sim_bge)[0]

    # F. muestra estratificada para codificacion manual (12 por estrato, semilla fija)
    P2 = pd.DataFrame(pair_rows)[["case_id", "model_id", "task_family", "rep_i", "rep_j", "fa_i", "fa_j", "expl_i", "expl_j"]]
    P2 = P2.join(P[["sim_tfidf", "sim_mpnet", "nli_class"]])
    P2["stratum"] = np.select(
        [P2.nli_class == "contradiction", (P2.sim_tfidf <= q_tf_lo) & (P2.sim_mpnet >= q_em_hi),
         P2.sim_tfidf >= q_tf_hi, P2.sim_tfidf <= q_tf_lo], ["contradiction", "low-lexical/high-embedding",
                                                             "high-lexical", "low-lexical"], "middle")
    sample = (P2.groupby("stratum", group_keys=False)
              .apply(lambda g: g.sample(min(12, len(g)), random_state=20261217)))
    sample["code_same_answer"] = ""
    sample["code_relation"] = ""  # paraphrase / changed justification / contradiction / other
    sample.to_csv(OUT / "manual_coding_sample.csv", index=False, encoding="utf-8-sig")

    # resumen -----------------------------------------------------------------
    L = ["# Revision 1 - validacion semantica", "",
         "## Medias por familia y representacion", "", fam_means.to_markdown(index=False), "",
         "## Concordancia TF-IDF vs embeddings (Spearman, nivel caso-modelo)", "",
         conc.round(4).to_markdown(index=False), "",
         "Concordancia a nivel de par: TF-IDF~mpnet rho = %.3f; TF-IDF~bge rho = %.3f" % (rho_pairs, rho_pairs_bge), ""]
    show = inf.copy()
    for c in ["stat", "es", "es_lo", "es_hi", "mean_diff", "diff_lo", "diff_hi"]:
        show[c] = show[c].round(4)
    show["p"] = show.p.map(lambda x: "%.3g" % x)
    show["p_holm"] = show.p_holm.map(lambda x: "%.3g" % x)
    L += ["## Inferencia emparejada por representacion", "", show.to_markdown(index=False), ""]
    L += ["## NLI (pares de explicaciones)", "", "Total: " + P.nli_class.value_counts().to_json(), "",
          nli_fam.to_markdown(index=False), "", ctests.round(4).to_markdown(index=False), "",
          "Spearman ECS(TF-IDF) ~ tasa de contradiccion: rho = %.3f, p = %.3g" % (rho_ec[0], rho_ec[1]),
          "Spearman ECS(TF-IDF) ~ tasa de equivalencia: rho = %.3f, p = %.3g" % (rho_eq[0], rho_eq[1]), "",
          "Similitud media por clase NLI:", "", sim_by_class.to_markdown(), "",
          "## Discrepancias", "",
          "Parafrasis probable (TF-IDF <= P25 y mpnet >= P75): %d pares (%.1f %%)" % (len(para), 100 * len(para) / len(P)),
          "Contradiccion con TF-IDF >= P75: %d pares (%.1f %%)" % (len(hi_contra), 100 * len(hi_contra) / len(P)),
          "por familia (parafrasis): " + para.task_family.value_counts().to_json(),
          "por familia (contradiccion alto lexico): " + hi_contra.task_family.value_counts().to_json(), "",
          "## Respuestas finales en razonamiento abierto", "",
          "Pares con contradiccion NLI entre respuestas finales: %d / %d" % (
              int(P.fa_contradiction.fillna(False).sum()), len(oe)),
          "Casos OE con al menos una contradiccion en la respuesta final: %d / 70" % (
              P[P.task_family == "open_ended_reasoning"].groupby(["case_id", "model_id"]).fa_contradiction.any().sum()),
          "", "Muestra para codificacion manual: %d pares por estrato -> %s" % (12, sample.stratum.value_counts().to_json())]
    (OUT / "resumen_semantica.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
