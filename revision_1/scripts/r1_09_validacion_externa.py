"""Validacion externa de las medidas contra juicios humanos publicados (R1 1.7, R2 2.15).

Se aplican las mismas representaciones del articulo (TF-IDF, all-mpnet-base-v2, bge-base-en-v1.5)
y la misma regla NLI bidireccional (nli-deberta-v3-base) a tres conjuntos etiquetados por personas:
  STS-B test (1.379 pares, similitud 0-5), SICK test (4.906 pares, relacion 1-5 y etiquetas de
  implicacion en ambas direcciones) y PAWS labeled_final test (8.000 pares, parafrasis si/no,
  con alto solapamiento lexico por construccion).
Salidas: revision_1/resultados/validacion_externa/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r1_02_embeddings_nli import EMB, embed, nli_probs  # noqa: E402

R1 = Path(__file__).resolve().parents[1]
DAT = R1 / "datos_externos"
OUT = R1 / "resultados/validacion_externa"
CACHE = OUT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20261218)
B = 1000


def load():
    st = pd.read_parquet(DAT / "stsb/data/test-00000-of-00001.parquet").rename(
        columns={"sentence1": "a", "sentence2": "b", "score": "human"})
    sk = pd.read_csv(DAT / "sick/SICK.txt", sep="\t")
    sk = sk[sk.SemEval_set == "TEST"].rename(columns={"sentence_A": "a", "sentence_B": "b",
                                                     "relatedness_score": "human"}).reset_index(drop=True)
    ab, ba = sk.entailment_AB.str.split("_").str[1], sk.entailment_BA.str.split("_").str[1]
    sk["human_class"] = np.where((ab == "contradicts") | (ba == "contradicts"), "contradiction",
                                 np.where((ab == "entails") & (ba == "entails"), "equivalent", "partial"))
    pw = pd.read_parquet(DAT / "paws/labeled_final/test-00000-of-00001.parquet").rename(
        columns={"sentence1": "a", "sentence2": "b", "label": "human"})
    return {"stsb": st, "sick": sk, "paws": pw}


def tfidf_sim(d):
    V = TfidfVectorizer(stop_words="english", max_features=10000).fit(pd.concat([d.a, d.b]))
    A, Bm = V.transform(d.a), V.transform(d.b)
    return np.asarray(A.multiply(Bm).sum(1)).ravel()


def cached(name, fn):
    p = CACHE / f"{name}.npy"
    if p.exists():
        return np.load(p, allow_pickle=False)
    x = fn()
    np.save(p, x)
    return x


def similarities(key, d):
    d = d.copy()
    d["tfidf"] = tfidf_sim(d)
    for rep, (name, pool) in EMB.items():
        ea = cached(f"{key}_{rep}_a", lambda: embed(d.a.tolist(), name, pool, bs=64))
        eb = cached(f"{key}_{rep}_b", lambda: embed(d.b.tolist(), name, pool, bs=64))
        d[rep] = (ea * eb).sum(1)
    return d


def nli_class(key, d):
    cols = ["contradiction", "entailment", "neutral"]
    pab = cached(f"{key}_nli_ab", lambda: nli_probs(d.a.tolist(), d.b.tolist(), bs=64)[cols].values)
    pba = cached(f"{key}_nli_ba", lambda: nli_probs(d.b.tolist(), d.a.tolist(), bs=64)[cols].values)
    lab = np.array(cols)
    lab_ab, lab_ba = lab[pab.argmax(1)], lab[pba.argmax(1)]
    return np.where((lab_ab == "contradiction") | (lab_ba == "contradiction"), "contradiction",
                    np.where((lab_ab == "entailment") & (lab_ba == "entailment"), "equivalent", "partial"))


def boot(fn, *arrs):
    n = len(arrs[0])
    est = fn(*arrs)
    bs = []
    for _ in range(B):
        i = RNG.integers(0, n, n)
        bs.append(fn(*[a[i] for a in arrs]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, lo, hi


def rho(x, y):
    return stats.spearmanr(x, y)[0]


def main():
    data = load()
    rows, cls_rows = [], []
    for key, d in data.items():
        print(key, len(d), flush=True)
        d = similarities(key, d)
        d["nli_class"] = nli_class(key, d)
        d.to_csv(OUT / f"pairs_{key}.csv", index=False)
        for rep in ["tfidf", "mpnet", "bge"]:
            x, y = d[rep].values, d.human.values
            if key == "paws":
                e, lo, hi = boot(lambda a, b: roc_auc_score(b, a), x, y)
                rows.append(dict(dataset=key, measure=rep, statistic="AUC paraphrase", value=e, lo=lo, hi=hi))
            else:
                e, lo, hi = boot(rho, x, y)
                rows.append(dict(dataset=key, measure=rep, statistic="Spearman rho", value=e, lo=lo, hi=hi))
        if key == "paws":
            eq = (d.nli_class == "equivalent").astype(int).values
            y = d.human.values
            e, lo, hi = boot(lambda a, b: roc_auc_score(b, a), eq, y)
            rows.append(dict(dataset=key, measure="nli", statistic="AUC paraphrase", value=e, lo=lo, hi=hi))
            for nm, f in [("precision equivalent", lambda a, b: b[a == 1].mean()),
                          ("recall equivalent", lambda a, b: a[b == 1].mean())]:
                e, lo, hi = boot(f, eq, y)
                rows.append(dict(dataset=key, measure="nli", statistic=nm, value=e, lo=lo, hi=hi))
            for lab in [0, 1]:
                s = d[d.human == lab]
                cls_rows.append(dict(dataset=key, human_class="paraphrase" if lab else "not paraphrase", n=len(s),
                                     tfidf=s.tfidf.mean(), mpnet=s.mpnet.mean(), bge=s.bge.mean(),
                                     nli_equivalent=(s.nli_class == "equivalent").mean(),
                                     nli_contradiction=(s.nli_class == "contradiction").mean()))
        if key == "sick":
            h, p = d.human_class.values, d.nli_class.values
            e, lo, hi = boot(lambda a, b: (a == b).mean(), h, p)
            rows.append(dict(dataset=key, measure="nli", statistic="accuracy (3 classes)", value=e, lo=lo, hi=hi))
            e, lo, hi = boot(lambda a, b: cohen_kappa_score(a, b), h, p)
            rows.append(dict(dataset=key, measure="nli", statistic="Cohen kappa", value=e, lo=lo, hi=hi))
            for c in ["equivalent", "partial", "contradiction"]:
                e, lo, hi = boot(lambda a, b: (b[a == c] == c).mean(), h, p)
                rows.append(dict(dataset=key, measure="nli", statistic=f"recall {c}", value=e, lo=lo, hi=hi))
                e, lo, hi = boot(lambda a, b: (a[b == c] == c).mean(), h, p)
                rows.append(dict(dataset=key, measure="nli", statistic=f"precision {c}", value=e, lo=lo, hi=hi))
            for c in ["equivalent", "partial", "contradiction"]:
                s = d[d.human_class == c]
                cls_rows.append(dict(dataset=key, human_class=c, n=len(s), tfidf=s.tfidf.mean(), mpnet=s.mpnet.mean(),
                                     bge=s.bge.mean(), nli_equivalent=(s.nli_class == "equivalent").mean(),
                                     nli_contradiction=(s.nli_class == "contradiction").mean()))
            # contradicciones frente a equivalentes: ?separa TF-IDF el contenido opuesto?
            sub = d[d.human_class.isin(["equivalent", "contradiction"])]
            yb = (sub.human_class == "equivalent").astype(int).values
            for rep in ["tfidf", "mpnet", "bge"]:
                e, lo, hi = boot(lambda a, b: roc_auc_score(b, a), sub[rep].values, yb)
                rows.append(dict(dataset=key, measure=rep, statistic="AUC equivalent vs contradiction",
                                 value=e, lo=lo, hi=hi))
    R = pd.DataFrame(rows)
    C = pd.DataFrame(cls_rows)
    R.to_csv(OUT / "external_validation.csv", index=False)
    C.to_csv(OUT / "external_validation_by_class.csv", index=False)
    L = ["# Validacion externa contra juicios humanos", "", R.round(3).to_markdown(index=False), "",
         C.round(3).to_markdown(index=False)]
    (OUT / "resumen_validacion_externa.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
