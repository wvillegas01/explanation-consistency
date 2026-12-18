"""Revisor 2 (2.12): influencia del vocabulario compartido y de la longitud en las diferencias entre familias.
  A. ECS lexico tras eliminar de cada explicacion las palabras que aparecen en su propio prompt
     (texto de entrada, plantilla y nombres de las categorias/resultados): mide la similitud que no procede de copiar la entrada.
  B. Efecto de la familia controlando la longitud media de la explicacion (regresion sobre rangos).
Salida: resultados/tfidf/vocab_length_control.csv y resumen_control.md
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r1_01_tfidf_robustez import FAMS, MODELS, ecs, holm  # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402

BASE = Path(__file__).resolve().parents[2]
AUD = BASE / "auditoria"
OUT = BASE / "revision_1/resultados/tfidf"
TOK = re.compile(r"(?u)\b\w\w+\b")


def main():
    d = pd.read_csv(AUD / "03_model_outputs/normalized/openai_multimodel/openai_multimodel_full_normalized_outputs_v1.csv")
    b = pd.read_csv(AUD / "02_prompt_benchmark/final/explanation_consistency_prompt_benchmark_v1.csv")
    prompt_vocab = {r.case_id: set(TOK.findall(str(r.final_prompt).lower())) for r in b.itertuples()}
    d["explanation"] = d.explanation.fillna("").astype(str)
    d["expl_ctrl"] = [" ".join(w for w in TOK.findall(e.lower()) if w not in prompt_vocab[c])
                      for e, c in zip(d.explanation, d.case_id)]
    def share(e, c):
        w = [t for t in TOK.findall(e.lower()) if t not in ENGLISH_STOP_WORDS]
        return float(np.mean([t in prompt_vocab[c] for t in w])) if w else np.nan
    d["share_prompt_words"] = [share(e, c) for e, c in zip(d.explanation, d.case_id)]
    X = TfidfVectorizer(lowercase=True, stop_words="english", max_features=10000).fit_transform(d.expl_ctrl)
    pos = {ix: p for p, ix in enumerate(d.index)}
    rows = []
    for (c, m), g in d.sort_values("repetition").groupby(["case_id", "model_id"]):
        S = cosine_similarity(X[[pos[i] for i in g.index]])
        rows.append({"case_id": c, "model_id": m, "task_family": g.task_family.iloc[0], "ECS_ctrl": ecs(S),
                     "share_prompt_words": g.share_prompt_words.mean(),
                     "words": g.explanation.str.split().str.len().mean()})
    cm = pd.DataFrame(rows)
    full = pd.read_csv(OUT / "case_metrics_tfidf_r1.csv")[["case_id", "model_id", "ECS"]]
    cm = cm.merge(full, on=["case_id", "model_id"])
    cm.to_csv(OUT / "vocab_length_control.csv", index=False)

    L = ["# Control de vocabulario y longitud", ""]
    means = cm.groupby(["model_id", "task_family"])[["share_prompt_words", "ECS", "ECS_ctrl", "words"]].mean().round(3)
    L += [means.to_markdown(), ""]
    tests = []
    for m in MODELS:
        s = cm[cm.model_id == m]
        H, p = stats.kruskal(*[s[s.task_family == f].ECS_ctrl for f in FAMS])
        tests.append(("KW ECS_ctrl " + m, H, p))
        # regresion sobre rangos: rango(ECS) ~ familia + rango(longitud)
        s = s.assign(rECS=stats.rankdata(s.ECS), rW=stats.rankdata(s.words))
        fit = smf.ols("rECS ~ C(task_family) + rW", data=s).fit()
        red = smf.ols("rECS ~ rW", data=s).fit()
        F, pF, _ = fit.compare_f_test(red)
        tests.append(("Familia | longitud (rangos) " + m, F, pF))
        tests.append(("  coef rango longitud " + m, fit.params["rW"], fit.pvalues["rW"]))
    T = pd.DataFrame(tests, columns=["test", "stat", "p"])
    L += [T.to_markdown(index=False), "",
          "rho(ECS, ECS_ctrl) = %.3f" % stats.spearmanr(cm.ECS, cm.ECS_ctrl)[0]]
    (OUT / "resumen_control.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
