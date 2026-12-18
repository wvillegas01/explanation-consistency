"""Validacion humana de la muestra de pares (R1 1.7, R2 2.15).
  python r1_07_codificacion_humana.py preparar  -> trabajo/codificacion/codificacion_coder1.xlsx y _coder2.xlsx (ciegas)
  python r1_07_codificacion_humana.py analizar  -> resultados/semantica/human_validation.csv y resumen_validacion_humana.md
Las hojas son ciegas: no muestran similitudes, clase NLI ni estrato; el orden es aleatorio (semilla fija).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

BASE = Path(__file__).resolve().parents[1]
SAMPLE = BASE / "resultados/semantica/manual_coding_sample.csv"
DIR = BASE / "trabajo/codificacion"
CODES = {
    "E": "Equivalent: same claims and same justification, differences only in wording or order",
    "C": "Compatible: no conflict, but different factors, evidence or emphasis are used to justify the answer",
    "O": "Different object: the explanations justify different things (e.g. content vs. format)",
    "X": "Contradiction: at least one claim in one explanation conflicts with a claim in the other",
}
MAP_NLI = {"equivalent": "E", "partial": "C", "contradiction": "X"}


def preparar():
    DIR.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(SAMPLE).reset_index().rename(columns={"index": "pair_id"})
    s = s.sample(frac=1, random_state=20261217).reset_index(drop=True)
    sheet = s[["pair_id", "task_family", "fa_i", "fa_j", "expl_i", "expl_j"]].copy()
    sheet["code_relation (E/C/O/X)"] = ""
    sheet["same_final_answer (Y/N)"] = ""
    sheet["comment"] = ""
    guide = pd.DataFrame({"code": list(CODES), "definition": list(CODES.values())})
    for k in (1, 2):
        with pd.ExcelWriter(DIR / f"codificacion_coder{k}.xlsx") as w:
            guide.to_excel(w, sheet_name="guide", index=False)
            sheet.to_excel(w, sheet_name="pairs", index=False)
    print("hojas creadas en", DIR)


def analizar():
    s = pd.read_csv(SAMPLE).reset_index().rename(columns={"index": "pair_id"})
    c = [pd.read_excel(DIR / f"codificacion_coder{k}.xlsx", sheet_name="pairs")[["pair_id", "code_relation (E/C/O/X)"]]
         .rename(columns={"code_relation (E/C/O/X)": f"coder{k}"}) for k in (1, 2)]
    d = s.merge(c[0], on="pair_id").merge(c[1], on="pair_id")
    for k in (1, 2):
        d[f"coder{k}"] = d[f"coder{k}"].astype(str).str.strip().str.upper()
    kappa = cohen_kappa_score(d.coder1, d.coder2)
    d["nli3"] = d.nli_class.map(lambda x: MAP_NLI.get(x, "C"))
    agree = d[d.coder1 == d.coder2].copy()
    agree["human3"] = agree.coder1.replace({"O": "C"})
    k_nli = cohen_kappa_score(agree.human3, agree.nli3)
    L = ["# Validacion humana de la muestra", "",
         f"Pares: {len(d)}; acuerdo entre codificadores: {np.mean(d.coder1 == d.coder2):.3f}; kappa = {kappa:.3f}",
         f"Pares con acuerdo: {len(agree)}; acuerdo con NLI (3 clases): {np.mean(agree.human3 == agree.nli3):.3f}; kappa = {k_nli:.3f}", "",
         pd.crosstab(agree.human3, agree.nli3).to_markdown(), "",
         agree.groupby("stratum").human3.value_counts().unstack(fill_value=0).to_markdown()]
    d.to_csv(BASE / "resultados/semantica/human_validation.csv", index=False)
    (BASE / "resultados/semantica/resumen_validacion_humana.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    {"preparar": preparar, "analizar": analizar}[sys.argv[1]]()
