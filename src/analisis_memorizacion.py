"""Cruce de memorización y conocimiento con los aciertos del clasificador (solo CPU).

Pregunta: ¿el clasificador acierta más en las noticias que el modelo "reconoce"?

  - `margen` = logit_diff x (+1 si Fake, -1 si True): positivo = acierto, y cuanto más alto, más
    seguro. Es la variable a explicar.
  - Variables de reconocimiento (más alto = más reconocido): `rec_mink`, `rec_zlib_ratio`... de
    `memorization.py`, y `familiaridad` / `cree_cierto` de `conocimiento.py`.

Se mira por clase además de en conjunto: si el reconocimiento se correlaciona con la etiqueta (por
ejemplo, si las True vienen de medios grandes y el modelo las reconoce más), la correlación global
mezclaría memorización con la propia clase.
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

import evaluation as ev
import memorization as mz


def margin(scores: pd.DataFrame) -> pd.Series:
    return scores["logit_diff"] * np.where(scores["label"] == 1, 1.0, -1.0)


def merge(clf: pd.DataFrame, memo: "pd.DataFrame | None" = None, conoce: "pd.DataFrame | None" = None,
          ocurrio: "pd.DataFrame | None" = None) -> pd.DataFrame:
    """Una fila por noticia: puntuación del clasificador + medidas, unidas por `Id`.

    Cada tabla debe traer un solo conjunto (los `Id` del control se repiten con los de dev).
    """
    df = clf[["Id", "label", "logit_diff"]].dropna(subset=["logit_diff"]).copy()
    df["margen"] = margin(df)
    df["acierto"] = (ev.decide_threshold(df["logit_diff"], 0.0) == df["label"]).astype(int)
    extra = []
    if memo is not None:
        r = mz.recognition(memo)
        cols = [c for c in ("n_marcadores", "n_tokens") if c in r] + [c for c in r if c.startswith("rec_")]
        extra.append(r[["Id"] + cols])
    for k, d in (("familiaridad", conoce), ("cree_cierto", ocurrio)):
        if d is not None:
            extra.append(d[["Id", "logit_si"]].rename(columns={"logit_si": k}))
    for e in extra:
        if e["Id"].duplicated().any():
            raise ValueError("Ids repetidos: pasa un solo conjunto por tabla")
        df = df.merge(e, on="Id", how="left")
    return df


def _partial_spearman(x, y, z):
    """Spearman de x e y quitando lo que explica z (residuos de los rangos). p aproximado."""
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    res = [r - np.polyval(np.polyfit(rz, r, 1), rz) for r in (rx, ry)]
    return pearsonr(*res)


def correlations(df: pd.DataFrame, cols, target: str = "margen", control: str = "n_marcadores") -> pd.DataFrame:
    """Spearman de cada variable con `target`: todas las noticias, solo Fake y solo True.

    Con `control` presente y variable, añade la correlación parcial controlando por él.
    """
    rows = []
    for c in cols:
        if c not in df:
            continue
        grupos = [("todas", df)] + [("Fake" if y == 1 else "True", g) for y, g in df.groupby("label")]
        for nombre, g in grupos:
            g = g.dropna(subset=[c, target])
            if len(g) < 5:
                continue
            rho, p = spearmanr(g[c], g[target])
            row = {"variable": c, "grupo": nombre, "n": len(g), "rho": rho, "p": p}
            if control in g and g[control].nunique() > 1 and control != c:
                row["rho_parcial"], row["p_parcial"] = _partial_spearman(g[c], g[target], g[control])
            rows.append(row)
    return pd.DataFrame(rows)


def by_quantile(df: pd.DataFrame, col: str, q: int = 4, n_boot: int = 2000) -> pd.DataFrame:
    """Métricas del clasificador (umbral 0) en cada cuantil de `col`, con IC por bootstrap."""
    d = df.dropna(subset=[col]).copy()
    d["cuantil"] = pd.qcut(d[col].rank(method="first"), q, labels=[f"Q{i + 1}" for i in range(q)])
    rows = []
    for nombre, g in d.groupby("cuantil", observed=True):
        y, s = g["label"].to_numpy(int), g["logit_diff"].to_numpy(float)
        pred = ev.decide_threshold(s, 0.0)
        m = ev.evaluate_full(y, pred, s)
        ci = ev.bootstrap_ci(y, pred, s, n_boot=n_boot)
        rows.append({"variable": col, "cuantil": nombre, "desde": g[col].min(), "hasta": g[col].max(),
                     "n": len(g), "pct_fake": y.mean(), "accuracy": m["accuracy"], "f1_fake": m["f1_fake"],
                     "auc": m.get("auc", np.nan), "auc_inf": ci.get("auc", (np.nan,) * 2)[0],
                     "auc_sup": ci.get("auc", (np.nan,) * 2)[1], "margen_mediano": g["margen"].median()})
    return pd.DataFrame(rows)


def claim_auc(know: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """Por conjunto y pregunta: AUC de -logit_si como clasificador Fake (solo con las dos clases),
    media de logit_si, % "Sí" y masa en el formato pedido (`p_formato`, ~1 si responde Sí/No)."""
    rows = []
    for (s, preg), g in know.dropna(subset=["logit_si"]).groupby(["set", "pregunta"]):
        row = {"set": s, "pregunta": preg, "n": len(g), "logit_si_medio": g["logit_si"].mean(),
               "pct_si": (g["logit_si"] > 0).mean(), "p_formato": g["p_formato"].mean()}
        y = g["label"].to_numpy()
        if set(np.unique(y)) == {0, 1}:
            sc = -g["logit_si"].to_numpy(float)
            ci = ev.bootstrap_ci(y.astype(int), ev.decide_threshold(sc, 0.0), sc, n_boot=n_boot)
            row.update(auc=ev.evaluate(y.astype(int), ev.decide_threshold(sc, 0.0), sc)["auc"],
                       auc_inf=ci["auc"][0], auc_sup=ci["auc"][1])
        rows.append(row)
    return pd.DataFrame(rows)


def familiarity_vs_control(know: pd.DataFrame, corpus: str, control: str = "control",
                           pregunta: str = "conoce", label: "int | None" = 0) -> dict:
    """AUC de la familiaridad para separar el corpus del control (0,5 = le suenan igual).

    Con `label=0` se usan solo las True del corpus, que son lo comparable con un control de noticias reales.
    """
    from sklearn.metrics import roc_auc_score
    d = know[(know["pregunta"] == pregunta) & know["set"].isin([corpus, control])].dropna(subset=["logit_si"])
    if label is not None:
        d = d[(d["set"] == control) | (d["label"] == label)]
    y = (d["set"] == corpus).astype(int)
    if y.nunique() < 2:
        return {}
    return {"corpus": corpus, "pregunta": pregunta, "n_corpus": int(y.sum()), "n_control": int((1 - y).sum()),
            "auc": roc_auc_score(y, d["logit_si"])}
