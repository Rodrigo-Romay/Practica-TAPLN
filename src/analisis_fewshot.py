"""Análisis de la sensibilidad del few-shot (tarea R2; solo CPU, a partir de los CSV de puntuaciones).

Preguntas:
  - ¿Cuánto varían AUC, F1 y % de predicciones Fake al cambiar los ejemplos (semilla) o su orden?
  - ¿Esa variación es mayor que la incertidumbre por muestreo (IC por bootstrap de una ejecución)?
  - ¿Qué noticias cambian de predicción? ¿El orden mueve el umbral (sesgo hacia la etiqueta del
    último ejemplo)?
  - ¿Promediar varias semillas (ensemble de prompts) mejora o estabiliza?
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import evaluation as ev
import fewshot_sensibilidad as fsens


def sequence(orden: str, k: int = fsens.K) -> str:
    """Secuencia de etiquetas (F/T) de un orden, la misma que produce `fewshot_sensibilidad.reorder`."""
    base = [(i, "", 1 - i % 2) for i in range(k)]   # F, T, F, T... como `llm.select_examples`
    return fsens.label_sequence(fsens.reorder(base, orden))


def load_runs(carpeta, split: str = "dev", clave: str = "gemma4-31b") -> pd.DataFrame:
    """Todas las ejecuciones en formato largo: nombre, seed, orden, secuencia, Id, label, logit_diff...

    En el orden de prioridad de `fewshot_sensibilidad.VARIANTES` (las desconocidas, al final)."""
    prioridad = {fsens.run_name(s, o): i for i, (s, o) in enumerate(fsens.VARIANTES)}
    ficheros = sorted(Path(carpeta).glob(f"sens_{split}_{clave}_*.csv"),
                      key=lambda p: (prioridad.get(p.stem.removeprefix(f"sens_{split}_{clave}_"), 99), p.name))
    partes = []
    for p in ficheros:
        nombre = p.stem.removeprefix(f"sens_{split}_{clave}_")
        d = pd.read_csv(p)
        meta = fsens.parse_name(nombre)
        partes.append(d.assign(nombre=nombre, seed=meta["seed"], orden=meta["orden"],
                               secuencia=sequence(meta["orden"])))
    if not partes:
        return pd.DataFrame()
    df = pd.concat(partes, ignore_index=True)
    if df.duplicated(["nombre", "Id"]).any():
        raise ValueError("Ids repetidos dentro de una ejecución")
    return df


def wide(runs: pd.DataFrame, col: str = "logit_diff") -> pd.DataFrame:
    """Una fila por noticia y una columna por ejecución (solo noticias puntuadas en todas)."""
    w = runs.pivot(index="Id", columns="nombre", values=col).dropna()
    w = w[[n for n in runs["nombre"].unique() if n in w.columns]]   # orden de las ejecuciones, no alfabético
    labels = runs.drop_duplicates("Id").set_index("Id")["label"]
    return w.assign(label=labels.reindex(w.index).to_numpy()).reset_index()


def _metrics(y, s, n_boot: int) -> dict:
    pred = ev.decide_threshold(s, 0.0)
    m = ev.evaluate_full(y, pred, s)
    ci = ev.bootstrap_ci(y, pred, s, n_boot=n_boot)
    return {"n": len(y), "auc": m.get("auc", np.nan), "auc_inf": ci["auc"][0], "auc_sup": ci["auc"][1],
            "f1_fake": m["f1_fake"], "f1_inf": ci["f1_fake"][0], "f1_sup": ci["f1_fake"][1],
            "accuracy": m["accuracy"], "pct_fake": m["pct_pred_fake"], "precision": m["precision"],
            "recall": m["recall"], "logit_medio": float(np.mean(s)), "logit_mediano": float(np.median(s))}


def metrics_table(runs: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """Métricas por ejecución (umbral 0) con IC por bootstrap. `ultimo` = etiqueta del último ejemplo."""
    filas = []
    for nombre, g in runs.groupby("nombre", sort=False):
        g = g.dropna(subset=["logit_diff"])
        sec = g["secuencia"].iloc[0]
        filas.append({"nombre": nombre, "seed": g["seed"].iloc[0], "orden": g["orden"].iloc[0], "secuencia": sec,
                      "ultimo": sec[-1], **_metrics(g["label"].to_numpy(int), g["logit_diff"].to_numpy(float), n_boot),
                      "pct_cache": g["cache"].mean() if "cache" in g else np.nan,
                      "s_noticia": g["segundos"].mean() if "segundos" in g else np.nan})
    return pd.DataFrame(filas)


def spread(tabla: pd.DataFrame, cols=("auc", "f1_fake", "accuracy", "pct_fake", "logit_medio")) -> pd.DataFrame:
    """Variación entre semillas (orden FT) y entre órdenes (semilla 42): media, desviación, mínimo y máximo.

    `ic_s42` = semiamplitud del IC 95 % por bootstrap de la ejecución congelada, como referencia de la
    incertidumbre por muestreo.
    """
    grupos = {"semillas (orden FT)": tabla[tabla["orden"] == "FT"],
              "órdenes (semilla 42)": tabla[tabla["seed"] == 42]}
    ref = tabla[(tabla["seed"] == 42) & (tabla["orden"] == "FT")]
    filas = []
    for grupo, g in grupos.items():
        for c in cols:
            fila = {"grupo": grupo, "metrica": c, "n_ejecuciones": len(g), "media": g[c].mean(),
                    "sd": g[c].std(ddof=1) if len(g) > 1 else np.nan, "min": g[c].min(), "max": g[c].max()}
            fila["rango"] = fila["max"] - fila["min"]
            inf, sup = {"auc": ("auc_inf", "auc_sup"), "f1_fake": ("f1_inf", "f1_sup")}.get(c, (None, None))
            fila["ic_s42"] = float((ref[sup] - ref[inf]).iloc[0] / 2) if inf and len(ref) else np.nan
            filas.append(fila)
    return pd.DataFrame(filas)


def pairwise(runs: pd.DataFrame) -> dict:
    """Matrices entre ejecuciones: % de noticias con distinta predicción y Spearman de logit_diff."""
    w = wide(runs)
    nombres = [c for c in w.columns if c not in ("Id", "label")]
    pred = {n: ev.decide_threshold(w[n], 0.0) for n in nombres}
    dis = pd.DataFrame([[float((pred[a] != pred[b]).mean()) for b in nombres] for a in nombres],
                       index=nombres, columns=nombres)
    rho = pd.DataFrame([[spearmanr(w[a], w[b])[0] for b in nombres] for a in nombres],
                       index=nombres, columns=nombres)
    return {"desacuerdo": dis, "spearman": rho}


def stability(runs: pd.DataFrame, nombres=None) -> pd.DataFrame:
    """Por noticia: en cuántas ejecuciones sale Fake, si es unánime y si acierta siempre o nunca."""
    w = wide(runs)
    nombres = nombres or [c for c in w.columns if c not in ("Id", "label")]
    pred = np.column_stack([ev.decide_threshold(w[n], 0.0) for n in nombres])
    acierto = pred == w["label"].to_numpy()[:, None]
    return pd.DataFrame({"Id": w["Id"], "label": w["label"], "n_ejecuciones": len(nombres),
                         "n_fake": pred.sum(1), "unanime": (pred.min(1) == pred.max(1)),
                         "aciertos": acierto.sum(1), "logit_medio": w[nombres].mean(1),
                         "logit_sd": w[nombres].std(1, ddof=1), "logit_min": w[nombres].min(1),
                         "logit_max": w[nombres].max(1)})


def stability_summary(st: pd.DataFrame) -> dict:
    n = len(st)
    return {"noticias": n, "pct_unanimes": st["unanime"].mean(),
            "pct_siempre_bien": (st["aciertos"] == st["n_ejecuciones"]).mean(),
            "pct_siempre_mal": (st["aciertos"] == 0).mean(),
            "pct_depende": ((st["aciertos"] > 0) & (st["aciertos"] < st["n_ejecuciones"])).mean(),
            "sd_logit_mediana": st["logit_sd"].median()}


def ensemble(runs: pd.DataFrame, nombres: list, n_boot: int = 2000, nombre: str = "") -> dict:
    """Media de logit_diff de varias ejecuciones como una sola puntuación (ensemble de prompts)."""
    w = wide(runs[runs["nombre"].isin(nombres)])
    s = w[nombres].mean(1).to_numpy(float)
    return {"nombre": nombre or f"media de {len(nombres)}", **_metrics(w["label"].to_numpy(int), s, n_boot)}


def compare_to(runs: pd.DataFrame, base: str, n_boot: int = 2000) -> pd.DataFrame:
    """Diferencia pareada (bootstrap) de cada ejecución frente a `base` en F1 Fake y AUC."""
    w = wide(runs)
    y = w["label"].to_numpy(int)
    sb = w[base].to_numpy(float)
    filas = []
    for n in [c for c in w.columns if c not in ("Id", "label", base)]:
        s = w[n].to_numpy(float)
        filas.append({"nombre": n, "frente_a": base, **ev.paired_bootstrap(
            y, ev.decide_threshold(s, 0.0), ev.decide_threshold(sb, 0.0), s, sb, n_boot=n_boot)})
    return pd.DataFrame(filas)


def agreement_with(runs: pd.DataFrame, nombre: str, ref: pd.DataFrame) -> dict:
    """Concordancia de una ejecución con unas puntuaciones de referencia (p. ej. las congeladas)."""
    a = runs[runs["nombre"] == nombre][["Id", "logit_diff"]].merge(ref[["Id", "logit_diff"]], on="Id",
                                                                    suffixes=("", "_ref"))
    d = (a["logit_diff"] - a["logit_diff_ref"]).abs()
    return {"n": len(a), "max_dif": d.max(), "mediana_dif": d.median(),
            "pred_distinta": int((ev.decide_threshold(a["logit_diff"], 0.0)
                                  != ev.decide_threshold(a["logit_diff_ref"], 0.0)).sum()),
            "spearman": spearmanr(a["logit_diff"], a["logit_diff_ref"])[0]}
