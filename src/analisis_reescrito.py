"""Análisis de errores de `dev_reescrito`: ¿por qué el LLM marca más Fake al reescribir?

Con el texto reescrito el LLM (configuración congelada, umbral 0) predice Fake el 67 % de las veces, frente
al 50 % real. Hipótesis de partida: "lo vago y neutro le suena a Fake". Este script solo usa puntuaciones ya
guardadas (CPU, sin etiquetas de test):

  1. ¿Qué cambia el margen (`logit_diff`) al reescribir, por clase? Cada noticia se compara con ella misma
     (dev_corto), así que el cambio es pareado.
  2. ¿Qué rasgos del texto reescrito se asocian al margen y a su cambio? (vaguedad, frases genéricas, cifras,
     nombres propios, longitud). Se informa Spearman con su p sin corregir: son pruebas exploratorias.

Uso:  python src/analisis_reescrito.py   (escribe results/recent/analisis_reescrito_*.csv)
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact, spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_utils as du  # noqa: E402

N_BOOT = 2000

# Coletillas de "no se sabe nada más" y frases genéricas típicas de un texto de relleno.
VAGUE = (r"no se (?:brind|proporcion|especific|detall|revel|ha dado|han dado|mencion|inform)\w*|se desconoc\w*|"
         r"sin (?:detalles|ofrecer|profundizar|aportar|precisar)|aún no|se espera|podría|posible|supuest\w+|"
         r"según|se informó|se reporta|se menciona|se señal\w+")
GENERIC = r"generó|ha generado|preocupación|debate|reacciones|polémica|controversia|incertidumbre|situación|redes sociales"
FEATURES = ["palabras", "frases", "vaguedad_prop", "generico_prop", "digitos", "comillas", "mayus_prop"]


def n_words(text: str) -> int:
    return len(str(text).split())


def text_features(text: str) -> dict:
    """Rasgos sencillos del texto reescrito (sin modelos)."""
    text = "" if pd.isna(text) else str(text)
    words = max(n_words(text), 1)
    sentences = max(len(re.findall(r"[.!?](?:\s|$)", text)), 1)
    caps = re.findall(r"(?<![.!?]\s)(?<!^)\b[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+", text)   # mayúscula que no abre frase
    return {"palabras": n_words(text), "frases": sentences,
            "vaguedad_prop": len(re.findall(VAGUE, text, flags=re.I)) / sentences,
            "generico_prop": len(re.findall(GENERIC, text, flags=re.I)) / sentences,
            "digitos": len(re.findall(r"\d", text)), "comillas": len(re.findall(r"\"[^\"]+\"|«[^»]+»|“[^”]+”", text)),
            "mayus_prop": len(caps) / words}


def build_table(rewritten: pd.DataFrame, short_scores: pd.DataFrame, new_scores: pd.DataFrame) -> pd.DataFrame:
    """Una fila por texto reescrito, con su margen antes (dev_corto) y después, y los rasgos del reescrito.

    `rewritten` trae Id (del conjunto reescrito) e Id_dev; `short_scores` está indexado por el Id de dev y
    `new_scores` por el Id del conjunto reescrito.
    """
    new = new_scores.set_index("Id")["logit_diff"]
    old = short_scores.set_index("Id")["logit_diff"]
    out = rewritten[["Id", "Id_dev", "label", "Text"]].copy()
    out["m_corto"] = out["Id_dev"].astype(int).map(old).to_numpy()
    out["m_rew"] = out["Id"].map(new).to_numpy()
    if out[["m_corto", "m_rew"]].isna().any().any():
        raise ValueError("faltan puntuaciones para alguna noticia reescrita")
    out["delta"] = out["m_rew"] - out["m_corto"]
    feats = pd.DataFrame([text_features(t) for t in out["Text"]], index=out.index)
    return pd.concat([out, feats], axis=1)


def shift_by_class(table: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Cambio de margen por clase: mediana con IC 95 % (bootstrap) y cambios de decisión con test exacto."""
    rng = np.random.default_rng(du.SEED)
    rows = []
    for label, name in ((0, "True"), (1, "Fake")):
        s = table[table["label"] == label]
        d = s["delta"].to_numpy()
        meds = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(n_boot)]
        before, after = s["m_corto"] > 0, s["m_rew"] > 0
        up = int((~before & after).sum())      # pasan a predecirse Fake
        down = int((before & ~after).sum())    # dejan de predecirse Fake
        p = binomtest(up, up + down, 0.5).pvalue if up + down else float("nan")
        rows.append({"clase": name, "n": len(s), "mediana_delta": float(np.median(d)),
                     "inf": float(np.percentile(meds, 2.5)), "sup": float(np.percentile(meds, 97.5)),
                     "pred_fake_antes": float(before.mean()), "pred_fake_despues": float(after.mean()),
                     "pasan_a_fake": up, "dejan_de_fake": down, "p_exacto": float(p)})
    return pd.DataFrame(rows)


def feature_association(table: pd.DataFrame) -> pd.DataFrame:
    """Spearman de cada rasgo con el margen reescrito y con su cambio, por clase (p sin corregir)."""
    rows = []
    for label, name in ((0, "True"), (1, "Fake")):
        s = table[table["label"] == label]
        for feat in FEATURES:
            if s[feat].nunique() < 2:
                continue
            for target in ("m_rew", "delta"):
                r = spearmanr(s[feat], s[target])
                rows.append({"clase": name, "rasgo": feat, "frente_a": target, "rho": float(r.statistic),
                             "p": float(r.pvalue), "media_rasgo": float(s[feat].mean())})
    return pd.DataFrame(rows)


VERDICTS = ("fiel", "relleno", "inv_leve", "inv_grave")


def review_by_verdict(table: pd.DataFrame, review: pd.DataFrame) -> pd.DataFrame:
    """Revisión manual de los reescritos (veredicto por texto) frente a la decisión del LLM, por clase.

    Veredictos: fiel; relleno (añade "no se detalla..." o similar); inv_leve (añade un dato plausible);
    inv_grave (inventa o cambia un dato, o pierde la afirmación del material).
    """
    t = table.merge(review[["Id_dev", "veredicto"]], on="Id_dev", validate="one_to_one")
    t["pred_fake"], t["pred_fake_antes"] = (t["m_rew"] > 0).astype(float), (t["m_corto"] > 0).astype(float)
    rows = []
    for label, name in ((0, "True"), (1, "Fake")):
        for verdict in VERDICTS:
            s = t[(t["label"] == label) & (t["veredicto"] == verdict)]
            if len(s):
                rows.append({"clase": name, "veredicto": verdict, "n": len(s), "pred_fake": s["pred_fake"].mean(),
                             "pred_fake_antes": s["pred_fake_antes"].mean(), "mediana_delta": s["delta"].median()})
    return pd.DataFrame(rows)


def fisher_pred_fake(table: pd.DataFrame, review: pd.DataFrame, label: int, verdict: str, ref: str = "fiel") -> float:
    """p exacto (Fisher) de que `verdict` se prediga Fake distinto que `ref`, dentro de una clase."""
    t = table.merge(review[["Id_dev", "veredicto"]], on="Id_dev")
    t = t[t["label"] == label]
    a, b = t[t["veredicto"] == verdict], t[t["veredicto"] == ref]
    pa, pb = int((a["m_rew"] > 0).sum()), int((b["m_rew"] > 0).sum())
    return float(fisher_exact([[pa, len(a) - pa], [pb, len(b) - pb]]).pvalue)


def auc_without(table: pd.DataFrame, review: pd.DataFrame, drop) -> dict:
    """AUC del LLM antes (dev_corto) y después de reescribir, quitando los textos con esos veredictos.

    Es una sensibilidad descriptiva: quitar casos por haber sido marcados es una selección, no una corrección.
    """
    t = table.merge(review[["Id_dev", "veredicto"]], on="Id_dev")
    t = t[~t["veredicto"].isin(list(drop))]
    return {"n": len(t), "auc_antes": float(roc_auc_score(t["label"], t["m_corto"])),
            "auc_reescrito": float(roc_auc_score(t["label"], t["m_rew"]))}


def find_latest(folder: Path, pattern: str) -> Path:
    files = sorted(Path(folder).glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"no hay {pattern} en {folder}")
    return files[0]


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Errores de dev_reescrito: rasgos y cambio de margen.")
    ap.add_argument("--recent", default=str(root / "results" / "recent"))
    ap.add_argument("--rewritten", default=str(root / "data" / "recent" / "dev_reescrito.csv"))
    ap.add_argument("--revision", default=str(root / "results" / "recent" / "revision_ciega_reescrito.csv"),
                    help="veredicto manual por texto reescrito (se omite si no existe)")
    a = ap.parse_args(argv)
    folder = Path(a.recent)
    table = build_table(pd.read_csv(a.rewritten),
                        pd.read_csv(find_latest(folder, "scores_dev_corto_*.csv")),
                        pd.read_csv(find_latest(folder, "scores_dev_reescrito_*.csv")))
    shift, assoc = shift_by_class(table), feature_association(table)
    shift.to_csv(folder / "analisis_reescrito_cambio.csv", index=False)
    assoc.to_csv(folder / "analisis_reescrito_rasgos.csv", index=False)
    table.drop(columns=["Text"]).to_csv(folder / "analisis_reescrito_noticias.csv", index=False)
    pd.set_option("display.width", 200)
    print("Cambio de margen al reescribir (positivo = hacia Fake):\n")
    print(shift.round(3).to_string(index=False))
    print("\nRasgos con p < 0,10 (exploratorio, sin corregir):\n")
    print(assoc[assoc["p"] < 0.10].round(3).to_string(index=False))
    if Path(a.revision).exists():
        review = pd.read_csv(a.revision)
        by = review_by_verdict(table, review)
        by.to_csv(folder / "analisis_reescrito_revision.csv", index=False)
        print("\nRevisión manual frente a la decisión del LLM:\n")
        print(by.round(3).to_string(index=False))
        for verdict in ("relleno", "inv_grave"):
            print(f"True, {verdict} frente a fiel: p exacto = {fisher_pred_fake(table, review, 0, verdict):.3f}")
        for drop in ((), ("inv_grave",), ("inv_grave", "inv_leve")):
            print(f"AUC quitando {list(drop) or 'nada'}:", {k: round(v, 3) for k, v in auc_without(table, review, drop).items()})
    print(f"\nGuardado en {folder}")


if __name__ == "__main__":
    main()
