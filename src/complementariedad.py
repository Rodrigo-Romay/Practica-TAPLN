"""¿Se complementan los modelos? Solo dev y puntuaciones ya guardadas (CPU, sin test).

Preguntas:
  1. ¿Fallan los modelos en las mismas noticias? Se compara cuántas noticias fallan k modelos con lo que se
     esperaría si los errores fueran independientes. Si fallan más juntos de lo esperado, no se complementan.
  2. ¿Mejora un ensemble sobre el mejor modelo? (media de logits tipificados, IC por bootstrap pareado.)
  3. ¿Sirve el desacuerdo entre modelos como señal de duda?

Dos grupos de puntuaciones, todas en dev:
  - `zero-shot`: cinco modelos con el mismo prompt `base` y sin ejemplos (piloto);
  - `mejores configuraciones`: Gemma 4 (la congelada, few-shot k = 8) y Qwen3.8 de 27B (prompt detallado, k = 8).
Las decisiones usan umbral 0 sobre `logit_diff`, como en el sistema congelado.

Uso:  python src/complementariedad.py
"""
import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluation as ev  # noqa: E402

ZERO_SHOT = {"gemma4": "piloto_dev_gemma4-31b.csv", "qwen27": "piloto_dev_qwen38-27b.csv",
             "gemma3": "piloto_dev_gemma3-12b.csv", "qwen8": "piloto_dev_qwen3-8b.csv",
             "llama8": "piloto_dev_llama31-8b.csv"}
BEST = {"gemma4_k8": "ajuste_dev_gemma4-31b__base_k8.csv", "qwen27_k8": "ajuste_dev_qwen38-27b__detallado_k8.csv"}
FROZEN = "gemma4_k8"


def load_scores(folder, files: dict) -> tuple:
    """(y, ids, tabla de logit_diff por modelo). Comprueba que todos puntúan las mismas noticias."""
    y = ids = None
    cols = {}
    for name, fname in files.items():
        df = pd.read_csv(Path(folder) / fname)
        if y is None:
            y, ids = df["label"].to_numpy(), df["Id"].to_numpy()
        elif not (np.array_equal(ids, df["Id"].to_numpy()) and np.array_equal(y, df["label"].to_numpy())):
            raise ValueError(f"{name}: no puntúa las mismas noticias que el resto")
        cols[name] = df["logit_diff"].to_numpy(dtype=float)
    return y, ids, pd.DataFrame(cols)


def single_metrics(y, logits: pd.DataFrame) -> pd.DataFrame:
    pred = (logits > 0).astype(int)
    return pd.DataFrame({"auc": {c: roc_auc_score(y, logits[c]) for c in logits},
                         "f1_fake": {c: f1_score(y, pred[c]) for c in logits},
                         "pct_pred_fake": pred.mean(), "errores": pred.ne(y, axis=0).sum()})


def errors(y, logits: pd.DataFrame) -> pd.DataFrame:
    return (logits > 0).astype(int).ne(y, axis=0)


def error_overlap(err: pd.DataFrame) -> pd.DataFrame:
    """Noticias que fallan k modelos, observado y esperado si cada modelo fallara con independencia."""
    n_models, n = err.shape[1], len(err)
    observed = err.sum(axis=1).value_counts().reindex(range(n_models + 1), fill_value=0)
    p = err.mean().to_numpy()
    expected = np.zeros(n_models + 1)
    for bits in product([0, 1], repeat=n_models):
        expected[sum(bits)] += np.prod([q if b else 1 - q for q, b in zip(p, bits)])
    return pd.DataFrame({"modelos_que_fallan": range(n_models + 1), "observado": observed.to_numpy(),
                         "esperado_si_independientes": expected * n})


def zscores(logits: pd.DataFrame) -> pd.DataFrame:
    """Logits tipificados con la media y desviación de cada modelo en dev (los modelos tienen escalas muy distintas)."""
    return (logits - logits.mean()) / logits.std()


def ensemble(logits: pd.DataFrame, members) -> np.ndarray:
    return zscores(logits)[list(members)].mean(axis=1).to_numpy()


def compare_to_reference(y, logits: pd.DataFrame, members, ref: str = FROZEN, n_boot: int = 2000) -> dict:
    """Ensemble menos el sistema de referencia (AUC y F1) con IC 95 % por bootstrap pareado."""
    score = ensemble(logits, members)
    pred_e, pred_r = (score > 0).astype(int), (logits[ref] > 0).astype(int).to_numpy()
    out = ev.paired_bootstrap(y, pred_e, pred_r, score, logits[ref].to_numpy(), n_boot=n_boot)
    out.update({"auc_ensemble": float(roc_auc_score(y, score)), "f1_ensemble": float(f1_score(y, pred_e))})
    return out


def disagreement_accuracy(y, logits: pd.DataFrame, voters, ref: str = FROZEN) -> pd.DataFrame:
    """Exactitud del sistema `ref` cuando los `voters` coinciden entre sí y cuando discrepan."""
    pred = (logits[list(voters)] > 0).astype(int)
    agree = pred.nunique(axis=1) == 1
    ok = ((logits[ref] > 0).astype(int).to_numpy() == y)
    return pd.DataFrame({"situacion": ["coinciden", "discrepan"], "n": [int(agree.sum()), int((~agree).sum())],
                         "exactitud": [float(ok[agree.to_numpy()].mean()), float(ok[~agree.to_numpy()].mean())]})


def confidence_accuracy(y, logits: pd.DataFrame, ref: str = FROZEN) -> pd.DataFrame:
    """Exactitud de `ref` en la mitad de noticias con menor y con mayor |logit_diff| (su propia confianza)."""
    conf = logits[ref].abs().to_numpy()
    low = conf < np.median(conf)
    ok = ((logits[ref] > 0).astype(int).to_numpy() == y)
    return pd.DataFrame({"confianza": ["baja", "alta"], "n": [int(low.sum()), int((~low).sum())],
                         "exactitud": [float(ok[low].mean()), float(ok[~low].mean())]})


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Complementariedad de modelos en dev.")
    ap.add_argument("--llm", default=str(root / "results" / "llm"))
    a = ap.parse_args(argv)
    out = Path(a.llm)
    pd.set_option("display.width", 200)

    y, ids, logits = load_scores(out, {**ZERO_SHOT, **BEST})
    zs = list(ZERO_SHOT)
    metrics = single_metrics(y, logits)
    print("Modelos sueltos (umbral 0, dev):\n"); print(metrics.round(3))
    err = errors(y, logits)
    phi = err[zs].astype(int).corr()
    overlap = error_overlap(err[zs])
    print("\nCorrelación (phi) entre errores, zero-shot:\n"); print(phi.round(2))
    print("\nNoticias que fallan k de 5 modelos:\n"); print(overlap.round(1).to_string(index=False))

    rows = []
    for name, members in (("gemma4_k8 + qwen27_k8", list(BEST)), ("3 mejores zero-shot", zs[:3]),
                          ("5 zero-shot", zs)):
        rows.append({"ensemble": name, **compare_to_reference(y, logits, members)})
    comp = pd.DataFrame(rows)
    print(f"\nEnsemble (media de logits tipificados) menos el sistema congelado ({FROZEN}):\n")
    print(comp.round(3).to_string(index=False))
    dis, conf = disagreement_accuracy(y, logits, zs), confidence_accuracy(y, logits)
    print("\nExactitud del sistema congelado según el acuerdo de los 5 zero-shot:\n"); print(dis.round(3).to_string(index=False))
    print("\nExactitud según su propia confianza (|logit|):\n"); print(conf.round(3).to_string(index=False))

    k = err[zs].sum(axis=1).to_numpy()
    hard = pd.DataFrame({"Id": ids, "label": y, "modelos_que_fallan": k, "logit_congelado": logits[FROZEN]})
    hard = hard[hard["modelos_que_fallan"] >= 3].sort_values("modelos_que_fallan", ascending=False)
    metrics.to_csv(out / "complementariedad_modelos.csv")
    phi.to_csv(out / "complementariedad_phi.csv")
    overlap.to_csv(out / "complementariedad_solapamiento.csv", index=False)
    comp.to_csv(out / "complementariedad_ensembles.csv", index=False)
    hard.to_csv(out / "complementariedad_dificiles.csv", index=False)
    print(f"\n{len(hard)} noticias que fallan 3 o más modelos -> {out}")


if __name__ == "__main__":
    main()
