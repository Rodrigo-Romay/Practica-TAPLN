"""Combinación de Gemma y Qwen sobre las puntuaciones guardadas de dev."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluation import decide_threshold, evaluate_full, paired_bootstrap


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUTPUT = RESULTS / "ensemble_llms"
FILES = {
    "gemma": "ajuste_dev_gemma4-31b__base_k8.csv",
    "qwen": "ajuste_dev_qwen38-27b__detallado_k8.csv",
}


def load_dev(folder):
    models = {}
    for name, filename in FILES.items():
        df = pd.read_csv(folder / filename, usecols=["Id", "label", "logit_diff"])
        if df.Id.isna().any() or df.Id.duplicated().any():
            raise ValueError(f"{name}: Id ausentes o repetidos")
        if not df.label.isin([0, 1]).all() or not np.isfinite(df.logit_diff).all():
            raise ValueError(f"{name}: etiqueta o margen inválido")
        models[name] = df.set_index("Id").sort_index()
    labels = models["gemma"].label
    if not labels.equals(models["qwen"].label):
        raise ValueError("Los Id o las etiquetas de Gemma y Qwen no coinciden")
    if len(labels) != 290 or labels.nunique() != 2:
        raise ValueError("Se esperaba dev completo con 290 noticias de ambas clases")
    return pd.DataFrame({"label": labels, **{k: v.logit_diff for k, v in models.items()}})


def combine(df, seed=42):
    scores = df[["gemma", "qwen"]].copy()
    scores["media"] = scores.mean(axis=1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(cv.split(scores, df.label))
    fold_id = np.zeros(len(df), dtype=int)
    for number, (_, valid) in enumerate(folds, 1):
        fold_id[valid] = number

    # El escalado y la regresión se ajustan solo con los otros cuatro pliegues.
    for name, features in [("gemma_lr", ["gemma"]), ("ensemble_lr", ["gemma", "qwen"])]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
        scores[name] = cross_val_predict(
            model, df[features], df.label, cv=folds, method="decision_function"
        )
    return scores, fold_id


def sensitivity(df):
    """Repite el ajuste con otras particiones, sin elegir la mejor semilla."""
    rows = []
    for seed in range(20):
        scores, _ = combine(df, seed)
        row = {"semilla": seed}
        for name in ("gemma_lr", "ensemble_lr"):
            pred = decide_threshold(scores[name])
            row[name] = evaluate_full(df.label, pred)["f1_fake"]
        row["dif_f1_fake"] = row["ensemble_lr"] - row["gemma_lr"]
        rows.append(row)
    return pd.DataFrame(rows)


def plot(metrics, detail, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for label, color, title in [(0, "#19658a", "Verdadera"), (1, "#b94c23", "Falsa")]:
        subset = detail[detail.label == label]
        left.scatter(subset.gemma, subset.qwen, color=color, alpha=.7, s=22, label=title)
    left.axhline(0, color="0.5", lw=1)
    left.axvline(0, color="0.5", lw=1)
    left.set(xlabel="Margen de Gemma", ylabel="Margen de Qwen", title="Puntuaciones por noticia")
    left.legend(title="Etiqueta real", loc="upper left")
    names = ["Gemma", "Qwen", "Media", "Gemma + ajuste", "Ensemble logístico"]
    right.barh(names, metrics.fp, color="#19658a", label="Falsos positivos")
    bars = right.barh(names, metrics.fn, left=metrics.fp, color="#b94c23", label="Falsos negativos")
    right.bar_label(bars, padding=4)
    right.set_xlim(0, (metrics.fp + metrics.fn).max() * 1.15)
    right.invert_yaxis()
    right.set(xlabel="Noticias mal clasificadas", title="Errores en desarrollo")
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run():
    df = load_dev(RESULTS / "llm")
    scores, folds = combine(df)
    preds = scores.apply(decide_threshold)
    detail = scores.assign(label=df.label, pliegue=folds).join(preds.add_prefix("pred_"))
    detail["desacuerdo"] = preds.gemma != preds.qwen
    metrics = pd.DataFrame([
        evaluate_full(df.label, preds[name], scores[name], name) for name in scores
    ])
    comparisons = []
    for name, reference in [("media", "gemma"), ("ensemble_lr", "gemma"),
                            ("ensemble_lr", "gemma_lr")]:
        correct = preds[name] == df.label
        baseline = preds[reference] == df.label
        delta = paired_bootstrap(df.label, preds[name], preds[reference],
                                 scores[name], scores[reference], n_boot=5000)
        comparisons.append({
            "modelo": name, "referencia": reference,
            "corrige": (correct & ~baseline).sum(), "empeora": (~correct & baseline).sum(),
            **delta,
        })
    comparisons = pd.DataFrame(comparisons)
    stability = sensitivity(df)
    OUTPUT.mkdir(exist_ok=True)
    stability.to_csv(OUTPUT / "sensibilidad.csv", index=False)
    metrics.to_csv(OUTPUT / "metricas.csv", index=False)
    comparisons.to_csv(OUTPUT / "comparaciones.csv", index=False)
    detail.to_csv(OUTPUT / "predicciones_dev.csv")
    detail[detail.desacuerdo].to_csv(OUTPUT / "desacuerdos.csv")
    plot(metrics, detail, OUTPUT / "comparacion.png")
    return metrics, comparisons, detail, stability


if __name__ == "__main__":
    metrics, comparisons, _, stability = run()
    print(metrics[["modelo", "f1_fake", "auc", "precision", "recall", "fp", "fn"]].round(4).to_string(index=False))
    print(comparisons.round(4).to_string(index=False))
    print(stability.describe().round(4))
    print(OUTPUT)
