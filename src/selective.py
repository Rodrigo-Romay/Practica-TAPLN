"""Clasificación selectiva de Gemma con las puntuaciones guardadas. Uso: python src/selective.py"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from evaluation import decide_threshold, evaluate


RESULTS = Path(__file__).resolve().parents[1] / "results"
FILES = {
    "dev": "llm/ajuste_dev_gemma4-31b__base_k8.csv",
    "dev_corto": "recent/scores_dev_corto_gemma4-31b_37ecfa5a.csv",
    "originales": "recent/scores_originales_gemma4-31b_3bbf6b46.csv",
    "sinteticos": "recent/scores_sinteticos_gemma4-31b_9ea32e5b.csv",
    "test": "final/test_gemma4-31b__base_k8.csv",
}


def load_scores(path):
    df = pd.read_csv(path, usecols=["Id", "label", "logit_diff"])
    if df.empty or df.Id.isna().any() or df.Id.duplicated().any():
        raise ValueError(f"{path}: se necesitan noticias con Id único")
    if not df.label.isin([0, 1]).all() or not np.isfinite(df.logit_diff).all():
        raise ValueError(f"{path}: etiquetas o puntuaciones inválidas")
    df["pred"] = decide_threshold(df.logit_diff, 0)
    df["margen"] = df.logit_diff.abs()
    df["error"] = df.pred != df.label
    return df.sort_values(["margen", "Id"], ascending=[False, True]).reset_index(drop=True)


def cutoff(df, coverage):
    """Margen mínimo para cubrir al menos la fracción solicitada, incluidos los empates."""
    if not 0 < coverage <= 1:
        raise ValueError("La cobertura debe estar entre 0 (excluido) y 1")
    n = int(np.ceil(len(df) * coverage))
    return float(df.margen.iloc[n - 1])


def summarize(df, threshold):
    accepted = df[df.margen >= threshold]
    errors = int(accepted.error.sum())
    total_errors = int(df.error.sum())
    sent = total_errors - errors
    metrics = evaluate(accepted.label, accepted.pred) if len(accepted) else {}
    return {
        "umbral": threshold, "n": len(df), "automaticas": len(accepted),
        "revision": len(df) - len(accepted), "cobertura": len(accepted) / len(df),
        "errores_totales": total_errors, "errores_automaticos": errors,
        "errores_en_revision": sent,
        "fraccion_errores_derivados": sent / total_errors if total_errors else np.nan,
        "riesgo": errors / len(accepted) if len(accepted) else np.nan,
        "accuracy": 1 - errors / len(accepted) if len(accepted) else np.nan,
        "f1_fake": metrics.get("f1_fake", np.nan),
        "fp": int(((accepted.label == 0) & accepted.error).sum()),
        "fn": int(((accepted.label == 1) & accepted.error).sum()),
    }


def risk_curve(df):
    # Cada punto admite todo el grupo de noticias con igual margen.
    ends = np.flatnonzero(df.margen.ne(df.margen.shift(-1)))
    return pd.DataFrame({
        "cobertura": (ends + 1) / len(df),
        "riesgo": df.error.cumsum().to_numpy()[ends] / (ends + 1),
    })


def run(target=0.8):
    datasets = {name: load_scores(RESULTS / path) for name, path in FILES.items()}
    fixed = cutoff(datasets["dev"], target)
    rows, decisions = [], []
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    for ax, (name, df) in zip(axes.flat, datasets.items()):
        for coverage in (1, .95, .9, .8, .7, .6, .5):
            rows.append(dict(conjunto=name, regla="lote", objetivo=coverage,
                             **summarize(df, cutoff(df, coverage))))
        summary = summarize(df, fixed)
        rows.append(dict(conjunto=name, regla="fijo_dev", objetivo=target, **summary))
        automatic = df.margen >= fixed
        verdict = np.where(df.pred == 1, "Falsa", "Verdadera")
        decisions.append(df.assign(conjunto=name, decision=np.where(automatic, verdict, "Revisión")))

        curve = risk_curve(df)
        ax.step(curve.cobertura, curve.riesgo, where="pre", color="#145b85", label="Por margen")
        ax.axhline(df.error.mean(), ls="--", color="#727272", label="Revisión al azar (esperada)")
        ax.scatter(summary["cobertura"], summary["riesgo"], color="#c44d19", zorder=3,
                   label="Umbral fijado en dev")
        ax.set_title(f"{name} · n = {len(df)}")
        ax.set_xlim(0, 1.02)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(alpha=.18)
    axes[0, 0].set_ylim(bottom=-.01)
    axes[-1, -1].axis("off")
    axes[-1, -1].legend(*axes[0, 0].get_legend_handles_labels(), loc="center", frameon=False)
    fig.supxlabel("Cobertura · fracción clasificada automáticamente")
    fig.supylabel("Riesgo · errores entre las decisiones automáticas")
    fig.tight_layout()
    output = RESULTS / "selectiva"
    output.mkdir(exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(output / "metricas_cobertura.csv", index=False)
    pd.concat(decisions).to_csv(output / "decisiones_umbral_dev.csv", index=False)
    fig.savefig(output / "riesgo_cobertura.png", dpi=150)
    plt.close(fig)
    return table


if __name__ == "__main__":
    table = run()
    columns = ["conjunto", "umbral", "automaticas", "revision", "cobertura",
               "errores_automaticos", "errores_totales", "riesgo", "f1_fake"]
    print(table.loc[table.regla == "fijo_dev", columns].round(4).to_string(index=False))
    print(RESULTS / "selectiva")
