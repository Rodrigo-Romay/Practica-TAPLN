"""Sondas de veracidad. Ejecutar localmente para preparar el dataset privado de Kaggle."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import os
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "dev", "originales", "sinteticos")
GEMMA = "google/gemma-4-31B-it"


def prepare_zip():
    files = [Path("src") / name for name in (
        "linear_probes.py", "data_utils.py", "process_data.py", "preprocessing.py",
        "evaluation.py", "llm.py", "llm_fewshot.py", "rag/__init__.py", "rag/index.py",
    )]
    files.extend(Path("data/raw") / name for name in ("train.xlsx", "development.xlsx"))
    files.extend(Path("data/recent") / f"{name}.csv" for name in SPLITS[2:])
    dest = ROOT / "results" / "sondas"
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(dest / "entrada_sondas.zip", "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(ROOT / path, path.as_posix())
    print(dest / "entrada_sondas.zip")


if __name__ == "__main__":
    prepare_zip()
    raise SystemExit


import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

import evaluation as ev
import llm
import preprocessing as pp
from data_utils import drop_internal_duplicates
from process_data import cargar
from rag.index import EMBEDDER, STEmbedder, chunk_words


def inputs(root=ROOT):
    train = cargar(root / "data/raw/train.xlsx")
    dev = cargar(root / "data/raw/development.xlsx")
    sets = {"train": train, "dev": drop_internal_duplicates(dev[~dev.Text.isin(train.Text)])}
    for name in SPLITS[2:]:
        sets[name] = pd.read_csv(root / f"data/recent/{name}.csv", keep_default_na=False)
    media = pp.media_regex_from_splits(sets)
    tables = []
    for name, df in sets.items():
        if df.Id.duplicated().any() or df.Id.isna().any() or set(df.label) != {0, 1}:
            raise ValueError(f"{name}: comprobar Id y etiquetas binarias")
        tables.append(llm.llm_inputs(df, media).assign(split=name))
    return pd.concat(tables, ignore_index=True)


def bge_vectors(encoder, rows):
    chunks, owners = [], []
    for i, row in enumerate(rows.itertuples()):
        title = "" if row.headline == llm.NO_HEADLINE else row.headline
        parts = chunk_words(f"{title} {row.body}") or [""]
        chunks.extend(parts)
        owners.extend([i] * len(parts))
    vectors = encoder.encode(chunks)
    summed = np.zeros((len(rows), vectors.shape[1]), dtype=np.float32)
    np.add.at(summed, owners, vectors)
    # La media y la suma tienen la misma dirección después de normalizar.
    return normalize(summed)


def gemma_vectors(tok, model, rows):
    """Un hook por bloque de texto. Clonar evita retener las secuencias completas en GPU."""
    decoder = getattr(model.model, "language_model", model.model)
    layers = decoder.layers
    states = []

    def collect(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        states.append(hidden[0, -1].detach().clone())

    ids = llm.answer_ids(tok)
    handles = []
    vectors, scores = [], []
    try:
        for layer in layers:
            handles.append(layer.register_forward_hook(collect))
        for row in rows.itertuples():
            states.clear()
            prompt = llm.render(tok, llm.build_messages(row.headline, row.body))
            result = llm.score_prompt(model, tok, prompt, ids)
            if len(states) != len(layers) or not states:
                raise RuntimeError(f"Id {row.Id}: número inesperado de bloques de texto")
            vectors.append(np.stack([v.float().cpu().numpy() for v in states]))
            scores.append(result["logit_diff"])
    finally:
        for handle in handles:
            handle.remove()
    return np.asarray(vectors, dtype=np.float32), np.asarray(scores)


def extract(df, out, kind, pilot=False, previous=None):
    """Guarda bloques atómicos. La prueba inicial de dos noticias se reutiliza al continuar."""
    if kind not in ("bge", "gemma"):
        raise ValueError(kind)
    model_name = EMBEDDER if kind == "bge" else GEMMA
    fingerprint = hashlib.sha256(model_name.encode())
    fingerprint.update(df.to_csv(index=False, lineterminator="\n").encode())
    for source in (Path(__file__), Path(llm.__file__), ROOT / "src/rag/index.py"):
        fingerprint.update(source.read_bytes())
    folder = f"{kind}_{fingerprint.hexdigest()[:16]}"
    cache = out / "cache" / folder
    cache.mkdir(parents=True, exist_ok=True)
    model = None
    limit = min(2, len(df)) if pilot else len(df)
    try:
        for start in [0, *range(2, limit, 20)]:
            end = min(limit, 2 if start == 0 else start + 20)
            path = cache / f"{start:05d}.npz"
            if previous and not path.exists():
                saved = previous / folder / path.name
                if saved.is_file():
                    shutil.copyfile(saved, path.with_suffix(".tmp"))
                    path.with_suffix(".tmp").replace(path)
            if path.exists():
                continue
            rows = df.iloc[start:end]
            if kind == "bge":
                if model is None:
                    model = STEmbedder(max_seq_length=1024, batch_size=8)
                arrays = {"vectors": bge_vectors(model, rows)}
            else:
                if model is None:
                    tok, model = llm.load_model(GEMMA, "4bit")
                vectors, scores = gemma_vectors(tok, model, rows)
                arrays = {"vectors": vectors, "scores": scores}
            if not all(np.isfinite(a).all() for a in arrays.values()):
                raise ValueError(f"{kind}, filas {start}:{end}: hay NaN o infinitos")
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
                np.savez(tmp, **arrays)
            os.replace(tmp.name, path)
            print(kind, end, "/", len(df), arrays["vectors"].shape, flush=True)
    finally:
        del model
        llm.release()
    return cache


def read_cache(folder, n):
    vectors, scores = [], []
    for start in [0, *range(2, n, 20)]:
        with np.load(folder / f"{start:05d}.npz", allow_pickle=False) as data:
            vectors.append(data["vectors"])
            if "scores" in data:
                scores.append(data["scores"])
    matrix = np.concatenate(vectors)
    if len(matrix) != n or not np.isfinite(matrix).all():
        raise ValueError(f"Caché incompleta o inválida en {folder}")
    direct = np.concatenate(scores) if scores else None
    if direct is not None and (len(direct) != n or not np.isfinite(direct).all()):
        raise ValueError(f"Puntuaciones incompletas o inválidas en {folder}")
    return matrix, direct


def evaluate(df, bge, gemma, direct, out):
    """Ajuste exclusivo en train. La capa de referencia se elige por AUC en dev."""
    from threadpoolctl import threadpool_limits

    train = df.split.eq("train").to_numpy()
    y = df.label.to_numpy()
    metrics, predictions = [], []

    def record(name, layer, scores):
        for split in SPLITS[1:]:
            mask = df.split.eq(split).to_numpy()
            pred = ev.decide_threshold(scores[mask])
            row = ev.evaluate_full(y[mask], pred, scores[mask], name)
            metrics.append(dict(conjunto=split, capa=layer, **row))
            predictions.append(df.loc[mask, ["split", "Id", "label"]].assign(
                modelo=name, capa=layer, score=scores[mask], pred=pred))

    def probe(x):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000))
        clf.fit(x[train], y[train])
        return clf.decision_function(x)

    record("Gemma directa", 0, direct)
    with threadpool_limits(limits=2):
        record("BGE-M3", 0, probe(bge))
        for i in range(gemma.shape[1]):
            record("Sonda Gemma", i + 1, probe(gemma[:, i, :]))
    table = pd.DataFrame(metrics)
    layers = table[table.modelo == "Sonda Gemma"]
    dev = layers[layers.conjunto == "dev"]
    chosen = int(dev.loc[dev.auc.idxmax(), "capa"])
    summary = table[table.capa.isin([0, chosen, gemma.shape[1]])]
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "metricas.csv", index=False)
    summary.to_csv(out / "resumen.csv", index=False)
    pd.concat(predictions).to_csv(out / "predicciones.csv", index=False)
    plot(table, chosen, out)
    return chosen, summary


def plot(table, chosen, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True, sharey="row", layout="constrained")
    for col, split in enumerate(SPLITS[1:]):
        data = table[table.conjunto == split]
        probes = data[data.capa > 0]
        for row, metric in enumerate(("auc", "f1_fake")):
            ax = axes[row, col]
            ax.plot(probes.capa, probes[metric], color="#175a81", label="Sonda Gemma")
            for name, color in [("Gemma directa", "#b4411e"), ("BGE-M3", "#14825c")]:
                ax.axhline(data.loc[data.modelo == name, metric].item(), ls="--", color=color, label=name)
            ax.axvline(chosen, color="#666666", ls=":", label=f"Capa {chosen} elegida en dev")
            ax.grid(alpha=.15)
        axes[0, col].set_title(f"{split} (n = {data.n.iloc[0]})")
    axes[0, 0].set_ylabel("AUC")
    axes[1, 0].set_ylabel("F1 de falsas")
    fig.supxlabel("Bloque de texto de Gemma")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, 1.07), ncol=4, frameon=False)
    fig.savefig(out / "capas.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
