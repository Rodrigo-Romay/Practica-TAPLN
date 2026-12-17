"""Evalúa la configuración congelada en los conjuntos recientes (sinteticos.csv y originales.csv) y en
dev_reescrito.csv (noticias de dev pasadas por el generador de los sintéticos; ver rewrite_dev.py).

  python src/evaluate_recent.py puntuar    # GPU (Kaggle): puntúa con el LLM; reanudable
  python src/evaluate_recent.py puntuar --solo dev_reescrito   # solo ese conjunto (ahorra GPU)
  python src/evaluate_recent.py evaluar    # local, CPU: LLM frente a char-SVM y frente a dev

No se ajusta nada: modelo, prompt, ejemplos y umbrales salen de results/final/config_final.json, los
ejemplos few-shot son los mismos del notebook 03 y el SVM se entrena solo con train, para poder
compararlo con dev. No usa las etiquetas de test.

Referencias:
  - dev        : noticias completas.
  - dev_corto  : dev recortado a la longitud de los textos sintéticos. Los conjuntos recientes son
                 mucho más cortos que el corpus; sin esta referencia, una caída por longitud se
                 confundiría con una caída por antigüedad.
Diseño 2×2 (si está dev_reescrito): separa el efecto de reescribir del de la antigüedad.
                       texto original      reescrito por el generador
    antiguo (dev)      dev_corto           dev_reescrito
    reciente           originales          sinteticos
«Reescribir» cambia el estilo y también quita información (el generador parte de unas 25 palabras), así que
es el efecto de las dos cosas juntas.
Control `svm_interno`: AUC de un SVM entrenado y validado dentro del propio conjunto. Si es alto, las
dos clases se distinguen por tema o estilo y el resultado en ese conjunto dice poco.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines as bl          # noqa: E402
import data_utils as du         # noqa: E402
import evaluation as ev         # noqa: E402
import preprocessing as pp      # noqa: E402

SETS = ("sinteticos", "originales", "dev_reescrito")
SHORT = "dev_corto"
REWRITTEN = "dev_reescrito"
EXAMPLE_SEED, EXAMPLE_WORDS = 42, 150   # los del notebook 03
CHECK_N = 10                            # noticias de dev para comprobar que se reproduce la puntuación
N_BOOT = 2000


# --- Datos ---

def load_config(root: Path) -> tuple:
    cfg = json.loads((root / "results" / "final" / "config_final.json").read_text(encoding="utf-8"))
    system = next(s for s in cfg["sistemas"] if s.get("papel") == "principal")
    if system["modo"] != "fewshot_fijo":
        raise ValueError(f"Este script solo reproduce few-shot fijo, no {system['modo']}")
    return system, cfg["baseline"]


def load_corpus(root: Path) -> tuple:
    if not (root / "data" / "processed" / "train.csv").exists():
        raise FileNotFoundError("Falta data/processed: ejecuta src/process_data.py")
    splits = du.load_clean_splits(root)
    return splits, pp.media_regex_from_splits(splits)


def load_new(folder: Path, only=None) -> dict:
    """Conjuntos que haya en `folder` (o solo los de `only`)."""
    names = tuple(only) if only else SETS
    out = {}
    for name in names:
        path = Path(folder) / f"{name}.csv"
        if path.exists():
            out[name] = pd.read_csv(path, keep_default_na=False)   # titular vacío = "", no NaN
    if not out:
        raise FileNotFoundError(f"No hay {' ni '.join(s + '.csv' for s in names)} en {folder}")
    return out


def target_words(sets: dict) -> int:
    """Longitud (mediana de palabras del cuerpo) a la que se recorta dev."""
    df = sets["sinteticos"] if "sinteticos" in sets else next(iter(sets.values()))
    return int(df["Text"].str.split().str.len().median())


def shorten(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Mismo titular y las primeras `n` palabras del cuerpo."""
    body = [" ".join(pp.body_text(h, t).split()[:n]) for h, t in zip(df["Headline"], df["Text"])]
    return df.assign(Text=body)


# --- 1. Puntuar con el LLM (GPU) ---

def scores_path(folder: Path, name: str, key: str, inputs: pd.DataFrame, examples: list, system: str) -> Path:
    """El nombre incluye una huella del contenido: si cambian los textos o el prompt, no se reanuda nada viejo."""
    data = json.dumps([inputs[["Id", "headline", "body"]].values.tolist(), examples, system], ensure_ascii=False,
                      default=int)
    return Path(folder) / f"scores_{name}_{key}_{hashlib.sha1(data.encode()).hexdigest()[:8]}.csv"


def check_reproduction(saved: Path, new: pd.DataFrame) -> bool:
    """Compara las puntuaciones nuevas de dev con las guardadas con las que se eligió la configuración."""
    old = pd.read_csv(saved)[["Id", "logit_diff"]]
    m = old.merge(new[["Id", "logit_diff"]], on="Id", suffixes=("_old", "_new"))
    agree = int(((m.logit_diff_old >= 0) == (m.logit_diff_new >= 0)).sum())
    diff = float((m.logit_diff_old - m.logit_diff_new).abs().median())
    ok = len(m) > 0 and agree >= len(m) - 1
    print(f"comprobación con dev: {agree}/{len(m)} decisiones iguales, diferencia mediana {diff:.2f}")
    if not ok:
        print("AVISO: no se reproducen las puntuaciones guardadas (¿cambió el modelo, el prompt o la "
              "versión de las librerías?). Los resultados no son comparables con dev.")
    return ok


def cmd_score(root: Path, data: Path, out: Path, short: bool = True, loader=None,
              only=None) -> list:
    import experiments as ex
    import llm
    system, _ = load_config(root)
    key = system["clave"]
    splits, media_re = load_corpus(root)
    sets = load_new(data, only)
    prompt = llm.PROMPTS[system["prompt"]]
    train_in = llm.llm_inputs(splits["train"], media_re)
    examples = llm.select_examples(train_in, system["k"], EXAMPLE_SEED, EXAMPLE_WORDS)
    if short and not only:   # con `only`, dev_corto ya está puntuado de antes
        n = target_words(sets)
        print(f"{SHORT}: dev recortado a {n} palabras de cuerpo")
        sets = {**sets, SHORT: shorten(splits["dev"], n)}

    m = ex.MODELOS[key]
    tok, model = (loader or llm.load_model)(m["name"], m.get("quant"))
    kw = {"examples": examples, "system": prompt}

    saved = root / "results" / "llm" / f"ajuste_dev_{key}__{system['prompt']}_k{system['k']}.csv"
    if saved.exists():
        dev_in = llm.llm_inputs(splits["dev"], media_re).head(CHECK_N)
        path = scores_path(out, "comprobacion", key, dev_in, examples, prompt)
        check_reproduction(saved, llm.run(model, tok, dev_in, path, **kw))

    paths = []
    for name, df in sets.items():
        inputs = llm.llm_inputs(df, media_re)
        path = scores_path(out, name, key, inputs, examples, prompt)
        print(f"== {name}: {len(inputs)} noticias -> {path.name}")
        llm.run(model, tok, inputs, path, **kw)
        paths.append(path)
    return paths


# --- 2. Evaluar (CPU) ---

def find_scores(folder: Path, name: str, key: str, ids) -> "pd.DataFrame | None":
    """Puntuaciones completas más recientes de un conjunto, o None."""
    for path in sorted(Path(folder).glob(f"scores_{name}_{key}_*.csv"), key=lambda p: p.stat().st_mtime,
                       reverse=True):
        r = pd.read_csv(path)
        if set(r["Id"]) == set(ids):
            return r
    return None


def metrics_row(name: str, model: str, y, score, threshold: float) -> dict:
    pred = ev.decide_threshold(score, threshold)
    row = ev.evaluate_full(y, pred, score, model)
    return {"conjunto": name, **ev.with_ci(row, ev.bootstrap_ci(y, pred, score, n_boot=N_BOOT))}


def internal_auc(df: pd.DataFrame, media_re, baseline: dict) -> float:
    """AUC con validación cruzada dentro del conjunto: cuánto se separan las clases por sí solas."""
    X, y = pp.prepare(df, media_re), df["label"].to_numpy()
    if np.bincount(y, minlength=2).min() < 5:
        return float("nan")
    pipe = bl.make_pipe(baseline["kind"], 1.0, baseline["clf"])
    cv = StratifiedKFold(5, shuffle=True, random_state=du.SEED)
    s = cross_val_predict(pipe, X, y, cv=cv, method="decision_function")
    return float(ev.evaluate(y, ev.decide_threshold(s), s)["auc"])


def drops(data: dict, ref: str, new: str, n_boot: int = N_BOOT) -> list:
    """Caída (referencia − conjunto nuevo) de cada sistema y diferencia de caídas LLM − SVM, con IC 95 %.

    Los dos conjuntos se remuestrean por separado; dentro de cada uno, las mismas réplicas para los dos
    sistemas. data[conjunto] = (y, {sistema: (score, umbral)}).
    """
    boot, point = {}, {}
    for name, seed in ((ref, du.SEED), (new, du.SEED + 1)):
        y, systems = data[name]
        idx = ev._boot_idx(len(y), n_boot, seed)
        for system, (score, threshold) in systems.items():
            pred = ev.decide_threshold(score, threshold)
            boot[name, system] = ev._boot_metrics(y, pred, score, idx)
            point[name, system] = ev.evaluate(y, pred, score)

    rows = []
    common = [s for s in data[ref][1] if s in data[new][1]]
    for metric in ("auc", "f1_fake"):
        per_system = {}
        for s in common:
            value = point[ref, s][metric] - point[new, s][metric]
            per_system[s] = (value, boot[ref, s][metric] - boot[new, s][metric])
        if {"llm", "svm"} <= set(per_system):
            (a, ba), (b, bb) = per_system["llm"], per_system["svm"]
            per_system["llm - svm"] = (a - b, ba - bb)
        for s, (value, reps) in per_system.items():
            lo, hi = np.nanpercentile(reps, [2.5, 97.5])
            rows.append({"referencia": ref, "conjunto": new, "metrica": metric, "sistema": s,
                         "caida": value, "inf": lo, "sup": hi})
    return rows


def two_by_two(data: dict, dev_ids, rewritten: pd.DataFrame, n_boot: int = N_BOOT,
               systems_to_use=("llm", "svm")) -> pd.DataFrame:
    """Efectos de reescribir y de la antigüedad sobre AUC y F1 Fake, con IC 95 %.

    dev_corto se limita a las noticias que están en dev_reescrito y se remuestrea emparejado con ellas.
    Un efecto positivo significa que el sistema empeora (al reescribir o al pasar a noticias recientes).
    """
    pos = pd.Series(range(len(dev_ids)), index=list(dev_ids)).loc[rewritten["Id_dev"].astype(int)].to_numpy()
    y, systems = data[SHORT]
    cells = {"antiguo_original": (y[pos], {s: (sc[pos], t) for s, (sc, t) in systems.items()}, 0),
             "antiguo_reescrito": (*data[REWRITTEN], 0),   # misma semilla y tamaño = mismas réplicas
             "reciente_original": (*data["originales"], 1),
             "reciente_reescrito": (*data["sinteticos"], 2)}
    if not np.array_equal(cells["antiguo_original"][0], cells["antiguo_reescrito"][0]):
        raise ValueError("dev_reescrito: las etiquetas no coinciden con las de su noticia de dev")
    rows = []
    for system in systems_to_use:
        if any(system not in c[1] for c in cells.values()):
            continue
        point, boot = {}, {}
        for name, (yy, sysd, seed) in cells.items():
            score, threshold = sysd[system]
            pred = ev.decide_threshold(score, threshold)
            point[name] = ev.evaluate(yy, pred, score)
            boot[name] = ev._boot_metrics(yy, pred, score, ev._boot_idx(len(yy), n_boot, du.SEED + seed))
        for metric in ("auc", "f1_fake"):
            def effects(v):
                ao, an, ro, rn = (v[c][metric] for c in cells)
                return {**{c: v[c][metric] for c in cells},
                        "reescribir (antiguo)": ao - an, "reescribir (reciente)": ro - rn,
                        "antigüedad (original)": ao - ro, "antigüedad (reescrito)": an - rn,
                        "reescribir (media)": ((ao - an) + (ro - rn)) / 2,
                        "antigüedad (media)": ((ao - ro) + (an - rn)) / 2,
                        "interacción": (ro - rn) - (ao - an)}
            reps = effects(boot)
            for name, value in effects(point).items():
                lo, hi = np.nanpercentile(reps[name], [2.5, 97.5])
                rows.append({"sistema": system, "metrica": metric, "tipo": "celda" if name in cells else "efecto",
                             "nombre": name, "valor": value, "inf": lo, "sup": hi})
    return pd.DataFrame(rows)


def cmd_evaluate(root: Path, data_dir: Path, scores_dir: Path) -> tuple:
    system, baseline = load_config(root)
    key = system["clave"]
    splits, media_re = load_corpus(root)
    new = load_new(data_dir)
    tr, dev = splits["train"], splits["dev"]
    svm = bl.make_pipe(baseline["kind"], 1.0, baseline["clf"]).fit(pp.prepare(tr, media_re), tr["label"])

    n = target_words(new)
    sets = {"dev": dev, SHORT: shorten(dev, n), **new}
    saved = root / "results" / "llm" / f"ajuste_dev_{key}__{system['prompt']}_k{system['k']}.csv"
    data, rows = {}, []
    for name, df in sets.items():
        y = df["label"].to_numpy()
        systems = {"svm": (bl.get_scores(svm, pp.prepare(df, media_re)), baseline["umbral"])}
        r = pd.read_csv(saved) if name == "dev" and saved.exists() else find_scores(scores_dir, name, key, df["Id"])
        if r is None:
            print(f"AVISO: sin puntuaciones completas del LLM para {name} (paso `puntuar`)")
        else:
            r = r.set_index("Id").loc[df["Id"]]
            if not np.array_equal(r["label"].to_numpy(), y):
                raise ValueError(f"{name}: las etiquetas de las puntuaciones no coinciden con los datos")
            systems["llm"] = (r["logit_diff"].to_numpy(), system["umbral"])
        data[name] = (y, systems)
        for model, (score, threshold) in systems.items():
            rows.append(metrics_row(name, model, y, score, threshold))
    rows += [{"conjunto": name, "modelo": "svm_interno", "n": len(df), "auc": internal_auc(df, media_re, baseline)}
             for name, df in new.items()]

    metrics = pd.DataFrame(rows)
    table = pd.DataFrame([r for ref in ("dev", SHORT) for name in new for r in drops(data, ref, name)])
    out = Path(scores_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metricas.csv", index=False)
    table.to_csv(out / "caidas.csv", index=False)

    cols = ["conjunto", "modelo", "n", "auc", "auc_inf", "auc_sup", "f1_fake", "f1_fake_inf", "f1_fake_sup",
            "precision", "recall", "pct_pred_fake"]
    print(f"\n(dev_corto = dev recortado a {n} palabras)\n")
    print(metrics[cols].round(3).to_string(index=False, na_rep="-"))
    print("\nCaídas respecto a cada referencia (positivo = peor en el conjunto nuevo):\n")
    print(table.round(3).to_string(index=False))
    if {REWRITTEN, "sinteticos", "originales"} <= set(new):
        effects = two_by_two(data, dev["Id"], new[REWRITTEN])
        effects.to_csv(out / "efectos_2x2.csv", index=False)
        print("\nDiseño 2×2 (efecto positivo = empeora):\n")
        print(effects.round(3).to_string(index=False))
    print(f"\nGuardado en {out}")
    return metrics, table


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluación en los conjuntos recientes.")
    ap.add_argument("paso", choices=["puntuar", "evaluar"])
    ap.add_argument("--root", default=None)
    ap.add_argument("--datos", default=None, help="carpeta con sinteticos.csv y originales.csv")
    ap.add_argument("--salida", default=None, help="carpeta de puntuaciones y tablas")
    ap.add_argument("--sin-dev-corto", action="store_true", help="no puntuar dev recortado (ahorra GPU)")
    ap.add_argument("--solo", nargs="+", choices=SETS, default=None,
                    help="puntuar solo estos conjuntos (sin dev recortado)")
    a = ap.parse_args(argv)
    root = Path(a.root) if a.root else du.project_root(Path(__file__).resolve().parent)
    data = Path(a.datos) if a.datos else root / "data" / "recent"
    out = Path(a.salida) if a.salida else root / "results" / "recent"
    if a.paso == "puntuar":
        cmd_score(root, data, out, short=not a.sin_dev_corto, only=a.solo)
    else:
        cmd_evaluate(root, data, out)


if __name__ == "__main__":
    main()
