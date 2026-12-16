"""Fine-tuning de un encoder en español para clasificar Fake / True (tarea B1).

Pregunta: un modelo afinado con las 676 noticias de train, ¿se comporta como el char-SVM (aprende
estilo y se hunde con el texto reescrito) o como el LLM (aguanta)?

Protocolo (nada se elige con dev ni con test):
  1. Entrada: el mismo texto limpio que el SVM (`preprocessing.prepare`), truncado a `MAX_LEN` tokens.
  2. Hiperparámetros con `GroupKFold` de 5 pliegues sobre train (grupos del EDA): tasa de aprendizaje
     y número de épocas por AUC medio de validación. Dev queda limpio.
  3. Modelo final con todo train y `SEMILLAS` semillas (el fine-tuning con pocos datos es inestable):
     puntúa dev, dev_corto, sintéticos, originales y dev_reescrito.
  4. Test, solo descriptivo: modelo entrenado con train + dev, como el SVM y los ejemplos del LLM en la
     evaluación final. Cada uso de test queda registrado (`evaluation.evaluate_predictions(final=True)`).

Puntuación: `logit_diff` = logit(Fake) − logit(True); umbral 0, como el resto de sistemas.

  python src/finetune_encoder.py cv --modelo beto        # GPU
  python src/finetune_encoder.py final --modelo beto     # GPU (usa la configuración elegida en cv)
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_utils as du          # noqa: E402
import evaluate_recent as er     # noqa: E402
import evaluation as ev          # noqa: E402
import preprocessing as pp       # noqa: E402

MODELOS = {
    "beto": "dccuchile/bert-base-spanish-wwm-cased",   # BERT en español (Cañete et al., 2020)
    "xlmr": "FacebookAI/xlm-roberta-base",             # multilingüe, como comparación
}
# MarIA (PlanTL-GOB-ES/roberta-base-bne) ya no tiene pesos publicados en Hugging Face (dic. 2026).
MAX_LEN = 512
BATCH = 16
LRS = (2e-5, 4e-5)
MAX_EPOCAS = 5
N_PLIEGUES = 5
SEMILLAS = (0, 1, 2)
SEMILLA_CV = 0
WARMUP, WEIGHT_DECAY = 0.1, 0.01
CONJUNTOS = ("dev", er.SHORT, "sinteticos", "originales", er.REWRITTEN)


# --- Datos ---

def load_sets(root: Path, data_dir: "Path | None" = None) -> tuple:
    """Textos limpios por conjunto: {nombre: DataFrame(Id, label, text[, Id_dev])} y los grupos de train.

    dev_corto se construye como en `evaluate_recent` (dev recortado a la mediana de palabras de
    sintéticos). Los conjuntos recientes que no estén en `data_dir` se omiten. Test lleva su etiqueta,
    pero solo se usa en `evaluate_test`, que registra el uso.
    """
    root = Path(root)
    splits, media_re = er.load_corpus(root)
    data_dir = Path(data_dir) if data_dir else root / "data" / "recent"
    try:
        new = er.load_new(data_dir)
    except FileNotFoundError:
        new = {}
    sets = {"train": splits["train"], "dev": splits["dev"], "test": splits["test"]}
    if "sinteticos" in new:
        sets[er.SHORT] = er.shorten(splits["dev"], er.target_words(new))
    sets.update(new)
    out = {}
    for name, df in sets.items():
        d = pd.DataFrame({"Id": df["Id"].to_numpy(), "label": df["label"].to_numpy().astype(int),
                          "text": pp.prepare(df, media_re).to_numpy()})
        if "Id_dev" in df:
            d["Id_dev"] = df["Id_dev"].to_numpy()
        if d["Id"].duplicated().any():
            raise ValueError(f"{name}: Ids repetidos")
        out[name] = d
    groups = du.group_ids(root, splits["train"])
    if pd.isna(groups).any():
        raise ValueError("Hay noticias de train sin grupo (results/eda/10_train_grupos.csv)")
    return out, groups


# --- Entrenamiento ---

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(nombre: str):
    """Tokenizador y modelo de clasificación (2 clases: 0 = True, 1 = Fake)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(nombre)
    model = AutoModelForSequenceClassification.from_pretrained(nombre, num_labels=2)
    return tok, model


def _encode(tok, texts, max_len: int):
    return tok(list(texts), truncation=True, max_length=max_len, padding=False)


def _batches(enc, labels, idx, batch: int, tok):
    for i in range(0, len(idx), batch):
        sel = idx[i:i + batch]
        feats = [{k: enc[k][j] for k in enc.keys()} for j in sel]
        b = tok.pad(feats, return_tensors="pt")
        if labels is not None:
            b["labels"] = torch.as_tensor(np.asarray(labels)[sel], dtype=torch.long)
        yield b


@torch.no_grad()
def predict(model, tok, texts, max_len: int = MAX_LEN, batch: int = 32) -> np.ndarray:
    """logit_diff = logit(Fake) − logit(True) de cada texto."""
    model.eval()
    dev = _device()
    enc = _encode(tok, texts, max_len)
    # ordenar por longitud acelera mucho la inferencia (menos relleno)
    orden = np.argsort([len(x) for x in enc["input_ids"]])
    out = np.empty(len(orden), dtype=np.float64)
    for i, b in zip(range(0, len(orden), batch), _batches(enc, None, orden, batch, tok)):
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            logits = model(**b).logits.float()
        out[orden[i:i + batch]] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
    return out


def train(nombre: str, texts, labels, epocas: int, lr: float, seed: int, eval_sets: "dict | None" = None,
          batch: int = BATCH, max_len: int = MAX_LEN, loader=None, log: bool = True):
    """Afina el modelo y devuelve (tok, model, historial).

    historial = [{epoca, perdida, segundos, <conjunto>: logit_diff de eval_sets[conjunto]}], una fila por
    época: sirve para elegir el número de épocas en la validación cruzada sin volver a entrenar.
    Con 2 GPU usa DataParallel; en GPU, precisión mixta (fp16).
    """
    set_seed(seed)
    tok, model = (loader or load)(nombre)
    dev = _device()
    model.to(dev)
    paralelo = torch.cuda.device_count() > 1
    net = torch.nn.DataParallel(model) if paralelo else model
    enc = _encode(tok, texts, max_len)
    n = len(labels)
    pasos = epocas * ((n + batch - 1) // batch)
    sin_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    params = [{"params": [p for k, p in model.named_parameters() if not k.endswith(sin_decay)],
               "weight_decay": WEIGHT_DECAY},
              {"params": [p for k, p in model.named_parameters() if k.endswith(sin_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=lr)
    calentamiento = int(WARMUP * pasos)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, calentamiento) if s < calentamiento
        else max(0.0, (pasos - s) / max(1, pasos - calentamiento)))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    rng = np.random.default_rng(seed)
    historial = []
    for epoca in range(1, epocas + 1):
        net.train()
        t0, perdidas = time.time(), []
        for b in _batches(enc, labels, rng.permutation(n), batch, tok):
            b = {k: v.to(dev) for k, v in b.items()}
            y = b.pop("labels")
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits = net(**b).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            perdidas.append(loss.item())
        fila = {"epoca": epoca, "perdida": float(np.mean(perdidas)), "segundos": time.time() - t0}
        for nombre_eval, txt in (eval_sets or {}).items():
            fila[nombre_eval] = predict(model, tok, txt, max_len)
        historial.append(fila)
        if log:
            print(f"    época {epoca}/{epocas}: pérdida {fila['perdida']:.4f} ({fila['segundos']:.0f} s)")
    return tok, model, historial


def _free():
    """Libera la memoria de la GPU (antes hay que hacer `del model, tok` en quien llama)."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --- 1. Validación cruzada (elegir tasa de aprendizaje y épocas) ---

def _auc(y, s) -> float:
    return float(ev.evaluate(y, ev.decide_threshold(s, 0.0), s).get("auc", np.nan))


def run_cv(clave: str, train_df: pd.DataFrame, groups, out_dir, lrs=LRS, max_epocas: int = MAX_EPOCAS,
           n_pliegues: int = N_PLIEGUES, seed: int = SEMILLA_CV, loader=None, **kw) -> pd.DataFrame:
    """AUC, F1 y % Fake de validación por (lr, pliegue, época). Reanudable: guarda tras cada pliegue."""
    path = Path(out_dir) / f"cv_{clave}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    hechas = pd.read_csv(path) if path.exists() else pd.DataFrame()
    filas = hechas.to_dict("records")
    folds = list(GroupKFold(n_splits=n_pliegues).split(train_df, train_df["label"], groups))
    y_all = train_df["label"].to_numpy()
    for lr in lrs:
        for k, (tr, va) in enumerate(folds):
            if len(hechas) and ((hechas["lr"] == lr) & (hechas["pliegue"] == k)).sum() == max_epocas:
                continue
            print(f"== {clave} lr={lr:g} pliegue {k + 1}/{n_pliegues} ({len(tr)} / {len(va)} noticias)")
            tok, model, hist = train(MODELOS.get(clave, clave), train_df["text"].iloc[tr], y_all[tr], max_epocas,
                                     lr, seed + k, {"val": train_df["text"].iloc[va]}, loader=loader, **kw)
            for h in hist:
                s, y = h["val"], y_all[va]
                pred = ev.decide_threshold(s, 0.0)
                filas.append({"modelo": clave, "lr": lr, "pliegue": k, "epoca": h["epoca"], "n_val": len(va),
                              "auc": _auc(y, s), "f1_fake": ev.evaluate(y, pred)["f1_fake"],
                              "pct_fake": float(pred.mean()), "perdida": h["perdida"], "segundos": h["segundos"]})
            pd.DataFrame(filas).to_csv(path, index=False)
            del model, tok
            _free()
    return pd.DataFrame(filas)


def cv_summary(cv: pd.DataFrame) -> pd.DataFrame:
    """Media y desviación entre pliegues por (modelo, lr, época)."""
    g = cv.groupby(["modelo", "lr", "epoca"])
    return g.agg(auc=("auc", "mean"), auc_sd=("auc", "std"), f1_fake=("f1_fake", "mean"),
                 pct_fake=("pct_fake", "mean"), pliegues=("pliegue", "nunique")).reset_index()


def choose_config(cv: pd.DataFrame) -> dict:
    """(lr, épocas) con mejor AUC medio de validación; a igualdad (±0,001), menos épocas y menor lr."""
    s = cv_summary(cv)
    s = s[s["pliegues"] == s["pliegues"].max()]
    mejor = s["auc"].max()
    cand = s[s["auc"] >= mejor - 0.001].sort_values(["epoca", "lr"])
    r = cand.iloc[0]
    return {"modelo": r["modelo"], "lr": float(r["lr"]), "epocas": int(r["epoca"]), "auc_cv": float(r["auc"]),
            "auc_cv_sd": float(r["auc_sd"]), "pliegues": int(r["pliegues"])}


# --- 2. Modelos finales ---

def run_final(clave: str, sets: dict, config: dict, out_dir, semillas=SEMILLAS, loader=None, **kw) -> list:
    """Por semilla: entrena con train y puntúa CONJUNTOS; entrena con train + dev y puntúa test.

    Guarda `scores_<clave>_s<semilla>.csv` (conjunto, Id, label, logit_diff; en test label = −1, como en
    los ficheros de puntuación del LLM). Reanudable por semilla y por parte.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nombre, hechos = MODELOS.get(clave, clave), []
    for seed in semillas:
        path = out_dir / f"scores_{clave}_s{seed}.csv"
        prev = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["conjunto"])
        partes = [prev]
        evaluar = [c for c in CONJUNTOS if c in sets and c not in set(prev["conjunto"])]
        if evaluar:
            print(f"== {clave} semilla {seed}: train → {', '.join(evaluar)}")
            tok, model, _ = train(nombre, sets["train"]["text"], sets["train"]["label"].to_numpy(),
                                  config["epocas"], config["lr"], 100 + seed, loader=loader, **kw)
            for c in evaluar:
                d = sets[c]
                partes.append(pd.DataFrame({"conjunto": c, "Id": d["Id"], "label": d["label"],
                                            "logit_diff": predict(model, tok, d["text"])}))
            del model, tok
            _free()
            pd.concat(partes, ignore_index=True).to_csv(path, index=False)
        if "test" in sets and "test" not in set(pd.concat(partes)["conjunto"]):
            print(f"== {clave} semilla {seed}: train + dev → test")
            trdev = pd.concat([sets["train"], sets["dev"]], ignore_index=True)
            tok, model, _ = train(nombre, trdev["text"], trdev["label"].to_numpy(), config["epocas"],
                                  config["lr"], 200 + seed, loader=loader, **kw)
            partes.append(pd.DataFrame({"conjunto": "test", "Id": sets["test"]["Id"], "label": -1,
                                        "logit_diff": predict(model, tok, sets["test"]["text"])}))
            del model, tok
            _free()
            pd.concat(partes, ignore_index=True).to_csv(path, index=False)
        hechos.append(path)
    return hechos


def is_complete(path, sets: dict) -> bool:
    if not Path(path).exists():
        return False
    d = pd.read_csv(path)
    return all(c in set(d["conjunto"]) for c in list(CONJUNTOS) + ["test"] if c in sets)


# --- 3. Análisis (CPU) ---

def load_scores(out_dir) -> pd.DataFrame:
    """Todas las puntuaciones en formato largo: modelo, semilla, conjunto, Id, label, logit_diff."""
    partes = []
    for p in sorted(Path(out_dir).glob("scores_*_s*.csv")):
        clave, s = p.stem.removeprefix("scores_").rsplit("_s", 1)
        partes.append(pd.read_csv(p).assign(modelo=clave, semilla=int(s)))
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()


def mean_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """Media de logit_diff de las semillas de cada modelo (el sistema que se compara)."""
    return (scores.groupby(["modelo", "conjunto", "Id"], sort=False)
            .agg(label=("label", "first"), logit_diff=("logit_diff", "mean"), semillas=("semilla", "nunique"))
            .reset_index())


def metrics_by_seed(scores: pd.DataFrame) -> pd.DataFrame:
    """Métricas de cada semilla y de la media, por modelo y conjunto (sin test)."""
    filas = []
    todas = pd.concat([scores.assign(semilla=scores["semilla"].astype(str)),
                       mean_scores(scores).assign(semilla="media")], ignore_index=True)
    for (m, sem, c), g in todas[todas["conjunto"] != "test"].groupby(["modelo", "semilla", "conjunto"], sort=False):
        y, s = g["label"].to_numpy(int), g["logit_diff"].to_numpy(float)
        filas.append({"modelo": m, "semilla": sem, **er.metrics_row(c, m, y, s, 0.0)})
    return pd.DataFrame(filas)


def seed_spread(tabla: pd.DataFrame) -> pd.DataFrame:
    """Variación entre semillas (sin la media) del AUC, F1 y % Fake por modelo y conjunto."""
    t = tabla[tabla["semilla"] != "media"]
    return (t.groupby(["modelo", "conjunto"], sort=False)
            .agg(auc_media=("auc", "mean"), auc_sd=("auc", "std"), auc_min=("auc", "min"), auc_max=("auc", "max"),
                 f1_media=("f1_fake", "mean"), f1_sd=("f1_fake", "std"), pct_fake=("pct_pred_fake", "mean"))
            .reset_index())


def reference_data(root: Path, sets_raw: "dict | None" = None, encoders: "pd.DataFrame | None" = None) -> dict:
    """data[conjunto] = (y, {sistema: (score, umbral)}) con svm, llm y los encoders (media de semillas).

    Mismo montaje que `evaluate_recent.cmd_evaluate`, para poder usar `drops` y `two_by_two`.
    """
    root = Path(root)
    system, baseline = er.load_config(root)
    key = system["clave"]
    splits, media_re = er.load_corpus(root)
    new = er.load_new(root / "data" / "recent")
    tr, dev = splits["train"], splits["dev"]
    import baselines as bl
    svm = bl.make_pipe(baseline["kind"], 1.0, baseline["clf"]).fit(pp.prepare(tr, media_re), tr["label"])
    sets = {"dev": dev, er.SHORT: er.shorten(dev, er.target_words(new)), **new}
    saved = root / "results" / "llm" / f"ajuste_dev_{key}__{system['prompt']}_k{system['k']}.csv"
    medias = mean_scores(encoders) if encoders is not None and len(encoders) else pd.DataFrame()
    data = {}
    for name, df in sets.items():
        y = df["label"].to_numpy()
        systems = {"svm": (bl.get_scores(svm, pp.prepare(df, media_re)), baseline["umbral"])}
        r = pd.read_csv(saved) if name == "dev" else er.find_scores(root / "results" / "recent", name, key, df["Id"])
        if r is not None:
            r = r.set_index("Id").loc[df["Id"]]
            if not np.array_equal(r["label"].to_numpy(), y):
                raise ValueError(f"{name}: etiquetas del LLM distintas")
            systems["llm"] = (r["logit_diff"].to_numpy(), system["umbral"])
        for m, g in (medias.groupby("modelo") if len(medias) else []):
            g = g[g["conjunto"] == name]
            if len(g) == len(df):
                g = g.set_index("Id").loc[df["Id"]]
                if not np.array_equal(g["label"].to_numpy(), y):
                    raise ValueError(f"{name}: etiquetas de {m} distintas")
                systems[m] = (g["logit_diff"].to_numpy(), 0.0)
        data[name] = (y, systems)
    data["_dev_ids"], data["_reescrito"] = dev["Id"], new.get(er.REWRITTEN)
    return data


def comparison_table(data: dict) -> pd.DataFrame:
    """AUC, F1 y % Fake con IC de cada sistema en cada conjunto."""
    filas = []
    for name, val in data.items():
        if name.startswith("_"):
            continue
        y, systems = val
        for s, (score, t) in systems.items():
            filas.append(er.metrics_row(name, s, y, score, t))
    return pd.DataFrame(filas)


def drops_table(data: dict, ref: str = er.SHORT, n_boot: int = 2000) -> pd.DataFrame:
    """Caída de cada sistema desde `ref` a cada conjunto nuevo (positivo = peor), con IC 95 %."""
    nuevos = [n for n in ("sinteticos", "originales", er.REWRITTEN) if n in data]
    return pd.DataFrame([r for n in nuevos for r in er.drops({k: v for k, v in data.items()
                                                               if not k.startswith("_")}, ref, n, n_boot)])


def errors_overlap(data: dict, a: str, b: str, conjunto: str = "dev") -> dict:
    """¿Fallan en las mismas noticias? phi entre los errores y tabla de aciertos cruzada."""
    y, systems = data[conjunto]
    ea = ev.decide_threshold(*systems[a]) != y
    eb = ev.decide_threshold(*systems[b]) != y
    phi = float(np.corrcoef(ea, eb)[0, 1]) if ea.std() and eb.std() else np.nan
    return {"conjunto": conjunto, "A": a, "B": b, "errores_A": int(ea.sum()), "errores_B": int(eb.sum()),
            "ambos": int((ea & eb).sum()), "solo_A": int((ea & ~eb).sum()), "solo_B": int((~ea & eb).sum()),
            "phi": phi}


def zscore_ensemble(data: dict, sistemas: list, conjunto: str, ref: str = "dev") -> np.ndarray:
    """Media de puntuaciones tipificadas con la media y desviación de `ref` (como en complementariedad)."""
    out = []
    for s in sistemas:
        r = data[ref][1][s][0]
        out.append((data[conjunto][1][s][0] - r.mean()) / r.std())
    return np.mean(out, axis=0)


def evaluate_test(root: Path, scores: pd.DataFrame, clave: str, quien: str, nota: str = "") -> pd.DataFrame:
    """Métricas en test (descriptivas) de la media de semillas de un modelo. Registra el uso de test."""
    m = mean_scores(scores)
    g = m[(m["modelo"] == clave) & (m["conjunto"] == "test")]
    preds = pd.DataFrame({"Id": g["Id"], "score": g["logit_diff"], "pred": ev.decide_threshold(g["logit_diff"], 0.0)})
    return ev.evaluate_predictions(root, preds, "test", f"encoder-{clave}", final=True, quien=quien,
                                   nota=nota)["metricas"]


# --- CLI ---

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paso", choices=("cv", "final"))
    ap.add_argument("--modelo", default="beto", help=f"clave de MODELOS {tuple(MODELOS)} o nombre de HF")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--out", default=None, help="carpeta de resultados (por defecto results/finetuning)")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "results" / "finetuning"
    sets, groups = load_sets(root)
    if a.paso == "cv":
        cv = run_cv(a.modelo, sets["train"], groups, out)
        print(cv_summary(cv).round(4).to_string(index=False))
        print(choose_config(cv))
    else:
        cfg = choose_config(pd.read_csv(out / f"cv_{a.modelo}.csv"))
        print("Configuración:", cfg)
        run_final(a.modelo, sets, cfg, out)


if __name__ == "__main__":
    main()
