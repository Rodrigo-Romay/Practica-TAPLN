"""Sensibilidad de Gemma 4 a la entrada (configuración congelada, sin ajustar nada).

¿Cómo cambia la decisión si cambia lo que se le da? Cinco pruebas, todas descriptivas:

  A. material      las ~25 palabras de partida del generador, sin reescribir (separa recortar de reescribir)
  B. contextual    entradas vacías ("N/A"...) para estimar el sesgo de nivel (Zhao et al., 2021)
  C. fecha         aviso "las noticias pueden ser posteriores a tu entrenamiento" en las 4 casillas del 2x2
  D. palabras      dev recortado a 25, 50 y 100 palabras de cuerpo
  E. titular       dev sin titular y solo con el titular

  python src/sensibilidad_entrada.py puntuar   # GPU (Kaggle): puntúa; reanudable
  python src/sensibilidad_entrada.py evaluar   # CPU: tablas frente a las puntuaciones congeladas
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_utils as du             # noqa: E402
import evaluate_recent as er        # noqa: E402
import evaluation as ev             # noqa: E402
import llm                          # noqa: E402
import rewrite_dev as rd            # noqa: E402

KEY = "gemma4-31b"
NO_BODY = "no disponible"
WORDS = (25, 50, 100)
CONTEXT_FREE = (("N/A", "N/A"), ("[MASK]", "[MASK]"), (llm.NO_HEADLINE, ""))   # (titular, cuerpo)
DATE_NOTICE = (" Puede haber noticias posteriores a tu fecha de entrenamiento: "
               "que no conozcas un hecho no implica que sea falso.")
CELLS = ("dev_corto", "dev_reescrito", "originales", "sinteticos")   # casillas del 2x2
OUT_DIR = Path("results") / "sensibilidad_entrada"


# --- Entradas de cada prueba ---

def material_inputs(material: pd.DataFrame, media_re) -> pd.DataFrame:
    """Titular y principio del texto tal como los recibió el generador. El Id es el de dev."""
    heads, bodies = [], []
    for h, m in zip(material["Headline_original"], material["material"]):
        head = rd.clean_material(rd.sentence_case(h), media_re)
        body = m[len(head):].lstrip(" .:-") if m.startswith(head) else m
        heads.append(head or llm.NO_HEADLINE)
        bodies.append(body or NO_BODY)
    return pd.DataFrame({"Id": material["Id_dev"].to_numpy(), "label": material["label"].to_numpy(),
                         "headline": heads, "body": bodies})


def context_free_inputs() -> pd.DataFrame:
    return pd.DataFrame({"Id": range(1, len(CONTEXT_FREE) + 1), "label": 0,
                         "headline": [h for h, _ in CONTEXT_FREE], "body": [b or NO_BODY for _, b in CONTEXT_FREE]})


def headline_only(inputs: pd.DataFrame) -> pd.DataFrame:
    return inputs.assign(body=NO_BODY)


def build_jobs(root: Path, data: Path) -> list:
    """[(nombre, entradas, prompt)] en orden de prioridad. Lo que falta en `data` se salta."""
    splits, media_re = er.load_corpus(root)
    dev, base = splits["dev"], llm.PROMPTS["base"]
    jobs = []

    def have(name):
        return (Path(data) / f"{name}.csv").exists()

    if have("dev_material"):
        jobs.append(("material", material_inputs(pd.read_csv(Path(data) / "dev_material.csv"), media_re), base))
    jobs.append(("contextual", context_free_inputs(), base))

    sets = er.load_new(data)
    words = er.target_words(sets)
    short = er.shorten(dev, words)
    if "dev_reescrito" in sets:      # dev_corto solo con las noticias que se reescribieron
        ids = set(sets["dev_reescrito"]["Id_dev"].astype(int))
        sets["dev_corto"] = short[short["Id"].isin(ids)]
    for name in CELLS:
        if name in sets:
            jobs.append((f"fecha_{name}", llm.llm_inputs(sets[name], media_re), base + DATE_NOTICE))

    jobs.append(("sin_titular", llm.llm_inputs(dev, media_re, with_headline=False), base))
    jobs.append(("solo_titular", headline_only(llm.llm_inputs(dev, media_re)), base))
    for n in (50, 100, 25):
        jobs.append((f"palabras_{n}", llm.llm_inputs(er.shorten(dev, n), media_re), base))
    return jobs


# --- 1. Puntuar (GPU) ---

def cmd_score(root: Path, data: Path, out: Path, only=None, loader=None) -> list:
    import experiments as ex
    system, _ = er.load_config(root)
    splits, media_re = er.load_corpus(root)
    train_in = llm.llm_inputs(splits["train"], media_re)
    examples = llm.select_examples(train_in, system["k"], er.EXAMPLE_SEED, er.EXAMPLE_WORDS)
    jobs = [j for j in build_jobs(root, data) if not only or j[0] in only]
    print("a puntuar:", {name: len(inp) for name, inp, _ in jobs})

    m = ex.MODELOS[KEY]
    tok, model = (loader or llm.load_model)(m["name"], m.get("quant"))
    saved = root / "results" / "llm" / f"ajuste_dev_{KEY}__{system['prompt']}_k{system['k']}.csv"
    if saved.exists():   # el montaje reproduce las puntuaciones congeladas
        dev_in = llm.llm_inputs(splits["dev"], media_re).head(er.CHECK_N)
        path = er.scores_path(out, "comprobacion", KEY, dev_in, examples, llm.PROMPTS[system["prompt"]])
        er.check_reproduction(saved, llm.run(model, tok, dev_in, path, examples=examples,
                                             system=llm.PROMPTS[system["prompt"]]))
    paths = []
    for name, inputs, prompt in jobs:
        path = er.scores_path(out, name, KEY, inputs, examples, prompt)
        print(f"== {name}: {len(inputs)} noticias -> {path.name}")
        llm.run(model, tok, inputs, path, examples=examples, system=prompt)
        paths.append(path)
    return paths


# --- 2. Métricas (CPU) ---

def latest(folder: Path, name: str) -> "pd.DataFrame | None":
    files = sorted(Path(folder).glob(f"scores_{name}_{KEY}_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    return pd.read_csv(files[0]) if files else None


def paired(y, new, ref, n_boot: int = er.N_BOOT) -> dict:
    """AUC, F1 y % Fake de `new` y `ref` (puntuaciones sobre las mismas noticias) y su diferencia con IC."""
    y, new, ref = np.asarray(y), np.asarray(new, float), np.asarray(ref, float)
    pn, pr = (new > 0).astype(int), (ref > 0).astype(int)
    d = ev.paired_bootstrap(y, pn, pr, new, ref, n_boot=n_boot)
    en, er_ = ev.evaluate(y, pn, new), ev.evaluate(y, pr, ref)
    return {"n": len(y), "auc_ref": er_["auc"], "auc_new": en["auc"], "dif_auc": d["dif_auc"],
            "dif_auc_inf": d["dif_auc_inf"], "dif_auc_sup": d["dif_auc_sup"],
            "f1_ref": er_["f1_fake"], "f1_new": en["f1_fake"],
            "pct_fake_ref": er_["pct_pred_fake"], "pct_fake_new": en["pct_pred_fake"],
            "pct_fake_real": float(y.mean())}


def aligned(new: pd.DataFrame, ref: pd.DataFrame, new_id: str = "Id", ref_id: str = "Id") -> pd.DataFrame:
    """Une dos tablas de puntuaciones por noticia: columnas label, new y ref."""
    m = new[[new_id, "label", "logit_diff"]].merge(ref[[ref_id, "logit_diff"]], left_on=new_id, right_on=ref_id,
                                                    suffixes=("_new", "_ref"))
    return m.rename(columns={"logit_diff_new": "new", "logit_diff_ref": "ref"})[["label", "new", "ref"]]


def shift_mean(y, new, ref, n_boot: int = er.N_BOOT) -> pd.DataFrame:
    """Cambio medio del margen (new - ref) por clase, con IC 95 % por bootstrap."""
    y, d = np.asarray(y), np.asarray(new, float) - np.asarray(ref, float)
    rng, rows = np.random.default_rng(du.SEED), []
    for label, name in ((0, "True"), (1, "Fake")):
        x = d[y == label]
        means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
        rows.append({"clase": name, "n": len(x), "cambio_medio": float(x.mean()),
                     "inf": float(np.percentile(means, 2.5)), "sup": float(np.percentile(means, 97.5))})
    return pd.DataFrame(rows)


def ece(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if (idx == b).any()))


def context_bias(free: pd.DataFrame) -> float:
    """Sesgo de nivel: media del margen sobre entradas sin contenido."""
    return float(free["logit_diff"].mean())


def calibrate_table(sets: dict, bias: float) -> pd.DataFrame:
    """Restar el sesgo al margen: % Fake, F1, ECE y AUC antes y después. `sets` = {nombre: (puntuaciones, y)}."""
    rows = []
    for name, (s, y) in sets.items():
        s, y = np.asarray(s, float), np.asarray(y)
        a, b = ev.evaluate(y, (s > 0).astype(int), s), ev.evaluate(y, (s - bias > 0).astype(int), s - bias)
        rows.append({"conjunto": name, "n": len(y), "pct_fake_real": float(y.mean()),
                     "pct_fake_antes": a["pct_pred_fake"], "pct_fake_despues": b["pct_pred_fake"],
                     "f1_antes": a["f1_fake"], "f1_despues": b["f1_fake"],
                     "ece_antes": ece(y, expit(s)), "ece_despues": ece(y, expit(s - bias)), "auc": a["auc"]})
    return pd.DataFrame(rows)


def reference_sets(root: Path) -> dict:
    """Puntuaciones congeladas (prompt base, k = 8): dev, test (solo descriptivo) y los conjuntos recientes."""
    rec = root / "results" / "recent"
    out = {"dev": pd.read_csv(root / "results" / "llm" / f"ajuste_dev_{KEY}__base_k8.csv"),
           "test": pd.read_csv(root / "results" / "final" / f"test_{KEY}__base_k8.csv")}
    for name in CELLS:
        df = latest(rec, name)
        if df is not None:
            out[name] = df
    return out


def cmd_evaluate(root: Path, scores: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    ref = reference_sets(root)
    rew = pd.read_csv(root / "data" / "recent" / "dev_reescrito.csv", keep_default_na=False)
    to_dev = dict(zip(rew["Id"], rew["Id_dev"]))
    tables = {}

    def save(name, df):
        tables[name] = df
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.round(3).to_string(index=False)}")

    # A. material frente a dev_corto y dev_reescrito, emparejados por noticia de dev
    mat = latest(scores, "material")
    if mat is not None:
        rewritten = ref["dev_reescrito"].assign(Id=lambda d: d["Id"].map(to_dev))
        rows = []
        for name, base in (("dev_corto", ref["dev_corto"]), ("dev_reescrito", rewritten)):
            m = aligned(mat, base)
            rows.append({"comparacion": f"material frente a {name}", **paired(m["label"], m["new"], m["ref"])})
        m = aligned(rewritten, ref["dev_corto"])
        rows.append({"comparacion": "dev_reescrito frente a dev_corto", **paired(m["label"], m["new"], m["ref"])})
        save("material", pd.DataFrame(rows))

    # B. calibración contextual
    free = latest(scores, "contextual")
    if free is not None:
        bias = context_bias(free)
        print(f"\nsesgo contextual = {bias:.2f} (margen medio de {len(free)} entradas sin contenido)")
        sets = {k: (v["logit_diff"], v["label"]) for k, v in ref.items()}
        tab = calibrate_table(sets, bias).assign(sesgo=bias)
        save("contextual", tab)

    # C. aviso de fecha
    rows, shifts = [], []
    for name in CELLS:
        new = latest(scores, f"fecha_{name}")
        if new is None or name not in ref:
            continue
        m = aligned(new, ref[name])
        rows.append({"casilla": name, **paired(m["label"], m["new"], m["ref"])})
        shifts.append(shift_mean(m["label"], m["new"], m["ref"]).assign(casilla=name))
    if rows:
        save("fecha", pd.DataFrame(rows))
        save("fecha_cambio_margen", pd.concat(shifts, ignore_index=True))

    # D y E. dev con otra entrada, frente a dev completo
    rows = []
    for name in ("sin_titular", "solo_titular", *(f"palabras_{n}" for n in WORDS)):
        new = latest(scores, name)
        if new is not None:
            m = aligned(new, ref["dev"])
            rows.append({"variante": name, **paired(m["label"], m["new"], m["ref"])})
    if rows:
        save("entrada_dev", pd.DataFrame(rows))
    return tables


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Sensibilidad de Gemma 4 a la entrada.")
    ap.add_argument("paso", choices=["puntuar", "evaluar"])
    ap.add_argument("--datos", default=str(root / "data" / "recent"), help="carpeta con dev_material.csv, etc.")
    ap.add_argument("--salida", default=str(root / OUT_DIR), help="carpeta de puntuaciones y tablas")
    ap.add_argument("--solo", nargs="+", default=None, help="solo estas pruebas (nombres de puntuación)")
    a = ap.parse_args(argv)
    if a.paso == "puntuar":
        cmd_score(root, Path(a.datos), Path(a.salida), only=a.solo)
    else:
        cmd_evaluate(root, Path(a.salida), Path(a.salida))


if __name__ == "__main__":
    main()
