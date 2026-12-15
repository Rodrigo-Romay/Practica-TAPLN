"""Diseño 2×2: dev reescrito con el mismo generador que los sintéticos.

Pregunta: la caída del LLM en `sinteticos` (AUC -0,18 frente a dev_corto) ¿se debe a que las noticias son
recientes o a que el generador neutraliza el estilo? Para separarlo hace falta pasar noticias ANTIGUAS
(dev) por el MISMO generador, prompt y parámetros:

                       estilo original      estilo neutralizado
    antiguo (dev)      dev_corto            dev_reescrito   <- este script
    reciente           originales           sinteticos

Pasos (desde la raíz del proyecto):

  python src/rewrite_dev.py material    # local: elige noticias de dev y prepara el material
  python src/rewrite_dev.py generar     # GPU (Kaggle): Qwen3-8B, mismo PROMPT que extract_claims
  (revisar a mano data/recent/dev_reescrito_sin_revisar.csv: columna `revisado`=si y `notas`)
  python src/rewrite_dev.py final       # local: deja data/recent/dev_reescrito.csv equilibrado

Cuidados para que la comparación con `sinteticos` sea limpia:
  - mismo PROMPT, mismo modelo, mismos parámetros y semilla (se importan de extract_claims);
  - el material de las dos clases es de la misma forma (titular + principio de la noticia) y sus longitudes
    siguen la distribución de los materiales de los sintéticos;
  - se evita material con cifras anonimizadas (*NUMBER*) o URL, que el generador copiaría;
  - los titulares en MAYÚSCULAS (15 % de las Fake y 1,5 % de las True en train) se pasan a minúsculas con
    inicial en mayúscula: si no, el propio formato del material delataría la clase;
  - se quitan créditos, datelines, agencias y medios con las mismas reglas del preprocesado.
Solo usa dev, nunca test.
"""
import argparse
import re
import sys
from argparse import Namespace
from itertools import cycle
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_utils as du             # noqa: E402
import extract_claims as ec         # noqa: E402
import preprocessing as pp          # noqa: E402

ROOT = ec.ROOT
RECENT = ec.RECENT
PER_CLASS = 70          # los sintéticos pasaron de 148 generados a 54+54 aprobados; se parte con margen
DEFAULT_LENGTHS = (23, 26, 27, 29)
MIN_MATERIAL = 15       # palabras mínimas del material
PLACEHOLDER = re.compile(r"\*(?:NUMBER|URL)\*", re.I)
DATELINE_CAPS = re.compile(r"\b[A-ZÁÉÍÓÚÑ]{2,}(?: [A-ZÁÉÍÓÚÑ]{2,})?\s*\.\s?[-–—]+\s")   # «CDMX.- », «MEX.- »


def material_lengths(path: Path) -> list:
    """Longitudes (palabras) de los materiales de los sintéticos, para imitar su distribución."""
    if path.exists():
        sheet = ec.read_sheet(path)
        lengths = sheet["material"].map(ec.n_words)
        lengths = lengths[lengths >= MIN_MATERIAL].tolist()
        if lengths:
            return lengths
    return list(DEFAULT_LENGTHS)


def clean_material(s: str, media_re) -> str:
    """Quita créditos, datelines, agencias y medios (no toca las cifras, que aquí no hay)."""
    for name, pat in pp.LEAK_PATTERNS.items():
        if name != "mencion_hashtag":
            s = pat.sub(" ", s)
    s = DATELINE_CAPS.sub(" ", s)
    return " ".join(media_re.sub(" ", s).split()) if media_re is not None else " ".join(s.split())


def sentence_case(headline: str) -> str:
    h = " ".join(str(headline).split())
    return h.capitalize() if h.isupper() else h


def build_material(dev: pd.DataFrame, lengths: list, media_re=None, per_class: int = PER_CLASS,
                   seed: int = ec.SEED) -> pd.DataFrame:
    """Hasta `per_class` noticias por clase, con su material de entrada. Las dos clases siguen las mismas longitudes."""
    rows = []
    for label, cat in ((1, "Fake"), (0, "True")):
        pool = dev[dev["label"] == label].sample(frac=1, random_state=seed)
        targets = cycle(lengths)
        n_class = 0
        for r in pool.itertuples():
            if n_class >= per_class:
                break
            body = pp.body_text(r.Headline, r.Text)
            lead = ec.lead(r.Headline, body, next(targets))   # se mira antes de cambiar mayúsculas
            if PLACEHOLDER.search(lead):
                continue
            lead = ec.lead(sentence_case(r.Headline), body, ec.n_words(lead))
            material = clean_material(lead, media_re)
            if ec.n_words(material) < MIN_MATERIAL:
                continue
            rows.append(dict(Id_dev=r.Id, Category=cat, label=label, Topic=r.Topic,
                             Headline_original=r.Headline, material=material, palabras=ec.n_words(material)))
            n_class += 1
    return pd.DataFrame(rows)


# --- 1. Material (local) ---

def cmd_material(a):
    splits = du.load_clean_splits(ROOT)
    media_re = pp.media_regex_from_splits(splits)
    lengths = material_lengths(Path(a.lengths))
    out = build_material(splits["dev"], lengths, media_re, a.per_class)
    path = Path(a.material)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8")
    print(f"{len(out)} materiales -> {path}")
    print(out.groupby("Category")["palabras"].describe().round(1).to_string())
    print("\nTemas:\n" + out.groupby(["Category", "Topic"]).size().unstack(0).fillna(0).astype(int).to_string())


# --- 2. Generación (GPU) ---

def cmd_generar(a):
    ec.check_generator(a.model)
    jobs = pd.read_csv(a.material, keep_default_na=False)
    out = Path(a.out)
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} ya existe (puede tener revisiones). Usa --overwrite o cambia --out.")
    print(f"a generar: {jobs['Category'].value_counts().to_dict()}")
    tok, model = ec.load(a.model, a.quant)
    rows, failed = [], {"Fake": 0, "True": 0}
    for i, job in enumerate(jobs.itertuples(), 1):
        parsed = ec.parse_output(ec.generate(tok, model, ec.PROMPT.format(material=job.material)))
        if parsed is None:
            failed[job.Category] += 1
            continue
        rows.append(dict(revisado="", Category=job.Category, material=job.material, Headline=parsed[0],
                         Text=parsed[1], notas="", label=job.label, kind="dev", Source="", Link="", Date="",
                         origin="dev_reescrito", generador=a.model, Id_dev=job.Id_dev, Topic=job.Topic))
        ec.write_sheet(pd.DataFrame(rows), out)
        print(f"  {i}/{len(jobs)} {job.Category}: {parsed[0][:80]}", flush=True)
    print(f"\n{len(rows)} textos -> {out}\ndescartados por formato o longitud: {failed}")


# --- 3. Conjunto final tras la revisión manual (local) ---

def cmd_final(a):
    ec.cmd_final(Namespace(reviewed=a.reviewed, out=a.final, per_class=a.per_class))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Dev reescrito con el generador de los sintéticos (diseño 2×2).")
    ap.add_argument("paso", choices=["material", "generar", "final"])
    ap.add_argument("--material", default=str(RECENT / "dev_material.csv"))
    ap.add_argument("--lengths", default=str(RECENT / "sinteticos_sin_revisar.csv"),
                    help="hoja de los sintéticos, de la que se toma la longitud del material")
    ap.add_argument("--out", default=str(RECENT / "dev_reescrito_sin_revisar.csv"), help="salida de generar")
    ap.add_argument("--reviewed", default=str(RECENT / "dev_reescrito_sin_revisar.csv"))
    ap.add_argument("--final", default=str(RECENT / "dev_reescrito.csv"), help="salida de final")
    ap.add_argument("--model", default=ec.GENERATOR)
    ap.add_argument("--quant", default=None, help="4bit para cuantizar")
    ap.add_argument("--per-class", type=int, default=None, help="máximo por clase")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.paso == "material" and a.per_class is None:
        a.per_class = PER_CLASS
    {"material": cmd_material, "generar": cmd_generar, "final": cmd_final}[a.paso](a)


if __name__ == "__main__":
    main()
