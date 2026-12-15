"""Del desmentido al bulo: prepara conjuntos Fake/True posteriores al corte de los LLM.

Pasos (desde la raíz del proyecto), con data/recent/recent.csv ya creado por scrape_recent.py:

  python src/extract_claims.py revision     # local: crea/actualiza revision.csv (se rellena A MANO)
  python src/extract_claims.py originales   # local, sin LLM: bulos copiados a mano + noticias reales
  python src/extract_claims.py generar      # GPU (Kaggle): textos sintéticos de las dos clases
  python src/extract_claims.py final        # local: se queda con los sintéticos aprobados a mano

Diseño para que no se pueda adivinar la clase por cómo se ha fabricado el texto:
  - Fake y True pasan por el mismo modelo, el mismo prompt y los mismos parámetros.
  - El material de entrada tiene una longitud comparable: la afirmación falsa (escrita a mano) o el
    titular y primeras frases de una noticia real, recortados a un número parecido de palabras.
  - El generador no es de la familia del clasificador (Gemma 4).
  - Las dos clases quedan equilibradas.

El titular de un desmentido NO sirve como afirmación falsa: quitar «No,» deja la frase verdadera.
Por eso `afirmacion_falsa` se escribe a mano.

Salidas en data/recent/ (no versionado). Las hojas que se editan a mano van con «;» y UTF-8 con BOM
para abrirlas en Excel.
"""
import argparse
import re
import shutil
from itertools import cycle
from math import ceil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RECENT = ROOT / "data" / "recent"

GENERATOR = "Qwen/Qwen3-8B"
CLASSIFIER_FAMILY = "gemma"   # el generador no puede ser de la familia del clasificador
MIN_CLAIM = 8                 # palabras mínimas de la afirmación falsa
MIN_ORIGINAL = 20             # palabras mínimas de un bulo original
MIN_OUTPUT = 40               # palabras mínimas de un texto generado
SPARE_TRUE = 1.2              # True de reserva por si la revisión descarta alguna
SEED = 0
YES = {"si", "sí", "s", "x", "1", "yes"}

MULTIMEDIA = re.compile(r"\b(v[ií]deo|imagen|imágenes|foto|fotos|fotograf|audio|captura|mapa|grabaci|"
                        r"estandarte|cartel|clip|montaje|creada con ia|editada)\b", re.I)
ROUNDUP = re.compile(r"\b(bulos sobre|m[aá]s de \d+ bulos|gu[ií]a|c[oó]mo saber|explicativo|"
                     r"desinformaciones difundidas|bulos que|nueve ocasiones)\b", re.I)

PROMPT = (
    "Escribe una noticia breve en español a partir del material.\n"
    "- Un titular y un cuerpo de 80 a 130 palabras.\n"
    "- Tono periodístico neutro.\n"
    "- Presenta el contenido del material como los hechos de la noticia, sin valorar si son ciertos "
    "y sin mencionar verificadores.\n"
    "- No añadas cifras, nombres, fechas ni citas que no estén en el material.\n"
    "Responde solo con este formato:\nTITULAR: ...\nTEXTO: ...\n\n"
    "Material: {material}")

SHEET_COLS = ["Link", "Date", "Source", "tipo_sugerido", "desmentido", "cita_sugerida",
              "usar", "afirmacion_falsa", "bulo_original", "notas"]
CORPUS_COLS = ["Id", "Category", "Topic", "Source", "Headline", "Text", "Link", "label", "Date", "kind", "origin"]


# --- utilidades ---

def n_words(s):
    return len(str(s).split())


def is_yes(s):
    return str(s).strip().lower() in YES


def read_sheet(path):
    """Lee una hoja editada a mano (separador «;» o «,», UTF-8 o la codificación de Excel en Windows)."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Falta {path}")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            with open(path, encoding=enc) as f:
                header = f.readline()
            sep = ";" if header.count(";") > header.count(",") else ","
            return pd.read_csv(path, sep=sep, encoding=enc, dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"No se puede leer {path}: guárdalo como «CSV UTF-8»")


def write_sheet(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():   # copia de seguridad: contiene trabajo manual
        shutil.copy(path, path.with_suffix(".bak.csv"))
    df.to_csv(path, sep=";", index=False, encoding="utf-8-sig")


def write_dataset(rows, path, extra=()):
    """Mezcla, numera y guarda un conjunto con las columnas del corpus (más `extra`); informa del equilibrio."""
    out = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    out["Id"] = range(1, len(out) + 1)
    out["Topic"] = ""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out[CORPUS_COLS + list(extra)].to_csv(path, index=False, encoding="utf-8")
    print(f"\n{len(out)} textos -> {path}")
    summary = out.assign(palabras=out["Text"].map(n_words)).groupby("Category")["palabras"].agg(["count", "median"])
    print(summary.to_string())
    n = len(out) // 2
    if n < 50:
        print(f"AVISO: {n} por clase; con menos de 50 los intervalos serán muy anchos.")


def real_news(df, n):
    real = df[df["kind"] == "noticia"]
    return real.sample(min(n, len(real)), random_state=SEED)


def lead(headline, text, target):
    """Titular más el principio del texto, cortado en el signo de puntuación más cercano a `target` palabras."""
    head = str(headline).strip().rstrip(".") + "."
    options, taken = [head], head
    for chunk in re.split(r"(?<=[.!?,;:])\s+", " ".join(str(text).split())):
        taken = f"{taken} {chunk}"
        options.append(taken.rstrip(",;:"))
        if n_words(taken) >= target:
            break
    return min(options, key=lambda s: abs(n_words(s) - target))


def truncate(text, target):
    """Recorta a unas `target` palabras, terminando en punto si no se pierde demasiado."""
    words = str(text).split()
    cut = " ".join(words[:target])
    end = max(cut.rfind(c) for c in ".!?")
    return cut[:end + 1] if len(words) > target and end > len(cut) * 0.6 else cut


# --- 1. Hoja de revisión (local) ---

def kind_of(headline):
    if ROUNDUP.search(headline):
        return "resumen"
    if MULTIMEDIA.search(headline):
        return "multimedia"
    return "textual"


def quoted_claim(text, max_words=150):
    """Fragmento que sigue a «Lo que circula:» (Maldita). Es una sugerencia: hay que revisarla."""
    _, found, after = str(text).partition("Lo que circula:")
    return " ".join(after.split()[:max_words]) if found else ""


def build_sheet(df, previous=None):
    """Filas nuevas de la hoja de revisión añadidas a las que ya había, sin tocar lo escrito a mano."""
    d = df[df["kind"] == "desmentido"]
    new = pd.DataFrame({
        "Link": d["Link"], "Date": d["Date"], "Source": d["Source"],
        "tipo_sugerido": d["Headline"].map(kind_of), "desmentido": d["Headline"],
        "cita_sugerida": d["Text"].map(quoted_claim),
        "usar": "", "afirmacion_falsa": "", "bulo_original": "", "notas": ""})
    new = new.assign(_order=new["tipo_sugerido"].ne("textual")).sort_values(
        ["_order", "Date"], ascending=[True, False])[SHEET_COLS]
    if previous is None:
        return new.reset_index(drop=True)
    new = new[~new["Link"].isin(previous["Link"])]
    return pd.concat([previous, new], ignore_index=True).fillna("")


def cmd_revision(a):
    path = Path(a.revision)
    previous = read_sheet(path) if path.exists() else None
    sheet = build_sheet(pd.read_csv(a.inp), previous)
    write_sheet(sheet, path)
    added = len(sheet) - (0 if previous is None else len(previous))
    print(f"{path}: {len(sheet)} desmentidos ({added} nuevos)")
    print(sheet["tipo_sugerido"].value_counts().to_string())
    print(f"marcados para usar: {sheet['usar'].map(is_yes).sum()}")


# --- 2. Bulos originales (local, sin LLM) ---

def cmd_originales(a):
    sheet = read_sheet(a.revision)
    fakes = sheet[sheet["usar"].map(is_yes) & (sheet["bulo_original"].map(n_words) >= MIN_ORIGINAL)]
    df = pd.read_csv(a.inp)
    n = min(len(fakes), int((df["kind"] == "noticia").sum()), a.per_class or len(fakes))
    if n == 0:
        raise SystemExit(f"No hay filas con usar=si y bulo_original de al menos {MIN_ORIGINAL} palabras.")
    fakes = fakes.sample(n, random_state=SEED)
    trues = real_news(df, n)
    rows = [dict(Category="Fake", Source=r.Source, Headline="", Text=" ".join(r.bulo_original.split()),
                 Link=r.Link, label=1, Date=r.Date, kind="bulo", origin="original_citado")
            for r in fakes.itertuples()]
    # Cada noticia real se recorta a la longitud de un bulo, para que la longitud no delate la clase
    rows += [dict(Category="True", Source=r.Source, Headline="", Text=truncate(r.Text, n_words(f)),
                  Link=r.Link, label=0, Date=r.Date, kind="noticia", origin="real_recortada")
             for r, f in zip(trues.itertuples(), fakes["bulo_original"])]
    write_dataset(rows, a.out or RECENT / "originales.csv")


# --- 3. Generación (GPU) ---

def check_generator(name):
    if CLASSIFIER_FAMILY in name.lower():
        raise SystemExit(f"El generador ({name}) no puede ser de la familia del clasificador "
                         f"({CLASSIFIER_FAMILY}). Usa, por ejemplo, {GENERATOR}.")


def load(name, quant):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    kw = {"device_map": "auto"} if torch.cuda.is_available() else {"dtype": torch.float32}
    if quant == "4bit" and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    elif torch.cuda.is_available():
        kw["dtype"] = torch.float16
    torch.manual_seed(SEED)
    return tok, AutoModelForCausalLM.from_pretrained(name, **kw).eval()


def generate(tok, model, prompt, max_new=400):
    import torch
    msgs = [{"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True, enable_thinking=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=True, temperature=0.7,
                             top_p=0.9, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    txt = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()


def parse_output(s):
    """(titular, texto) de la respuesta, o None si no sigue el formato o es demasiado corta."""
    m = re.search(r"TITULAR:\**\s*(.+?)\s*\n+\**TEXTO:\**\s*(.+)", s, flags=re.S)
    if not m:
        return None
    headline, text = (" ".join(g.split()).strip("* ") for g in m.groups())
    return (headline, text) if n_words(text) >= MIN_OUTPUT else None


def generation_jobs(sheet, df, per_class=None):
    """Material de entrada de las dos clases, con longitudes comparables."""
    fakes = sheet[sheet["usar"].map(is_yes) & (sheet["afirmacion_falsa"].map(n_words) >= MIN_CLAIM)]
    if per_class:
        fakes = fakes.head(per_class)
    if not len(fakes):
        raise SystemExit(f"No hay filas con usar=si y afirmacion_falsa de al menos {MIN_CLAIM} palabras.")
    jobs = [dict(Category="Fake", label=1, kind="bulo", Source=r.Source, Link=r.Link, Date=r.Date,
                 material=" ".join(r.afirmacion_falsa.split())) for r in fakes.itertuples()]
    lengths = cycle([n_words(j["material"]) for j in jobs])
    for r in real_news(df, ceil(len(jobs) * SPARE_TRUE)).itertuples():
        jobs.append(dict(Category="True", label=0, kind="noticia", Source=r.Source, Link=r.Link, Date=r.Date,
                         material=lead(r.Headline, r.Text, next(lengths))))
    return jobs


def cmd_generar(a):
    check_generator(a.model)
    jobs = generation_jobs(read_sheet(a.revision), pd.read_csv(a.inp), a.per_class)
    count = pd.Series([j["Category"] for j in jobs]).value_counts()
    print(f"a generar: {count.to_dict()}")
    lengths = pd.DataFrame(jobs).assign(p=lambda d: d["material"].map(n_words)).groupby("Category")["p"].median()
    print(f"mediana de palabras del material: {lengths.to_dict()}")
    out = Path(a.out or RECENT / "sinteticos_sin_revisar.csv")
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} ya existe (puede tener revisiones). Usa --overwrite o cambia --out.")

    tok, model = load(a.model, a.quant)
    rows, failed = [], {"Fake": 0, "True": 0}
    for i, job in enumerate(jobs, 1):
        parsed = parse_output(generate(tok, model, PROMPT.format(material=job["material"])))
        if parsed is None:
            failed[job["Category"]] += 1
            continue
        rows.append(dict(revisado="", Category=job["Category"], material=job["material"], Headline=parsed[0],
                         Text=parsed[1], notas="", label=job["label"], kind=job["kind"], Source=job["Source"],
                         Link=job["Link"], Date=job["Date"], origin="sintetico", generador=a.model))
        write_sheet(pd.DataFrame(rows), out)
        print(f"  {i}/{len(jobs)} {job['Category']}: {parsed[0][:80]}", flush=True)
    print(f"\n{len(rows)} textos -> {out}\ndescartados por formato o longitud: {failed}")


# --- 4. Conjunto final tras la revisión manual (local) ---

def cmd_final(a):
    sheet = read_sheet(a.reviewed)
    ok = sheet[sheet["revisado"].map(is_yes)].copy()
    counts = ok["Category"].value_counts()
    n = min(int(counts.get("Fake", 0)), int(counts.get("True", 0)), a.per_class or len(ok))
    print(f"aprobados: {counts.to_dict()} de {sheet['Category'].value_counts().to_dict()}")
    if n == 0:
        raise SystemExit("Hace falta al menos un texto aprobado (revisado=si) de cada clase.")
    ok["label"] = (ok["Category"] == "Fake").astype(int)
    parts = [ok[ok["Category"] == c].sample(n, random_state=SEED) for c in ("Fake", "True")]
    extra = [c for c in ("Id_dev",) if c in ok]   # dev reescrito: permite emparejarlo con su noticia de dev
    write_dataset(pd.concat(parts).to_dict("records"), a.out or RECENT / "sinteticos.csv", extra)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Conjuntos Fake/True recientes a partir de desmentidos.")
    ap.add_argument("paso", choices=["revision", "originales", "generar", "final"])
    ap.add_argument("--inp", default=str(RECENT / "recent.csv"))
    ap.add_argument("--revision", default=str(RECENT / "revision.csv"))
    ap.add_argument("--reviewed", default=str(RECENT / "sinteticos_sin_revisar.csv"),
                    help="hoja de textos generados ya revisada (paso final)")
    ap.add_argument("--out", default=None, help="salida de originales / generar / final")
    ap.add_argument("--model", default=GENERATOR, help="modelo generador")
    ap.add_argument("--quant", default=None, help="4bit para cuantizar")
    ap.add_argument("--per-class", type=int, default=None, help="máximo por clase")
    ap.add_argument("--overwrite", action="store_true", help="permite sobrescribir lo generado")
    a = ap.parse_args(argv)
    {"revision": cmd_revision, "originales": cmd_originales,
     "generar": cmd_generar, "final": cmd_final}[a.paso](a)


if __name__ == "__main__":
    main()
