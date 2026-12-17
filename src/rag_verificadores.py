"""RAG con verificadores (tarea O1): ¿ayuda a Gemma recuperar desmentidos ya publicados?

El RAG B (notebook 05) se descartó porque Wikipedia no cubre este tipo de noticias. Aquí la fuente es la
que sí las cubre: los **262 desmentidos** de Newtral, EFE Verifica y Maldita de `data/recent/recent.csv`.
Es *claim retrieval*: buscar si la afirmación ya está verificada.

Recuperación: BGE-M3 (`rag.index.STEmbedder`) sobre titular + principio de cada desmentido; consulta =
titular + principio de la noticia; los `K_EVID` desmentidos más parecidos por coseno. Se ponen antes de la
noticia con el mismo bloque y el mismo prompt de sistema que el RAG B (`llm_fewshot.PROMPTS["evidencias"]`,
`rag.evidence.format_evidence`). Todo lo demás es el sistema congelado: `gemma4-31b`, los mismos 8 ejemplos
fijos (semilla 42, 150 palabras; como `evaluate_recent.py`) y umbral 0.

Reglas contra la fuga:
  - Se excluye **siempre** el desmentido del que salió la noticia (mismo `Link`). Las Fake de originales son el
    bulo citado dentro de ese desmentido y las de sintéticos se generaron a partir de él.
  - Condición `estricta`: además se excluyen los casi duplicados de ese desmentido (coseno ≥ `UMBRAL_DUP` con
    él), es decir, otros verificadores desmintiendo el mismo bulo. Mide cuánto viene de encontrar *el mismo
    bulo* y cuánto de encontrar desmentidos *del mismo tema*. `UMBRAL_DUP` se fija antes de ver resultados.
  - Las True son noticias reales: no tienen desmentido de origen y no se excluye nada.

Condiciones (`CONDICIONES`), todas con el prompt `evidencias`:
  - `sin_evidencia`: el bloque dice «ninguna». Separa el efecto del prompt del de las evidencias.
  - `verificadores`: los 3 desmentidos más parecidos, sin el de origen.
  - `estricta`: igual, sin el de origen ni sus casi duplicados.
La referencia sin RAG son las puntuaciones congeladas ya guardadas (`results/llm`, `results/recent`).

Conjuntos: originales (44) y sintéticos (108), que la base cubre, y dev (290), que no cubre (noticias de
2018-2021 frente a desmentidos de 2026): control de qué pasa cuando las evidencias son irrelevantes.

Para ir más rápido se reutiliza la caché KV del prefijo común (sistema + ejemplos) de
`fewshot_sensibilidad.PrefixScorer`; se comprueba contra la pasada completa y se desactiva sola si no coincide.
"""
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import evaluate_recent as er
import evaluation as ev
import llm
import llm_fewshot as fs
import preprocessing as pp
from rag.evidence import CABECERA, SIN_EVIDENCIA, Evidence, evidence_context

CLAVE = "gemma4-31b"
K, SEED, PALABRAS_EJEMPLO = 8, 42, 150          # los ejemplos del sistema congelado
K_EVID = 3                                      # desmentidos por noticia
PALABRAS_EVID = 120                             # palabras de cada desmentido en el prompt (como el RAG B)
PALABRAS_EMB = 200                              # palabras que se pasan al embedder
UMBRAL_DUP = 0.80                               # coseno a partir del cual dos desmentidos tratan el mismo bulo
EMBEDDER = "BAAI/bge-m3"

RECIENTES = ("originales", "sinteticos")
CONJUNTOS = ("dev",) + RECIENTES
CONDICIONES = ("sin_evidencia", "verificadores", "estricta")
NOMBRE_PROMPT = {"sin_evidencia": "rvnula", "verificadores": "rvverif", "estricta": "rvestricta"}
# Prioridad: si la sesión se corta, lo principal ya está hecho.
PLAN = [("verificadores", RECIENTES), ("sin_evidencia", RECIENTES), ("estricta", RECIENTES),
        ("verificadores", ("dev",)), ("sin_evidencia", ("dev",))]
SISTEMAS = ("congelado",) + CONDICIONES
# Resto del scraping de Newtral: «body.logged-in .ntr-unete{display:none!important}»
CSS = re.compile(r"body\.[\w\-]+(?:\s+\.[\w\-]+)*\s*\{[^{}]*\}")


# Datos

def knowledge_base(recent: pd.DataFrame) -> pd.DataFrame:
    """Los desmentidos de recent.csv: doc_id, titulo, texto (sin el titular repetido), url, fecha, fuente."""
    d = recent[recent["kind"] == "desmentido"].reset_index(drop=True)
    titulo = d["Headline"].fillna("").astype(str)
    texto = [" ".join(CSS.sub(" ", pp.body_text(h, t)).split()) for h, t in zip(titulo, d["Text"].fillna("").astype(str))]
    return pd.DataFrame({"doc_id": d["Id"].to_numpy(), "titulo": titulo, "texto": texto,
                         "url": d["Link"].fillna("").astype(str), "fecha": d["Date"].astype(str),
                         "fuente": d["Source"].astype(str)})


def load_sets(root, data_dir=None) -> dict:
    """splits, media_re, inputs (Id, label, headline, body) y links de dev, originales y sintéticos, y la base."""
    root = Path(root)
    data_dir = Path(data_dir) if data_dir else root / "data" / "recent"
    splits, media_re = er.load_corpus(root)
    raw = {"dev": splits["dev"], **er.load_new(data_dir, RECIENTES)}
    recent = pd.read_csv(data_dir / "recent.csv", keep_default_na=False)
    return {"splits": splits, "media_re": media_re,
            "inputs": {c: llm.llm_inputs(df, media_re) for c, df in raw.items()},
            "links": {c: (df["Link"].astype(str).tolist() if "Link" in df else [""] * len(df)) for c, df in raw.items()},
            "kb": knowledge_base(recent)}


def frozen_examples(splits: dict, media_re) -> list:
    """Los 8 ejemplos de la configuración congelada (igual que `evaluate_recent.cmd_score`)."""
    return llm.select_examples(llm.llm_inputs(splits["train"], media_re), K, SEED, PALABRAS_EJEMPLO)


# Recuperación

def kb_texts(kb: pd.DataFrame, max_words: int = PALABRAS_EMB) -> list:
    return [f"{t}. {' '.join(x.split()[:max_words])}".strip(". ") for t, x in zip(kb["titulo"], kb["texto"])]


def query_texts(inputs: pd.DataFrame, max_words: int = PALABRAS_EMB) -> list:
    return [(f"{h}. " if h != llm.NO_HEADLINE else "") + " ".join(b.split()[:max_words])
            for h, b in zip(inputs["headline"], inputs["body"])]


def retrieve(q_emb, kb_emb, kb: pd.DataFrame, inputs: pd.DataFrame, links, conjunto: str,
             k: int = K_EVID, umbral_dup: float = UMBRAL_DUP) -> pd.DataFrame:
    """Top-k desmentidos por noticia y condición (`verificadores`, `estricta`). Embeddings normalizados.

    Columnas: conjunto, Id, label, condicion, rank, doc_id, cos, titulo, origen (doc_id del desmentido de
    origen o -1), n_excluidos.
    """
    q_emb, kb_emb = np.asarray(q_emb, dtype=float), np.asarray(kb_emb, dtype=float)
    sims, kk = q_emb @ kb_emb.T, kb_emb @ kb_emb.T
    pos = {u: i for i, u in enumerate(kb["url"]) if u}
    filas = []
    for qi, (r, link) in enumerate(zip(inputs.itertuples(index=False), links)):
        src = pos.get(str(link), -1)
        orden = np.argsort(-sims[qi], kind="stable")
        for cond in ("verificadores", "estricta"):
            excl = set() if src < 0 else {src}
            if cond == "estricta" and src >= 0:
                excl |= set(np.flatnonzero(kk[src] >= umbral_dup).tolist())
            elegidos = [j for j in orden if j not in excl][:k]
            for rank, j in enumerate(elegidos, 1):
                filas.append({"conjunto": conjunto, "Id": int(r.Id), "label": int(r.label), "condicion": cond,
                              "rank": rank, "doc_id": int(kb["doc_id"].iloc[j]), "cos": float(sims[qi, j]),
                              "titulo": kb["titulo"].iloc[j],
                              "origen": int(kb["doc_id"].iloc[src]) if src >= 0 else -1, "n_excluidos": len(excl)})
    return pd.DataFrame(filas)


def evidence_for(retr: pd.DataFrame, kb: pd.DataFrame, conjunto: str, condicion: str) -> dict:
    """{Id: [Evidence, ...]} en orden de rank, para `rag.evidence.evidence_context`."""
    kbi = kb.set_index("doc_id")
    sub = retr[(retr["conjunto"] == conjunto) & (retr["condicion"] == condicion)].sort_values(["Id", "rank"])
    return {int(i): [Evidence(kbi.at[d, "titulo"], kbi.at[d, "texto"], kbi.at[d, "url"], kbi.at[d, "fecha"],
                              "verificadores", float(c)) for d, c in zip(g["doc_id"], g["cos"])]
            for i, g in sub.groupby("Id")}


# Experimentos y puntuación

def experiment(sets: dict, conjunto: str, condicion: str, retr: "pd.DataFrame | None" = None) -> dict:
    """Lo necesario para `run`: inputs, ejemplos, prompt de sistema, contexto por noticia y prompt_id."""
    if condicion not in CONDICIONES:
        raise ValueError(f"condición desconocida: {condicion}")
    media_re = sets["media_re"]
    system = fs.PROMPTS["evidencias"]
    if condicion == "sin_evidencia":
        context = lambda row: (SIN_EVIDENCIA, 0)   # noqa: E731
    else:
        if retr is None:
            raise ValueError(f"{condicion} necesita la recuperación (retrieve)")
        context = evidence_context(evidence_for(retr, sets["kb"], conjunto, condicion), PALABRAS_EVID, media_re)
    cfg = {"k": K, "seed": SEED, "palabras": PALABRAS_EJEMPLO, "condicion": condicion, "k_evid": K_EVID,
           "palabras_evid": PALABRAS_EVID, "embedder": EMBEDDER, "textos": [CABECERA, SIN_EVIDENCIA],
           "umbral_dup": UMBRAL_DUP if condicion == "estricta" else None}
    return {"conjunto": conjunto, "condicion": condicion, "inputs": sets["inputs"][conjunto],
            "examples": frozen_examples(sets["splits"], media_re), "system": system, "context": context,
            "pid": fs.prompt_id(NOMBRE_PROMPT[condicion], system, llm.USER, **cfg)}


def prefix_ids(tok, examples: list, system: str, margen: int = 2) -> list:
    """Tokens comunes a todos los prompts: sistema + ejemplos. Se renderizan dos noticias ficticias con
    contextos distintos (el contexto va al principio del último turno) y se toma el prefijo común."""
    a = tok(fs.render_prompt(tok, "Alfa uno", "Primero dos tres.", examples, "Contexto alfa beta.", system),
            add_special_tokens=False)["input_ids"]
    b = tok(fs.render_prompt(tok, "Zeta nueve", "Ocho siete seis.", examples, "Otro gamma delta.", system),
            add_special_tokens=False)["input_ids"]
    a, b = list(a), list(b)
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:max(0, n - margen)]


def out_file(carpeta, e: dict) -> Path:
    return Path(carpeta) / f"scores_{e['condicion']}_{e['conjunto']}.csv"


def run(model, tok, e: dict, out_path, usar_cache: bool = True, check: int = 3, tol: float = 0.25,
        save_every: int = 25, log_every: int = 50) -> pd.DataFrame:
    """Puntúa un experimento (reanudable). Columnas como `llm_fewshot.run_examples` + `cache`."""
    import fewshot_sensibilidad as fsens   # importa torch: solo al puntuar
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(out_path, keep_default_na=False).to_dict("records") if out_path.exists() else []
    if rows and {str(r.get("prompt_id")) for r in rows} != {e["pid"]}:
        raise ValueError(f"{out_path.name} contiene puntuaciones de otro prompt: usa otro fichero")
    done = {r["Id"] for r in rows}
    todo = e["inputs"][~e["inputs"]["Id"].isin(done)]
    if todo.empty:
        return pd.DataFrame(rows)
    scorer = fsens.PrefixScorer(model, tok, prefix_ids(tok, e["examples"], e["system"]) if usar_cache else [],
                                check=check, tol=tol)
    t0 = time.time()
    for n, r in enumerate(todo.itertuples(index=False), 1):
        ctx, n_ev = e["context"](r)
        prompt = fs.render_prompt(tok, r.headline, r.body, e["examples"], ctx, e["system"])
        t = time.time()
        res = scorer.score(prompt)
        if res["nan"] and n == 1:
            raise RuntimeError("Puntuación NaN en la primera noticia: probablemente desbordamiento de fp16.")
        rows.append({"Id": r.Id, "label": r.label, **res, "segundos": time.time() - t, "prompt_id": e["pid"],
                     "n_ejemplos": len(e["examples"]), "n_evidencias": n_ev})
        if n % save_every == 0 or n == len(todo):
            pd.DataFrame(rows).to_csv(out_path, index=False)
        if n % log_every == 0:
            print(f"  {n}/{len(todo)}  ({(time.time() - t0) / n:.2f} s/noticia)")
    print("  ", scorer.info())
    return pd.DataFrame(rows)


def is_complete(out_path, n: int) -> bool:
    out_path = Path(out_path)
    return out_path.exists() and len(pd.read_csv(out_path)) == n


# Análisis (CPU)

def frozen_scores(root, inputs: dict) -> dict:
    """Puntuaciones del sistema congelado sin RAG: dev de `results/llm`, recientes de `results/recent`."""
    root = Path(root)
    out = {}
    dev = root / "results" / "llm" / f"ajuste_dev_{CLAVE}__base_k{K}.csv"
    if dev.exists() and "dev" in inputs:
        out["dev"] = pd.read_csv(dev)
    for c in RECIENTES:
        if c in inputs:
            s = er.find_scores(root / "results" / "recent", c, CLAVE, inputs[c]["Id"])
            if s is not None:
                out[c] = s
    return out


def load_scores(out_dir, root, inputs: dict) -> pd.DataFrame:
    """Formato largo: conjunto, sistema, Id, label, logit_diff. Solo ejecuciones completas; la etiqueta,
    de los inputs."""
    partes = []
    for c, s in frozen_scores(root, inputs).items():
        partes.append(s[["Id", "logit_diff"]].assign(conjunto=c, sistema="congelado"))
    for cond in CONDICIONES:
        for c in inputs:
            p = Path(out_dir) / f"scores_{cond}_{c}.csv"
            if p.exists():
                partes.append(pd.read_csv(p)[["Id", "logit_diff"]].assign(conjunto=c, sistema=cond))
    if not partes:
        return pd.DataFrame(columns=["conjunto", "sistema", "Id", "label", "logit_diff"])
    df = pd.concat(partes, ignore_index=True)
    etiquetas = pd.concat([v[["Id", "label"]].assign(conjunto=c) for c, v in inputs.items()], ignore_index=True)
    df = df.merge(etiquetas, on=["conjunto", "Id"], how="inner")
    n = {c: len(v) for c, v in inputs.items()}
    completos = df.groupby(["conjunto", "sistema"])["Id"].transform("nunique") == df["conjunto"].map(n)
    return df[completos][["conjunto", "sistema", "Id", "label", "logit_diff"]].reset_index(drop=True)


def _orden(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["_c"] = df["conjunto"].map({c: i for i, c in enumerate(CONJUNTOS)})
    return df.sort_values(["_c"]).drop(columns="_c").reset_index(drop=True)


def metrics_table(scores: pd.DataFrame, n_boot: int = er.N_BOOT) -> pd.DataFrame:
    """AUC, F1 Fake y % Fake con IC, por conjunto y sistema (umbral 0)."""
    filas = []
    for (c, s), g in scores.groupby(["conjunto", "sistema"], sort=False):
        y, sc = g["label"].to_numpy(), g["logit_diff"].to_numpy()
        pred = ev.decide_threshold(sc, 0.0)
        row = ev.evaluate_full(y, pred, sc, s)
        filas.append({"conjunto": c, "sistema": s, **ev.with_ci(row, ev.bootstrap_ci(y, pred, sc, n_boot=n_boot))})
    t = pd.DataFrame(filas)
    t["_s"] = t["sistema"].map({s: i for i, s in enumerate(SISTEMAS)})
    return _orden(t.sort_values("_s").drop(columns="_s"))


def _pares(scores: pd.DataFrame, c: str, a: str, b: str) -> "pd.DataFrame | None":
    sa = scores[(scores["conjunto"] == c) & (scores["sistema"] == a)]
    sb = scores[(scores["conjunto"] == c) & (scores["sistema"] == b)]
    if sa.empty or sb.empty:
        return None
    return sa.merge(sb[["Id", "logit_diff"]], on="Id", suffixes=("_a", "_b"))


COMPARACIONES = [("sin_evidencia", "congelado"), ("verificadores", "congelado"), ("verificadores", "sin_evidencia"),
                 ("estricta", "sin_evidencia"), ("estricta", "verificadores")]


def paired_table(scores: pd.DataFrame, pares=COMPARACIONES, n_boot: int = er.N_BOOT) -> pd.DataFrame:
    """A − B con bootstrap pareado (mismas noticias, mismas réplicas): F1 Fake y AUC."""
    filas = []
    for c in CONJUNTOS:
        for a, b in pares:
            m = _pares(scores, c, a, b)
            if m is None:
                continue
            y = m["label"].to_numpy()
            sa, sb = m["logit_diff_a"].to_numpy(), m["logit_diff_b"].to_numpy()
            r = ev.paired_bootstrap(y, ev.decide_threshold(sa), ev.decide_threshold(sb), sa, sb, n_boot=n_boot)
            filas.append({"conjunto": c, "A": a, "B": b, "n": len(m), **r})
    return pd.DataFrame(filas)


def shift_table(scores: pd.DataFrame, pares=(("verificadores", "sin_evidencia"), ("estricta", "sin_evidencia"),
                                             ("sin_evidencia", "congelado"))) -> pd.DataFrame:
    """Cambio de margen por clase (A − B): mediana, % que sube hacia Fake y decisiones que cambian."""
    filas = []
    for c in CONJUNTOS:
        for a, b in pares:
            m = _pares(scores, c, a, b)
            if m is None:
                continue
            for y, g in m.groupby("label"):
                d = g["logit_diff_a"] - g["logit_diff_b"]
                pa, pb = g["logit_diff_a"] >= 0, g["logit_diff_b"] >= 0
                filas.append({"conjunto": c, "A": a, "B": b, "clase": "Fake" if y == 1 else "True", "n": len(g),
                              "mediana_cambio": float(d.median()), "pct_sube": float((d > 0).mean()),
                              "pct_fake_B": float(pb.mean()), "pct_fake_A": float(pa.mean()),
                              "pasan_a_fake": int((pa & ~pb).sum()), "pasan_a_true": int((~pa & pb).sum())})
    return pd.DataFrame(filas)


def retrieval_summary(retr: pd.DataFrame) -> pd.DataFrame:
    """Por conjunto y condición: coseno del primer desmentido por clase y AUC de «solo recuperación»
    (el coseno del primero como puntuación de Fake: cuánto delata la recuperación la clase por sí sola)."""
    top = retr[retr["rank"] == 1]
    filas = []
    for (c, cond), g in top.groupby(["conjunto", "condicion"], sort=False):
        y = g["label"].to_numpy()
        fila = {"conjunto": c, "condicion": cond, "n": len(g),
                "cos_top1_fake": float(g.loc[g["label"] == 1, "cos"].median()) if (y == 1).any() else np.nan,
                "cos_top1_true": float(g.loc[g["label"] == 0, "cos"].median()) if (y == 0).any() else np.nan,
                "auc_solo_recuperacion": float(roc_auc_score(y, g["cos"])) if len(set(y)) == 2 else np.nan,
                "con_origen": int((g["origen"] >= 0).sum()),
                "excluidos_medio_fake": float(g.loc[g["origen"] >= 0, "n_excluidos"].mean())
                if (g["origen"] >= 0).any() else 0.0}
        filas.append(fila)
    return _orden(pd.DataFrame(filas))


def review_table(retr: pd.DataFrame, inputs: dict, conjuntos=RECIENTES, condicion: str = "verificadores",
                 palabras: int = 30) -> pd.DataFrame:
    """Primer desmentido recuperado junto a la noticia, para revisar a mano si trata del mismo hecho."""
    top = retr[(retr["rank"] == 1) & (retr["condicion"] == condicion) & retr["conjunto"].isin(conjuntos)]
    partes = []
    for c in conjuntos:
        x = inputs[c].assign(noticia=lambda d: [(f"{h} | " if h != llm.NO_HEADLINE else "")
                                                + " ".join(b.split()[:palabras]) for h, b in zip(d["headline"], d["body"])])
        partes.append(top[top["conjunto"] == c].merge(x[["Id", "noticia"]], on="Id"))
    t = pd.concat(partes, ignore_index=True)
    t["clase"] = np.where(t["label"] == 1, "Fake", "True")
    return t[["conjunto", "Id", "clase", "cos", "noticia", "titulo", "doc_id", "origen"]].rename(
        columns={"titulo": "desmentido_top1"})
