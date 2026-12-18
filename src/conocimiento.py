"""Prueba de conocimiento del hecho: ¿sabe el LLM, sin leer la noticia, si lo que cuenta ocurrió?

Memorizar el texto (`memorization.py`) y conocer el hecho son cosas distintas: un modelo puede no
reproducir una noticia palabra por palabra y aun así saber que el hecho ocurrió (o que era un bulo).
Aquí se le da SOLO la afirmación central (el titular o, si no hay, la primera frase del cuerpo) y
se le hacen dos preguntas, leyendo el primer token de la respuesta igual que en `llm.py`:

  - conoce : "¿Conocías este hecho?"               -> logit_si alto = le resulta familiar.
  - ocurrio: "Según lo que sabes, ¿ocurrió esto?"   -> logit_si alto = cree que es verdad.

`logit_si` = log P(Sí) - log P(No). Con "ocurrio", -logit_si es un clasificador que solo ve el
titular y lo que el modelo sabe del mundo. Si en dev ordena casi tan bien como el clasificador con
la noticia entera y en noticias recientes no, el clasificador se apoya en conocimiento previo.

Cautela: un titular también tiene estilo (mayúsculas, exclamaciones), así que "ocurrio" no mide
conocimiento puro. Por eso se compara con noticias recientes, donde el modelo no puede saber nada.
"""
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

import llm

SYSTEM = (
    "Respondes preguntas sobre hechos usando solo lo que sabes, sin suponer nada que no sepas. "
    "En el texto se han eliminado enlaces y nombres de medios, y las cifras pueden aparecer como NUM. "
    "Responde con una sola palabra: Sí o No."
)
PREGUNTAS = {
    "conoce": ("¿Conocías este hecho o esta noticia antes de leerla aquí?\n\n"
               "<afirmacion>\n{claim}\n</afirmacion>\n\nResponde Sí o No."),
    "ocurrio": ("Según lo que sabes, ¿es cierto que ocurrió esto?\n\n"
                "<afirmacion>\n{claim}\n</afirmacion>\n\nResponde Sí o No."),
}
RESPUESTAS = {"si": ["Sí", "sí", "SÍ", "Si", "si", "SI"], "no": ["No", "no", "NO"]}
MAX_PALABRAS = 40
_FIN_FRASE = re.compile(r"(?<=[.!?…])\s+")


def claims(inputs: pd.DataFrame, max_palabras: int = MAX_PALABRAS) -> pd.DataFrame:
    """Añade `claim` (titular o primera frase del cuerpo) y `fuente` a la salida de `llm.llm_inputs`."""
    con_titular = inputs["headline"] != llm.NO_HEADLINE
    texto = [h if t else _FIN_FRASE.split(str(b).strip(), maxsplit=1)[0]
             for h, b, t in zip(inputs["headline"], inputs["body"], con_titular)]
    return inputs.assign(claim=[" ".join(str(c).split()[:max_palabras]) for c in texto],
                         fuente=np.where(con_titular, "titular", "primera_frase"))


def answer_ids(tok, respuestas: dict = RESPUESTAS) -> dict:
    """Primer token de cada variante de Sí/No, en el formato que espera `llm.score_prompt`.

    `fake` = Sí y `true` = No, así que el `logit_diff` de `score_prompt` es log P(Sí) - log P(No).
    """
    ids = {}
    for k, words in respuestas.items():
        ids[k] = {enc[0] for w in words for v in (w, " " + w) if (enc := tok.encode(v, add_special_tokens=False))}
    both = ids["si"] & ids["no"]
    out = {"fake": sorted(ids["si"] - both), "true": sorted(ids["no"] - both)}
    if not out["fake"] or not out["true"]:
        raise ValueError(f"No se pudieron separar los tokens Sí/No: {out}")
    return out


def build_prompt(tok, claim: str, pregunta: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": PREGUNTAS[pregunta].format(claim=claim)}]
    return llm.render(tok, msgs)


def run(model, tok, inputs: pd.DataFrame, pregunta: str, out_path, conjunto: str = "",
        save_every: int = 25, log_every: int = 50) -> pd.DataFrame:
    """Puntúa la afirmación de cada noticia (`inputs` de `claims`); reanudable como `llm.run`."""
    if pregunta not in PREGUNTAS:
        raise ValueError(f"pregunta desconocida: {pregunta}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    done = {r["Id"] for r in rows}
    ids = answer_ids(tok)
    todo = inputs[~inputs["Id"].isin(done)]
    t0 = time.time()
    for k, r in enumerate(todo.itertuples(index=False), 1):
        t = time.time()
        res = llm.score_prompt(model, tok, build_prompt(tok, r.claim, pregunta), ids)
        if res["nan"] and k == 1:
            raise RuntimeError("Puntuación NaN en la primera afirmación: probablemente desbordamiento de fp16.")
        rows.append({"set": conjunto, "Id": r.Id, "label": r.label, "pregunta": pregunta, "fuente": r.fuente,
                     "logit_si": res["logit_diff"], "p_si": res["p_fake"], "p_formato": res["p_formato"],
                     "top_token": res["top_token"], "n_tokens": res["n_tokens"], "nan": res["nan"],
                     "segundos": time.time() - t})
        if k % save_every == 0 or k == len(todo):
            pd.DataFrame(rows).to_csv(out_path, index=False)
        if k % log_every == 0:
            print(f"  {conjunto} {pregunta}: {k}/{len(todo)} ({(time.time() - t0) / k:.2f} s)", flush=True)
    return pd.DataFrame(rows)
