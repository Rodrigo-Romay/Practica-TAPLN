"""Sensibilidad del few-shot fijo a la selección (semilla) y al orden de los ejemplos (tarea R2).

La configuración congelada usa k = 8 ejemplos de train elegidos con semilla 42 y alternados
Fake, True, Fake, True... (`llm.select_examples`). Aquí se puntúa dev con variantes:

  - otra semilla, mismo orden: ¿cuánto depende el resultado de qué ejemplos tocaron?
  - misma semilla, otro orden: ¿cuánto depende de cómo se colocan? (sesgo de recencia: la
    etiqueta del último ejemplo suele arrastrar la respuesta).

No toca `llm.py`, `llm_fewshot.py` ni `experiments.py`: los ejemplos salen de
`experiments.pool_for` + `llm.select_examples`, igual que en la configuración congelada.

Para ir más rápido, `PrefixScorer` reutiliza la caché KV del prefijo común (sistema + ejemplos,
idéntico en todas las noticias) y solo pasa por el modelo la noticia. En las primeras noticias se
compara con la pasada completa (`llm.score_prompt`); si no coincide, o si falta memoria, se
desactiva y se puntúa como siempre.
"""
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import experiments as ex
import llm
import llm_fewshot as fs

K = 8
ORDENES = {
    "FT": "alternado empezando por Fake (el congelado)",
    "TF": "alternado empezando por True",
    "FFTT": "primero las 4 Fake y después las 4 True",
    "TTFF": "primero las 4 True y después las 4 Fake",
    "azar": "permutación aleatoria (semilla de orden fija)",
}
# Prioridad: si la sesión se corta, lo primero ya está hecho.
VARIANTES = [(42, "FT"), (42, "TF"), (42, "FFTT"), (42, "TTFF"),
             (1, "FT"), (2, "FT"), (3, "FT"), (4, "FT"), (42, "azar")]
SEED_ORDEN = 0


def run_name(seed: int, orden: str) -> str:
    return f"s{seed}_{orden}"


def parse_name(nombre: str) -> dict:
    s, orden = nombre.split("_", 1)
    return {"seed": int(s.removeprefix("s")), "orden": orden}


# Ejemplos

def reorder(examples: list, orden: str, seed: int = SEED_ORDEN) -> list:
    """Reordena los ejemplos de `llm.select_examples` (que vienen F, T, F, T...)."""
    fake = [e for e in examples if e[2] == 1]
    true = [e for e in examples if e[2] == 0]
    if orden == "FT":
        return [e for par in zip(fake, true) for e in par]
    if orden == "TF":
        return [e for par in zip(true, fake) for e in par]
    if orden == "FFTT":
        return fake + true
    if orden == "TTFF":
        return true + fake
    if orden == "azar":
        idx = np.random.default_rng(seed).permutation(len(examples))
        return [examples[i] for i in idx]
    raise ValueError(f"orden desconocido: {orden}")


def variant(splits: dict, media_re, seed: int = 42, orden: str = "FT", split: str = "dev", k: int = K) -> dict:
    """Experimento few-shot fijo (como `experiments.experiment`) con la semilla y el orden pedidos.

    Con orden FT el `pid` es exactamente el de `experiments.experiment` (mismo prompt y ejemplos).
    """
    e = ex.experiment(splits, media_re, split, "fewshot_fijo", "base", k=k, seed=seed)
    examples = llm.select_examples(ex.pool_for(splits, media_re, split), k, seed=seed,
                                   max_words=fs.MAX_WORDS_EJEMPLO)
    assert examples == e["provider"](None)[0], "los ejemplos no coinciden con los del proveedor fijo"
    if orden != "FT":
        examples = reorder(examples, orden)
        cfg = {"modo": "fewshot_fijo", "reserva": ("train",) if split != "test" else ("train", "dev"),
               "k": k, "seed": seed, "orden": orden, "seed_orden": SEED_ORDEN}
        e["pid"] = fs.prompt_id(f"fs{k}base{orden.lower()}", e["system"], llm.USER, **cfg)
    etiqueta = f"fijos-seed{seed}-{orden}"
    e.update(examples=examples, seed=seed, orden=orden, nombre=run_name(seed, orden),
             provider=lambda row, ej=examples, et=etiqueta: (ej, et))
    return e


def examples_table(e: dict, recorte: int = 70) -> pd.DataFrame:
    """Posición, etiqueta y titular de cada ejemplo de una variante."""
    return pd.DataFrame([{"variante": e["nombre"], "pos": i + 1, "label": "Fake" if y == 1 else "True",
                          "titular": h[:recorte], "palabras": len(b.split())}
                         for i, (h, b, y) in enumerate(e["examples"])])


def label_sequence(examples: list) -> str:
    return "".join("F" if y == 1 else "T" for _, _, y in examples)


# Puntuación con caché del prefijo

def _ids(tok, text: str) -> list:
    return list(tok(text, add_special_tokens=False)["input_ids"])


def common_prefix_ids(tok, examples: list, system: str = llm.PROMPTS["base"], margen: int = 2) -> list:
    """Tokens que comparten todos los prompts de una variante: se renderizan dos noticias ficticias
    distintas y se toma el prefijo común (menos `margen` tokens, por si la frontera se funde)."""
    a = _ids(tok, fs.render_prompt(tok, "Alfa uno", "Primero dos tres.", examples, system=system))
    b = _ids(tok, fs.render_prompt(tok, "Zeta nueve", "Ocho siete seis.", examples, system=system))
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:max(0, n - margen)]


class PrefixScorer:
    """Como `llm.score_prompt`, pero reutilizando la caché KV del prefijo común.

    `check` primeras noticias: se puntúan de las dos formas y, si |Δ logit_diff| > `tol` o cambia el
    token más probable, se desactiva la caché. Ante cualquier error de la caché (incluida falta de
    memoria) también se desactiva y se sigue con la pasada completa.
    """

    def __init__(self, model, tok, prefix_ids: list, check: int = 3, tol: float = 0.25):
        self.model, self.tok, self.check, self.tol = model, tok, check, tol
        self.answer = llm.answer_ids(tok)
        self.prefix = list(prefix_ids)
        self.cache, self.activa, self.motivo = None, len(self.prefix) > 0, ""
        self.comprobadas, self.max_dif, self.fallback = 0, 0.0, 0
        if self.activa:
            try:
                self._build()
            except Exception as err:   # p. ej. el modelo no admite past_key_values
                self._disable(f"no se pudo crear la caché: {type(err).__name__}: {err}")

    def _device(self):
        return getattr(self.model, "device", "cpu")

    @torch.inference_mode()
    def _build(self):
        ids = torch.tensor([self.prefix], device=self._device())
        out = self.model(input_ids=ids, use_cache=True)
        if getattr(out, "past_key_values", None) is None:
            raise RuntimeError("el modelo no devuelve past_key_values")
        self.cache = out.past_key_values

    def _disable(self, motivo: str):
        self.activa, self.motivo, self.cache = False, motivo, None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("  [caché desactivada]", motivo)

    @torch.inference_mode()
    def _cached_logprobs(self, ids: list) -> torch.Tensor:
        n0, dev = len(self.prefix), self._device()
        resto = torch.tensor([ids[n0:]], device=dev)
        kw = dict(input_ids=resto, past_key_values=copy.deepcopy(self.cache), use_cache=True,
                  cache_position=torch.arange(n0, len(ids), device=dev),
                  attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=dev))
        try:
            logits = self.model(**kw, logits_to_keep=1).logits
        except TypeError:
            logits = self.model(**kw).logits
        return torch.log_softmax(logits[0, -1].float(), dim=-1)

    def _from_logprobs(self, lp: torch.Tensor, n_tok: int) -> dict:
        lf = torch.logsumexp(lp[self.answer["fake"]], 0).item()
        lt = torch.logsumexp(lp[self.answer["true"]], 0).item()
        return {"logit_diff": lf - lt, "p_fake": float(1 / (1 + np.exp(-(lf - lt)))),
                "p_formato": float(np.exp(lf) + np.exp(lt)), "top_token": self.tok.decode([int(lp.argmax())]),
                "n_tokens": n_tok, "nan": bool(not np.isfinite(lf) or not np.isfinite(lt))}

    def score(self, prompt: str) -> dict:
        ids = _ids(self.tok, prompt)
        if self.activa and len(ids) > len(self.prefix) and ids[:len(self.prefix)] == self.prefix:
            try:
                res = {**self._from_logprobs(self._cached_logprobs(ids), len(ids)), "cache": True}
            except Exception as err:
                self._disable(f"{type(err).__name__}: {err}")
                return self.score(prompt)
            if self.comprobadas < self.check:
                full = llm.score_prompt(self.model, self.tok, prompt, self.answer)
                dif = abs(full["logit_diff"] - res["logit_diff"])
                self.comprobadas += 1
                self.max_dif = max(self.max_dif, dif)
                if not np.isfinite(dif) or dif > self.tol or full["top_token"] != res["top_token"]:
                    self._disable(f"no coincide con la pasada completa (Δ logit_diff = {dif:.3f})")
                    return {**full, "cache": False}
            return res
        if self.activa:
            self.fallback += 1   # el prompt no empieza por el prefijo (frontera de tokens): pasada completa
        return {**llm.score_prompt(self.model, self.tok, prompt, self.answer), "cache": False}

    def info(self) -> dict:
        return {"cache_activa": self.activa, "prefijo_tokens": len(self.prefix), "comprobadas": self.comprobadas,
                "max_dif": round(self.max_dif, 4), "sin_prefijo": self.fallback, "motivo": self.motivo}


def run_variant(model, tok, e: dict, out_path, usar_cache: bool = True, check: int = 3, tol: float = 0.25,
                save_every: int = 25, log_every: int = 50) -> pd.DataFrame:
    """Puntúa una variante (reanudable). Columnas como `llm_fewshot.run_examples` + `cache`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(out_path, keep_default_na=False).to_dict("records") if out_path.exists() else []
    if rows and {str(r.get("prompt_id")) for r in rows} != {e["pid"]}:
        raise ValueError(f"{out_path.name} contiene puntuaciones de otro prompt: usa otro fichero")
    done = {r["Id"] for r in rows}
    todo = e["inputs"][~e["inputs"]["Id"].isin(done)]
    if todo.empty:
        return pd.DataFrame(rows)
    prefijo = common_prefix_ids(tok, e["examples"], e["system"]) if usar_cache else []
    scorer = PrefixScorer(model, tok, prefijo, check=check, tol=tol)
    etiqueta = e["provider"](None)[1]
    t0 = time.time()
    for k, r in enumerate(todo.itertuples(index=False), 1):
        prompt = fs.render_prompt(tok, r.headline, r.body, e["examples"], system=e["system"])
        t = time.time()
        res = scorer.score(prompt)
        if res["nan"] and k == 1:
            raise RuntimeError("Puntuación NaN en la primera noticia: probablemente desbordamiento de fp16.")
        rows.append({"Id": r.Id, "label": r.label, **res, "segundos": time.time() - t, "prompt_id": e["pid"],
                     "n_ejemplos": len(e["examples"]), "ejemplos": etiqueta, "n_evidencias": 0})
        if k % save_every == 0 or k == len(todo):
            pd.DataFrame(rows).to_csv(out_path, index=False)
        if k % log_every == 0:
            print(f"  {k}/{len(todo)}  ({(time.time() - t0) / k:.2f} s/noticia)")
    print("  ", scorer.info())
    return pd.DataFrame(rows)


def out_file(carpeta, e: dict, clave: str = "gemma4-31b") -> Path:
    return Path(carpeta) / f"sens_{e['split']}_{clave}_{e['nombre']}.csv"
