import argparse
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PREFIX, CONT, MAX_TOK, K = 64, 48, 256, 0.2
MARCADOR_RE = re.compile(r"\*(?:NUMBER|URL|PHONE|EMAIL)\*")
MEDIDAS = ["nll", "mink", "zlib_ratio", "tok_match", "prefix_match"]
# Signo para que "más alto = el modelo reconoce más el texto"
RECONOCIMIENTO = {"mink": 1, "nll": -1, "zlib_ratio": -1, "tok_match": 1, "prefix_match": 1}


def load_model(name, quant=None):
    """Igual que el clasificador (`llm.load_model`): dtype según la GPU y Gemma multimodal."""
    sys.path.insert(0, str(ROOT / "src"))
    import llm
    return llm.load_model(name, quant)


@torch.no_grad()
def probe(tok, model, text, continuar: bool = True):
    """Medidas de una noticia, o None si tiene menos de PREFIX + 8 tokens.

    Se añaden los tokens especiales del tokenizador (BOS en Gemma y Llama; Qwen no añade nada):
    Gemma sin BOS da verosimilitudes sin sentido.
    """
    ids = tok(text, return_tensors="pt", add_special_tokens=True)["input_ids"][0][:MAX_TOK]
    if len(ids) < PREFIX + 8:
        return None
    dev = model.device
    # 1) verosimilitud
    logits = model(input_ids=ids[None].to(dev)).logits[0, :-1].float()
    lp = torch.log_softmax(logits, -1).gather(1, ids[1:, None].to(dev))[:, 0].cpu().numpy()
    nll = float(-lp.mean())
    if not np.isfinite(nll):
        raise RuntimeError("Verosimilitud NaN/inf: probablemente desbordamiento de fp16.")
    k = max(1, int(len(lp) * K))
    mink = float(np.sort(lp)[:k].mean())                # media del 20 % de tokens menos probables
    zl = len(zlib.compress(text[:2000].encode()))
    out = dict(n_tokens=len(ids), nll=nll, mink=mink, zlib_ratio=nll / zl)
    if not continuar:
        return out
    # 2) continuación greedy
    n_cont = min(CONT, len(ids) - PREFIX)
    pad = getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", None)
    gen = model.generate(input_ids=ids[None, :PREFIX].to(dev), attention_mask=torch.ones(1, PREFIX, dtype=torch.long).to(dev),
                         max_new_tokens=n_cont, do_sample=False, pad_token_id=pad)[0, PREFIX:].cpu()
    real = ids[PREFIX:PREFIX + n_cont]
    m = min(len(gen), len(real))
    eq = (gen[:m] == real[:m]).numpy()
    lcp = int(np.argmin(eq)) if not eq.all() else m   # longitud del prefijo idéntico
    return dict(out, tok_match=float(eq.mean()) if m else 0.0, prefix_match=lcp)


def raw_text(df):
    """Titular + cuerpo sin limpiar (train/dev ya traen el titular dentro de Text)."""
    heads = df["Headline"].fillna("") if "Headline" in df else pd.Series([""] * len(df), index=df.index)
    return [t if str(t).startswith(str(h)[:30]) else f"{h}\n{t}"
            for h, t in zip(heads, df["Text"].fillna(""))]


def sample(df, n, seed: int = 0, by_label: bool = True):
    """n noticias (mitad por clase si `by_label`); n <= 0 = todas."""
    if n <= 0:
        return df
    if by_label and "label" in df and df["label"].nunique() > 1:
        return pd.concat([g.sample(min(len(g), n // 2), random_state=seed) for _, g in df.groupby("label")])
    return df.sample(min(len(df), n), random_state=seed)


def control_news(df):
    """Solo noticias reales: los desmentidos de verificadores hablan *sobre* un bulo, con otro registro."""
    return df[df["kind"] == "noticia"] if "kind" in df else df


def run(tok, model, df, label, out_path=None, continuar: bool = True, save_every: int = 20,
        log_every: int = 20) -> pd.DataFrame:
    """Puntúa las noticias de `df`; con `out_path` guarda cada `save_every` y reanuda lo hecho.

    Las noticias demasiado cortas quedan con las medidas a NaN (así constan como hechas).
    """
    out_path = Path(out_path) if out_path else None
    prev = pd.read_csv(out_path) if out_path and out_path.exists() else pd.DataFrame()
    rows = prev.to_dict("records")
    done = set(prev["Id"]) if len(prev) else set()
    ids = df["Id"].tolist() if "Id" in df else list(range(1, len(df) + 1))
    labels = df["label"].tolist() if "label" in df else [None] * len(df)
    pend = [(i, t, y) for i, t, y in zip(ids, raw_text(df), labels) if i not in done]
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for k, (i, txt, y) in enumerate(pend, 1):
        r = probe(tok, model, txt, continuar) or {}
        rows.append({"set": label, "Id": i, "label": y, "n_marcadores": len(MARCADOR_RE.findall(txt)),
                     "n_palabras": len(txt.split()), **r})
        if out_path and (k % save_every == 0 or k == len(pend)):
            pd.DataFrame(rows).to_csv(out_path, index=False)
        if k % log_every == 0:
            print(f"  {label}: {k}/{len(pend)} ({(time.time() - t0) / k:.1f} s/noticia)", flush=True)
    return pd.DataFrame(rows)


def recognition(res: pd.DataFrame) -> pd.DataFrame:
    """Columnas rec_<medida> orientadas para que "más alto = más reconocido"."""
    out = res.copy()
    for c, sign in RECONOCIMIENTO.items():
        if c in out:
            out[f"rec_{c}"] = sign * out[c]
    return out


def auc_corpus_control(res: pd.DataFrame, corpus: str, control: str = "control") -> pd.DataFrame:
    """AUC corpus-vs-control de cada medida orientada (0,5 = el modelo no los distingue)."""
    d = recognition(res[res["set"].isin([corpus, control])])
    y = (d["set"] == corpus).astype(int)
    rows = []
    for c in RECONOCIMIENTO:
        col = f"rec_{c}"
        m = d[col].notna() if col in d else pd.Series(False, index=d.index)
        if m.any() and y[m].nunique() == 2:
            rows.append({"corpus": corpus, "medida": c, "n_corpus": int(y[m].sum()),
                         "n_control": int((1 - y[m]).sum()), "auc": roc_auc_score(y[m], d.loc[m, col])})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--quant", default=None)
    ap.add_argument("--n", type=int, default=60, help="noticias del corpus (mitad Fake, mitad True); 0 = todas")
    ap.add_argument("--split", default="test")
    ap.add_argument("--control", default=None, help="CSV con noticias posteriores al corte (col. Text)")
    ap.add_argument("--n-control", type=int, default=200)
    ap.add_argument("--sin-continuacion", action="store_true", help="solo verosimilitud (la mitad de tiempo)")
    ap.add_argument("--out", default=str(ROOT / "results" / "memorizacion"))
    a = ap.parse_args(argv)

    df = sample(pd.read_csv(ROOT / "data" / "processed" / f"{a.split}.csv"), a.n)
    tok, model = load_model(a.model, a.quant)
    out, tag = Path(a.out), a.model.split("/")[-1]
    res = [run(tok, model, df, a.split, out / f"{tag}_{a.split}.csv", not a.sin_continuacion)]
    if a.control:
        c = sample(control_news(pd.read_csv(a.control)), a.n_control, by_label=False)
        res.append(run(tok, model, c, "control", out / f"{tag}_control.csv", not a.sin_continuacion))
    res = pd.concat(res, ignore_index=True)

    cols = [c for c in MEDIDAS if c in res]
    print("\nMedias por conjunto:\n", res.groupby("set")[cols].mean().round(3))
    print(f"\nMedias por etiqueta ({a.split}):\n", res[res.set == a.split].groupby("label")[cols].mean().round(3))
    if a.control:
        print("\nAUC corpus-vs-control (0,5 = sin diferencia; medidas orientadas, más alto = más reconocido):")
        print(auc_corpus_control(res, a.split).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
