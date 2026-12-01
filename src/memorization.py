"""Prueba de memorización: ¿el LLM ya conoce las noticias del corpus?

Para cada noticia (texto crudo, sin limpiar) se calcula:
  - prefix_match / tok_match: se da al modelo los primeros PREFIX tokens y se genera en greedy
    los siguientes CONT; se compara con la continuación real. Un modelo que no ha visto el
    texto acierta pocos tokens; uno que lo memorizó reproduce tramos largos.
  - nll, mink: log-verosimilitud media y Min-K% Prob (Shi et al., 2024) sobre los primeros
    MAX_TOK tokens. Más alta = el modelo lo reconoce más.
  - zlib_ratio: nll normalizada por la compresibilidad del texto (Carlini et al., 2021),
    para no confundir «texto fácil» con «texto memorizado».

Sin un control no se puede interpretar el valor absoluto. Se pasa --control con noticias
posteriores al corte del modelo (CSV con columna Text); el resumen da el AUC
corpus-vs-control: ~0,5 = indistinguibles (sin evidencia de memorización), >0,6 = el modelo
trata el corpus como visto.

Uso local (CPU, modelo pequeño):
    python src/memorization.py --model Qwen/Qwen3-0.6B --n 60
Kaggle (GPU):
    python src/memorization.py --model Qwen/Qwen3-8B --quant 4bit --n 200 --control control.csv
"""
import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PREFIX, CONT, MAX_TOK, K = 64, 48, 256, 0.2


def load_model(name, quant=None):
    tok = AutoTokenizer.from_pretrained(name)
    kw = {}
    if torch.cuda.is_available():
        kw["device_map"] = "auto"
        if quant == "4bit":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        else:
            kw["torch_dtype"] = torch.float16
    else:
        kw["torch_dtype"] = torch.float32   # CPU: fp16 da NaN/lentitud
    model = AutoModelForCausalLM.from_pretrained(name, **kw).eval()
    return tok, model


@torch.no_grad()
def probe(tok, model, text):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0][:MAX_TOK]
    if len(ids) < PREFIX + 8:
        return None
    dev = model.device
    # 1) verosimilitud
    logits = model(ids[None].to(dev)).logits[0, :-1].float()
    lp = torch.log_softmax(logits, -1).gather(1, ids[1:, None].to(dev))[:, 0].cpu().numpy()
    nll = -lp.mean()
    k = max(1, int(len(lp) * K))
    mink = np.sort(lp)[:k].mean()                      # media del 20 % de tokens menos probables
    zl = len(zlib.compress(text[:2000].encode()))
    # 2) continuación greedy
    n_cont = min(CONT, len(ids) - PREFIX)
    out = model.generate(ids[None, :PREFIX].to(dev), max_new_tokens=n_cont, do_sample=False,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)[0, PREFIX:].cpu()
    real = ids[PREFIX:PREFIX + n_cont]
    m = min(len(out), len(real))
    eq = (out[:m] == real[:m]).numpy()
    lcp = int(np.argmin(eq)) if not eq.all() else m   # longitud del prefijo idéntico
    return dict(nll=nll, mink=mink, zlib_ratio=nll / zl, tok_match=eq.mean(), prefix_match=lcp)


def raw_text(df):
    """Titular + cuerpo sin limpiar (train/dev ya traen el titular dentro de Text)."""
    return [t if str(t).startswith(str(h)[:30]) else f"{h}\n{t}"
            for h, t in zip(df.get("Headline", [""] * len(df)).fillna(""), df["Text"].fillna(""))]


def run(tok, model, df, label):
    rows = []
    for i, (txt, y) in enumerate(zip(raw_text(df), df["label"] if "label" in df else [None] * len(df))):
        r = probe(tok, model, txt)
        if r:
            rows.append({"set": label, "label": y, **r})
        if (i + 1) % 20 == 0:
            print(f"  {label}: {i + 1}/{len(df)}", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--quant", default=None)
    ap.add_argument("--n", type=int, default=60, help="noticias por conjunto (mitad Fake, mitad True)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--control", default=None, help="CSV con noticias posteriores al corte (col. Text)")
    a = ap.parse_args()

    df = pd.read_csv(ROOT / "data" / "processed" / f"{a.split}.csv")
    df = pd.concat([g.sample(min(len(g), a.n // 2), random_state=0)
                    for _, g in df.groupby("label")])
    tok, model = load_model(a.model, a.quant)
    res = [run(tok, model, df, a.split)]
    if a.control:
        c = pd.read_csv(a.control)
        res.append(run(tok, model, c.sample(min(len(c), a.n), random_state=0), "control"))
    res = pd.concat(res, ignore_index=True)

    out = ROOT / "results" / "memorizacion"
    out.mkdir(parents=True, exist_ok=True)
    tag = a.model.split("/")[-1]
    res.to_csv(out / f"{tag}.csv", index=False)

    cols = ["nll", "mink", "zlib_ratio", "tok_match", "prefix_match"]
    print("\nMedias por conjunto:\n", res.groupby("set")[cols].mean().round(3))
    print("\nMedias por etiqueta (", a.split, "):\n",
          res[res.set == a.split].groupby("label")[cols].mean().round(3))
    if a.control:
        y = (res["set"] == a.split).astype(int)
        print("\nAUC corpus-vs-control (0,5 = sin diferencia):")
        for c_ in ["mink", "tok_match", "prefix_match"]:
            print(f"  {c_}: {roc_auc_score(y, res[c_]):.3f}")
        print(f"  zlib_ratio (invertido): {roc_auc_score(y, -res['zlib_ratio']):.3f}")


if __name__ == "__main__":
    main()
