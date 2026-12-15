"""Memorización, conocimiento del hecho y su cruce con el clasificador, con modelos falsos."""
import numpy as np
import pandas as pd
import pytest
import torch

import analisis_memorizacion as am
import conocimiento as cn
import llm
import memorization as mz
from fakes import FakeTok, make_texts


class EchoLM:
    """«Modelo de lenguaje» que siempre predice el token 1 con más probabilidad.

    Los textos que repiten la palabra con id 1 tienen más verosimilitud y la continuación greedy
    los reproduce: sirve para comprobar el sentido de las medidas.
    """
    device = "cpu"

    def __init__(self, vocab: int = 20000):
        self.vocab = vocab

    def __call__(self, input_ids=None, **kw):
        logits = torch.zeros(1, input_ids.shape[1], self.vocab)
        logits[..., 1] = 5.0
        return type("Out", (), {"logits": logits})()

    def generate(self, input_ids=None, max_new_tokens=1, **kw):
        return torch.cat([input_ids, torch.ones(1, max_new_tokens, dtype=torch.long)], 1)


class YesNoModel:
    """Responde Sí a las afirmaciones con «oficial» y No a las que llevan «bulo»."""
    device = "cpu"

    def __init__(self, tok):
        self.tok = tok

    def __call__(self, input_ids=None, **kw):
        ids = input_ids[0].tolist()
        s = 2.0 * (ids.count(self.tok._id("oficial")) - ids.count(self.tok._id("bulo")))
        logits = torch.zeros(1, 1, self.tok.size)
        logits[0, 0, self.tok._id("Sí")] = 5 + s
        logits[0, 0, self.tok._id("No")] = 5 - s
        return type("Out", (), {"logits": logits})()


@pytest.fixture
def corto(monkeypatch):
    monkeypatch.setattr(mz, "PREFIX", 6)
    monkeypatch.setattr(mz, "CONT", 4)


def test_probe_reconoce_el_texto_repetido(corto):
    tok = FakeTok()
    tok._id("x")   # id 1: el que predice EchoLM
    model = EchoLM()
    visto = mz.probe(tok, model, " ".join(["x"] * 20))
    nuevo = mz.probe(tok, model, " ".join(f"p{i}" for i in range(20)))
    assert visto["mink"] > nuevo["mink"] and visto["nll"] < nuevo["nll"]
    assert visto["tok_match"] == 1.0 and visto["prefix_match"] == 4
    assert nuevo["tok_match"] == 0.0
    assert mz.probe(tok, model, "muy corto") is None
    assert "tok_match" not in mz.probe(tok, model, " ".join(["x"] * 20), continuar=False)


def test_run_guarda_ids_marcadores_y_reanuda(corto, tmp_path):
    tok, model = FakeTok(), EchoLM()
    df = make_texts(10, 1)
    df.loc[0, "Text"] = "*NUMBER* personas y *URL* " + df.loc[0, "Text"]
    df.loc[1, "Text"] = "corto"
    out = tmp_path / "m.csv"
    mz.run(tok, model, df.iloc[:4], "dev", out, save_every=2)
    res = mz.run(tok, model, df, "dev", out)
    assert sorted(res["Id"]) == sorted(df["Id"]) and len(pd.read_csv(out)) == 10
    assert res.set_index("Id").loc[df.loc[0, "Id"], "n_marcadores"] == 2
    assert res.set_index("Id")["mink"].isna().sum() == 1        # la corta queda hecha, sin medidas


def test_muestra_y_control():
    df = make_texts(20, 1)
    assert len(mz.sample(df, 0)) == 20
    s = mz.sample(df, 10)
    assert len(s) == 10 and s["label"].mean() == 0.5
    rec = df.assign(kind=["noticia", "desmentido"] * 10)
    assert (mz.control_news(rec)["kind"] == "noticia").all()


def test_auc_corpus_control_orientado():
    res = pd.DataFrame({"set": ["dev"] * 3 + ["control"] * 3, "Id": [1, 2, 3, 1, 2, 3],
                        "mink": [-1, -1.5, -2, -5, -6, -7], "nll": [1, 1.2, 1.4, 4, 5, 6],
                        "zlib_ratio": [.1, .1, .1, .5, .5, .5], "tok_match": np.nan, "prefix_match": np.nan})
    t = mz.auc_corpus_control(res, "dev").set_index("medida")["auc"]
    assert t["mink"] == 1.0 and t["nll"] == 1.0 and t["zlib_ratio"] == 1.0
    assert "tok_match" not in t


def test_conocimiento_afirmacion_y_puntuacion(tmp_path):
    inputs = pd.DataFrame({"Id": [1, 2, 3, 4], "label": [1, 0, 1, 0],
                           "headline": ["bulo bulo total", "dato oficial", llm.NO_HEADLINE, llm.NO_HEADLINE],
                           "body": ["x", "y", "Otro bulo aquí. Y más cosas oficial oficial.", "Comunicado oficial. Resto."]})
    c = cn.claims(inputs)
    assert c["claim"].tolist()[2:] == ["Otro bulo aquí.", "Comunicado oficial."]
    assert c["fuente"].tolist() == ["titular", "titular", "primera_frase", "primera_frase"]
    tok = FakeTok()
    model = YesNoModel(tok)
    out = tmp_path / "k.csv"
    cn.run(model, tok, c.iloc[:2], "ocurrio", out, conjunto="dev")
    res = cn.run(model, tok, c, "ocurrio", out, conjunto="dev")
    assert len(res) == 4 and (np.sign(res["logit_si"]) == [-1, 1, -1, 1]).all()
    t = am.claim_auc(res, n_boot=50).iloc[0]
    assert t["auc"] == 1.0 and t["pct_si"] == 0.5
    with pytest.raises(ValueError):
        cn.run(model, tok, c, "otra", out)


def test_cruce_correlaciones_y_cuantiles():
    rng = np.random.default_rng(0)
    n = 80
    y = np.tile([0, 1], n // 2)
    memoria = rng.normal(size=n)
    # el clasificador acierta más cuanto más «reconoce» la noticia
    logit = np.where(y == 1, 1, -1) * (2 + 3 * memoria) + rng.normal(scale=.1, size=n)
    clf = pd.DataFrame({"Id": range(n), "label": y, "logit_diff": logit})
    memo = pd.DataFrame({"set": "dev", "Id": range(n), "mink": memoria, "n_marcadores": rng.integers(0, 5, n)})
    df = am.merge(clf, memo)
    assert {"margen", "acierto", "rec_mink", "n_marcadores"} <= set(df.columns)
    cor = am.correlations(df, ["rec_mink"]).set_index("grupo")
    assert cor.loc["todas", "rho"] > 0.9 and cor.loc["Fake", "rho"] > 0.9 and "rho_parcial" in cor
    q = am.by_quantile(df, "rec_mink", n_boot=50)
    assert len(q) == 4 and q["accuracy"].iloc[-1] > q["accuracy"].iloc[0]
    with pytest.raises(ValueError):
        am.merge(clf, pd.concat([memo, memo.assign(set="control")]))


def test_familiaridad_frente_a_control():
    know = pd.DataFrame({"set": ["dev"] * 4 + ["control"] * 2, "pregunta": "conoce",
                         "label": [0, 0, 1, 1, 0, 0], "logit_si": [3, 2, -9, -9, -1, -2]})
    r = am.familiarity_vs_control(know, "dev")
    assert r["n_corpus"] == 2 and r["auc"] == 1.0
