"""RAG con verificadores (O1): base de conocimiento, exclusión del desmentido de origen, puntuación y análisis."""
import numpy as np
import pandas as pd
import pytest

import llm
import llm_fewshot as fs
import rag_verificadores as rv
from fakes import FakeModel, FakeTok, make_project, make_texts


def _recent_y_conjuntos(root):
    """recent.csv con 4 desmentidos (el 2 y el 3, casi iguales) y 2 noticias; originales y sintéticos
    con Fake que salen de los desmentidos 1 y 2."""
    rec = root / "data" / "recent"
    rec.mkdir(parents=True)
    des = [(101, "No, el bulo del agua", "Es falso el bulo del agua contaminada en la ciudad."),
           (102, "No, el bulo del voto", "Es falso el bulo del voto por correo anulado."),
           (103, "Falso: el bulo del voto", "Es falso el bulo del voto por correo anulado otra vez."),
           (104, "No, el bulo del tren", "Es falso el bulo del tren cancelado.")]
    filas = [{"Id": i, "Category": "Fake", "Topic": "", "Source": "Verificador", "Headline": h, "Text": f"{h}\n{t}",
              "Link": f"https://verifica.es/{i}", "label": 1, "Date": "2026-11-20", "kind": "desmentido"}
             for i, h, t in des]
    filas += [{"Id": 201 + j, "Category": "True", "Topic": "", "Source": "Diario", "Headline": f"Noticia oficial {j}",
               "Text": f"Noticia oficial {j}\nEl ayuntamiento informa oficial del plan.", "Link": f"https://diario.es/{j}",
               "label": 0, "Date": "2026-11-21", "kind": "noticia"} for j in range(2)]
    pd.DataFrame(filas).to_csv(rec / "recent.csv", index=False)
    for nombre, origen in (("originales", 101), ("sinteticos", 102)):
        d = make_texts(6, 9 if nombre == "originales" else 10)
        d["Link"] = [f"https://verifica.es/{origen}" if y == 1 else f"https://diario.es/x{i}"
                     for i, y in zip(d["Id"], d["label"])]
        d["kind"] = np.where(d["label"] == 1, "bulo", "noticia")
        d.drop(columns="full_text").to_csv(rec / f"{nombre}.csv", index=False)


@pytest.fixture
def sets(tmp_path):
    root = make_project(tmp_path)
    _recent_y_conjuntos(root)
    return root, rv.load_sets(root)


class BowEmbedder:
    """Bolsa de palabras normalizada: basta para probar la recuperación sin descargar BGE-M3."""

    def __init__(self, textos):
        self.vocab = {w: i for i, w in enumerate(sorted({w for t in textos for w in t.lower().split()}))}

    def encode(self, textos, is_query=False):
        X = np.zeros((len(textos), len(self.vocab)))
        for i, t in enumerate(textos):
            for w in t.lower().split():
                if w in self.vocab:
                    X[i, self.vocab[w]] += 1
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


def _retr(s, conjunto, umbral=0.8):
    kb_t = rv.kb_texts(s["kb"])
    q_t = rv.query_texts(s["inputs"][conjunto])
    emb = BowEmbedder(kb_t + q_t)
    return rv.retrieve(emb.encode(q_t, True), emb.encode(kb_t), s["kb"], s["inputs"][conjunto],
                       s["links"][conjunto], conjunto, k=2, umbral_dup=umbral)


def test_base_y_conjuntos(sets):
    root, s = sets
    assert list(s["kb"]["doc_id"]) == [101, 102, 103, 104]
    assert not s["kb"]["texto"].str.startswith("No, el bulo").any()        # sin el titular repetido
    assert set(s["inputs"]) == {"dev", "originales", "sinteticos"}
    assert len(s["links"]["originales"]) == len(s["inputs"]["originales"]) == 6


def test_exclusion_del_origen_y_duplicados(sets):
    root, s = sets
    r = _retr(s, "sinteticos")
    fake = r[r["label"] == 1]
    assert (fake["origen"] == 102).all()
    assert not (fake["doc_id"] == 102).any()                               # nunca el desmentido de origen
    ver, est = fake[fake["condicion"] == "verificadores"], fake[fake["condicion"] == "estricta"]
    assert (ver["n_excluidos"] == 1).all()
    assert (est["n_excluidos"] == 2).all() and not (est["doc_id"] == 103).any()   # 103 es casi igual a 102
    true = r[r["label"] == 0]
    assert (true["origen"] == -1).all() and (true["n_excluidos"] == 0).all()
    assert r.groupby(["Id", "condicion"]).size().eq(2).all()
    ev = rv.evidence_for(r, s["kb"], "sinteticos", "verificadores")
    assert set(ev) == set(s["inputs"]["sinteticos"]["Id"]) and all(len(v) == 2 for v in ev.values())
    resumen = rv.retrieval_summary(r)
    assert set(resumen["condicion"]) == {"verificadores", "estricta"}
    rev = rv.review_table(r, s["inputs"], conjuntos=("sinteticos",))
    assert len(rev) == 6 and {"noticia", "desmentido_top1"} <= set(rev.columns)


def test_experimentos_y_puntuacion(sets, tmp_path):
    root, s = sets
    r = pd.concat([_retr(s, c) for c in rv.CONJUNTOS], ignore_index=True)
    exps = {cond: rv.experiment(s, "originales", cond, r) for cond in rv.CONDICIONES}
    assert len({e["pid"] for e in exps.values()}) == 3
    assert exps["verificadores"]["examples"] == rv.frozen_examples(s["splits"], s["media_re"])
    with pytest.raises(ValueError):
        rv.experiment(s, "originales", "verificadores", None)
    fila = next(exps["verificadores"]["inputs"].itertuples(index=False))
    ctx, n = exps["verificadores"]["context"](fila)
    assert n == 2 and ctx.startswith("Evidencias recuperadas")
    assert exps["sin_evidencia"]["context"](fila) == (rv.SIN_EVIDENCIA, 0)

    tok = FakeTok()
    model = FakeModel(tok)
    a = rv.run(model, tok, exps["sin_evidencia"], rv.out_file(tmp_path, exps["sin_evidencia"]))
    b = rv.run(model, tok, exps["verificadores"], rv.out_file(tmp_path, exps["verificadores"]))
    assert len(a) == len(b) == 6 and (b["n_evidencias"] == 2).all()
    # el FakeModel cuenta «bulo» en el último turno: las evidencias (que dicen «bulo») suben el margen
    assert (b.sort_values("Id")["logit_diff"].to_numpy() > a.sort_values("Id")["logit_diff"].to_numpy()).all()
    assert rv.is_complete(rv.out_file(tmp_path, exps["verificadores"]), 6)
    assert len(rv.run(model, tok, exps["verificadores"], rv.out_file(tmp_path, exps["verificadores"]))) == 6
    with pytest.raises(ValueError):
        rv.run(model, tok, exps["estricta"], rv.out_file(tmp_path, exps["verificadores"]))


def test_prefijo_con_contexto():
    """El prefijo común acaba antes del contexto: los prompts con evidencias empiezan por él."""
    tok = FakeTok()
    ej = [(f"t{i}", f"cuerpo {i}", 1 - i % 2) for i in range(4)]
    pre = rv.prefix_ids(tok, ej, fs.PROMPTS["evidencias"])
    for ctx in ("Evidencias uno.", rv.SIN_EVIDENCIA):
        ids = tok(fs.render_prompt(tok, "h", "b c", ej, ctx, fs.PROMPTS["evidencias"]))["input_ids"]
        assert ids[:len(pre)] == pre and len(ids) > len(pre)


def test_cache_con_evidencias_igual_que_pasada_completa():
    tr = pytest.importorskip("transformers")
    if not hasattr(tr, "Gemma4ForCausalLM"):
        pytest.skip("transformers sin Gemma 4")
    import torch
    import fewshot_sensibilidad as fsens
    tok = FakeTok(size=3000)
    for w in ("Falsa", "Verdadera"):
        tok._id(w)
    torch.manual_seed(0)
    cfg = tr.Gemma4TextConfig(
        vocab_size=tok.size, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, sliding_window=8, vocab_size_per_layer_input=tok.size,
        hidden_size_per_layer_input=0,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"])
    model = tr.Gemma4ForCausalLM(cfg).eval()
    ej = [(f"titular {i}", " ".join(f"p{(i * 7 + j) % 40}" for j in range(20)), 1 - i % 2) for i in range(4)]
    sc = fsens.PrefixScorer(model, tok, rv.prefix_ids(tok, ej, fs.PROMPTS["evidencias"]), check=2)
    for i in range(3):
        p = fs.render_prompt(tok, f"noticia {i}", " ".join(f"c{j}" for j in range(8 + i)), ej,
                             f"Evidencias {' '.join(f'e{i}{j}' for j in range(5))}", fs.PROMPTS["evidencias"])
        res = sc.score(p)
        full = llm.score_prompt(model, tok, p, llm.answer_ids(tok))
        assert res["cache"] and abs(res["logit_diff"] - full["logit_diff"]) < 1e-4


def test_analisis(sets, tmp_path):
    root, s = sets
    inputs = s["inputs"]
    rng = np.random.default_rng(0)
    out = tmp_path / "out"
    out.mkdir()
    for cond, desp in (("sin_evidencia", 0.0), ("verificadores", 2.0)):
        for c in ("originales", "sinteticos"):
            y = inputs[c]["label"].to_numpy()
            pd.DataFrame({"Id": inputs[c]["Id"], "logit_diff": (2 * y - 1) * 3 + desp + rng.normal(0, 1, len(y))}
                         ).to_csv(out / f"scores_{cond}_{c}.csv", index=False)
    pd.DataFrame({"Id": inputs["originales"]["Id"][:3], "logit_diff": 1.0}).to_csv(
        out / "scores_estricta_originales.csv", index=False)                     # incompleta: se ignora
    sc = rv.load_scores(out, root, inputs)
    assert set(sc["sistema"]) == {"sin_evidencia", "verificadores"}
    t = rv.metrics_table(sc, n_boot=100)
    assert len(t) == 4 and list(t["conjunto"].unique()) == ["originales", "sinteticos"]
    p = rv.paired_table(sc, n_boot=100)
    assert set(zip(p["A"], p["B"])) == {("verificadores", "sin_evidencia")} and "dif_auc" in p
    sh = rv.shift_table(sc)
    assert set(sh["clase"]) == {"Fake", "True"} and (sh["mediana_cambio"] > 0).all()
