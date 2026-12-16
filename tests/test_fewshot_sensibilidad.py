"""Sensibilidad del few-shot (R2): variantes, caché del prefijo y análisis."""
import numpy as np
import pandas as pd
import pytest
import torch

import analisis_fewshot as af
import data_utils as du
import experiments as ex
import fewshot_sensibilidad as fsens
import llm
import llm_fewshot as fs
import preprocessing as pp
from fakes import FakeModel, FakeTok, make_project


@pytest.fixture
def proyecto(tmp_path):
    root = make_project(tmp_path)
    splits = du.load_clean_splits(root)
    return root, splits, pp.media_regex_from_splits(splits)


def test_reorder_mantiene_ejemplos():
    ej = [(f"h{i}", "b", 1 - i % 2) for i in range(8)]   # F, T, F, T...
    for orden in fsens.ORDENES:
        r = fsens.reorder(ej, orden)
        assert sorted(r) == sorted(ej)
    assert fsens.label_sequence(fsens.reorder(ej, "FT")) == "FTFTFTFT"
    assert fsens.reorder(ej, "FT") == ej
    assert fsens.label_sequence(fsens.reorder(ej, "TF")) == "TFTFTFTF"
    assert fsens.label_sequence(fsens.reorder(ej, "FFTT")) == "FFFFTTTT"
    assert fsens.label_sequence(fsens.reorder(ej, "TTFF")) == "TTTTFFFF"
    assert fsens.reorder(ej, "azar") == fsens.reorder(ej, "azar")   # reproducible
    assert af.sequence("TTFF") == "TTTTFFFF"
    with pytest.raises(ValueError):
        fsens.reorder(ej, "otro")


def test_variante_ft_es_la_congelada(proyecto):
    root, splits, media_re = proyecto
    congelado = ex.experiment(splits, media_re, "dev", "fewshot_fijo", "base", k=4, seed=42)
    e = fsens.variant(splits, media_re, 42, "FT", k=4)
    assert e["pid"] == congelado["pid"]
    assert e["examples"] == congelado["provider"](None)[0]
    otros = {fsens.variant(splits, media_re, s, o, k=4)["pid"] for s, o in [(42, "TF"), (42, "TTFF"), (1, "FT")]}
    assert len(otros) == 3 and e["pid"] not in otros
    assert fsens.variant(splits, media_re, 1, "FT", k=4)["examples"] != e["examples"]


def test_run_variant_sin_cache_igual_que_run_examples(proyecto, tmp_path):
    """FakeModel no devuelve caché: se desactiva sola y puntúa igual que el código congelado."""
    root, splits, media_re = proyecto
    tok = FakeTok()
    model = FakeModel(tok)
    e = fsens.variant(splits, media_re, 42, "FT", k=4)
    a = fsens.run_variant(model, tok, e, tmp_path / "a.csv")
    b = ex.run(model, tok, e, tmp_path / "b.csv")
    assert not a["cache"].any()
    np.testing.assert_allclose(a.sort_values("Id")["logit_diff"], b.sort_values("Id")["logit_diff"])
    assert (a["prompt_id"] == e["pid"]).all()
    # reanudable y protegido frente a mezclar prompts
    assert len(fsens.run_variant(model, tok, e, tmp_path / "a.csv")) == len(a)
    otra = fsens.variant(splits, media_re, 42, "TF", k=4)
    with pytest.raises(ValueError):
        fsens.run_variant(model, tok, otra, tmp_path / "a.csv")


def _tiny_gemma4(tok):
    tr = pytest.importorskip("transformers")
    if not hasattr(tr, "Gemma4ForCausalLM"):
        pytest.skip("transformers sin Gemma 4")
    torch.manual_seed(0)
    cfg = tr.Gemma4TextConfig(
        vocab_size=tok.size, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, sliding_window=8, vocab_size_per_layer_input=tok.size,
        hidden_size_per_layer_input=0,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"])
    return tr.Gemma4ForCausalLM(cfg).eval()


def test_cache_del_prefijo_igual_que_pasada_completa():
    """Con atención de ventana deslizante (más corta que el prefijo) la caché da lo mismo."""
    tok = FakeTok(size=3000)
    for w in ("Falsa", "Verdadera"):
        tok._id(w)
    model = _tiny_gemma4(tok)
    ejemplos = [(f"titular {i}", " ".join(f"p{(i * 7 + j) % 40}" for j in range(20)), 1 - i % 2) for i in range(4)]
    sc = fsens.PrefixScorer(model, tok, fsens.common_prefix_ids(tok, ejemplos), check=2)
    assert len(sc.prefix) > 8
    for i in range(4):
        p = fs.render_prompt(tok, f"noticia {i}", " ".join(f"c{(i * 13 + j) % 60}" for j in range(10 + 3 * i)), ejemplos)
        r = sc.score(p)
        full = llm.score_prompt(model, tok, p, llm.answer_ids(tok))
        assert r["cache"]
        assert abs(r["logit_diff"] - full["logit_diff"]) < 1e-4
    assert sc.info()["cache_activa"] and sc.info()["comprobadas"] == 2


def _runs_sinteticas(n=40):
    rng = np.random.default_rng(0)
    y = np.arange(n) % 2
    base = (2 * y - 1) * 3 + rng.normal(0, 2, n)
    partes = []
    for nombre, desp in [("s42_FT", 0.0), ("s42_TF", 1.0), ("s1_FT", -0.5), ("s2_FT", 0.3)]:
        meta = fsens.parse_name(nombre)
        partes.append(pd.DataFrame({"Id": np.arange(1, n + 1), "label": y, "logit_diff": base + desp,
                                    "nombre": nombre, "seed": meta["seed"], "orden": meta["orden"],
                                    "secuencia": af.sequence(meta["orden"]), "cache": True, "segundos": 1.0}))
    return pd.concat(partes, ignore_index=True)


def test_analisis():
    runs = _runs_sinteticas()
    t = af.metrics_table(runs, n_boot=200)
    assert set(t["nombre"]) == {"s42_FT", "s42_TF", "s1_FT", "s2_FT"}
    assert t.loc[t["nombre"] == "s42_TF", "ultimo"].item() == "F"
    assert np.allclose(t["auc"], t["auc"].iloc[0])        # desplazar no cambia el orden
    assert t.set_index("nombre").loc["s42_TF", "pct_fake"] >= t.set_index("nombre").loc["s1_FT", "pct_fake"]
    sp = af.spread(t)
    assert set(sp["grupo"]) == {"semillas (orden FT)", "órdenes (semilla 42)"}
    assert sp.query("grupo == 'semillas (orden FT)' and metrica == 'auc'")["n_ejecuciones"].item() == 3
    pw = af.pairwise(runs)
    assert np.allclose(np.diag(pw["desacuerdo"]), 0) and np.allclose(np.diag(pw["spearman"]), 1)
    st = af.stability(runs)
    assert len(st) == 40 and set(st["n_ejecuciones"]) == {4}
    s = af.stability_summary(st)
    assert abs(s["pct_siempre_bien"] + s["pct_siempre_mal"] + s["pct_depende"] - 1) < 1e-9
    ens = af.ensemble(runs, ["s42_FT", "s1_FT", "s2_FT"], n_boot=200)
    assert ens["n"] == 40
    comp = af.compare_to(runs, "s42_FT", n_boot=200)
    assert len(comp) == 3 and "dif_auc" in comp
    ref = runs[runs["nombre"] == "s42_FT"][["Id", "logit_diff"]]
    ag = af.agreement_with(runs, "s42_FT", ref)
    assert ag["max_dif"] == 0 and ag["pred_distinta"] == 0


def test_load_runs(tmp_path):
    runs = _runs_sinteticas(10)
    for nombre, g in runs.groupby("nombre"):
        g.drop(columns=["nombre", "seed", "orden", "secuencia"]).to_csv(
            tmp_path / f"sens_dev_gemma4-31b_{nombre}.csv", index=False)
    r = af.load_runs(tmp_path)
    assert len(r) == 40 and set(r["orden"]) == {"FT", "TF"}
    assert af.load_runs(tmp_path / "vacia").empty
