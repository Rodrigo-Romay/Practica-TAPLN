"""Sensibilidad a la entrada: construcción de entradas, puntuación con modelo falso y métricas."""
import json

import numpy as np
import pandas as pd
import pytest

import evaluate_recent as er
import sensibilidad_entrada as si
from fakes import fake_loader, make_project, make_texts

KEY = si.KEY


@pytest.fixture
def project(tmp_path):
    root = make_project(tmp_path, n_train=60, n_dev=40)
    (root / "results" / "final").mkdir(parents=True)
    cfg = {"sistemas": [{"clave": KEY, "papel": "principal", "modo": "fewshot_fijo", "prompt": "base", "k": 8,
                         "umbral": 0.0}], "baseline": {"nombre": "tfidf-char-svm", "kind": "char", "clf": "svm"}}
    (root / "results" / "final" / "config_final.json").write_text(json.dumps(cfg), encoding="utf-8")
    recent = root / "data" / "recent"
    recent.mkdir()
    make_texts(30, 7).to_csv(recent / "sinteticos.csv", index=False)
    make_texts(12, 8).assign(Headline="").to_csv(recent / "originales.csv", index=False)
    dev = er.load_corpus(root)[0]["dev"].head(20).reset_index(drop=True)
    dev.assign(Id_dev=dev["Id"], Id=range(1, 21)).to_csv(recent / "dev_reescrito.csv", index=False)
    material = pd.DataFrame({"Id_dev": dev["Id"], "label": dev["label"], "Headline_original": dev["Headline"],
                             "material": [f"{h}. Primeras palabras del texto número {i}" for i, h in enumerate(dev["Headline"])]})
    material.to_csv(recent / "dev_material.csv", index=False)
    return root


def test_material_separa_titular_y_cuerpo():
    m = pd.DataFrame({"Id_dev": [5], "label": [1], "Headline_original": ["TITULAR EN MAYÚSCULAS"],
                      "material": ["Titular en mayúsculas. Empieza el cuerpo de la noticia"]})
    out = si.material_inputs(m, None).iloc[0]
    assert out["Id"] == 5 and out["headline"] == "Titular en mayúsculas"
    assert out["body"] == "Empieza el cuerpo de la noticia"


def test_entradas_sin_contenido_y_solo_titular():
    free = si.context_free_inputs()
    assert len(free) == 3 and free["Id"].is_unique and (free["body"] != "").all()
    inp = pd.DataFrame({"Id": [1], "label": [0], "headline": ["T"], "body": ["largo largo"]})
    assert si.headline_only(inp).iloc[0]["body"] == si.NO_BODY


def test_puntuar_todas_las_pruebas(project):
    data, out = project / "data" / "recent", project / "results" / "sensibilidad_entrada"
    paths = si.cmd_score(project, data, out, loader=fake_loader)
    names = [p.name.split("_gemma4")[0].replace("scores_", "") for p in paths]
    assert names[:2] == ["material", "contextual"]                 # primero lo más barato y valioso
    assert {"fecha_dev_corto", "fecha_dev_reescrito", "fecha_originales", "fecha_sinteticos", "sin_titular",
            "solo_titular", "palabras_25", "palabras_50", "palabras_100"} <= set(names)
    sizes = dict(zip(names, (len(pd.read_csv(p)) for p in paths)))
    assert sizes["material"] == 20 and sizes["fecha_dev_corto"] == 20 and sizes["fecha_sinteticos"] == 30
    assert sizes["contextual"] == 3 and sizes["sin_titular"] == 40


def test_reanuda_sin_repetir(project):
    data, out = project / "data" / "recent", project / "results" / "sensibilidad_entrada"
    si.cmd_score(project, data, out, only=["contextual"], loader=fake_loader)
    n = len(list(out.glob("*.csv")))
    si.cmd_score(project, data, out, only=["contextual"], loader=fake_loader)
    assert len(list(out.glob("*.csv"))) == n


def test_aviso_de_fecha_cambia_el_prompt_y_la_huella(project):
    jobs = {n: (i, p) for n, i, p in si.build_jobs(project, project / "data" / "recent")}
    assert si.DATE_NOTICE in jobs["fecha_sinteticos"][1] and si.DATE_NOTICE not in jobs["sin_titular"][1]
    a = er.scores_path(project, "x", KEY, jobs["sin_titular"][0], [], jobs["sin_titular"][1])
    b = er.scores_path(project, "x", KEY, jobs["sin_titular"][0], [], jobs["sin_titular"][1] + si.DATE_NOTICE)
    assert a != b


def test_metricas_pareadas_y_desplazamiento():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 30)
    ref = np.where(y == 1, 5.0, -5.0) + rng.normal(0, 2, 60)
    out = si.paired(y, ref + 3.0, ref, n_boot=200)
    assert out["auc_new"] == pytest.approx(out["auc_ref"])         # sumar una constante no cambia el AUC
    assert out["pct_fake_new"] >= out["pct_fake_ref"] and out["dif_auc_inf"] <= out["dif_auc"] <= out["dif_auc_sup"]
    s = si.shift_mean(y, ref + 3.0, ref, n_boot=200).set_index("clase")
    assert s.loc["True", "cambio_medio"] == pytest.approx(3.0) and s.loc["Fake", "inf"] <= 3.0 <= s.loc["Fake", "sup"]


def test_ece_y_calibracion_contextual():
    y = np.array([0, 1, 0, 1])
    assert si.ece(y, np.array([0.0, 1.0, 0.0, 1.0])) == 0.0
    assert si.ece(y, np.array([0.9, 0.9, 0.9, 0.9])) > 0.3
    assert si.context_bias(pd.DataFrame({"logit_diff": [2.0, 4.0]})) == 3.0
    s = np.array([-1.0, 1.0, 2.0, 4.0])
    t = si.calibrate_table({"a": (s, y)}, bias=2.0).iloc[0]
    assert t["pct_fake_antes"] == 0.75 and t["pct_fake_despues"] == 0.25 and t["auc"] == 0.75


def test_evaluar_de_principio_a_fin(project):
    data, out = project / "data" / "recent", project / "results" / "sensibilidad_entrada"
    rec = project / "results" / "recent"
    rec.mkdir(parents=True)
    # «puntuaciones congeladas»: el mismo modelo falso con el prompt base y sin aviso
    er.cmd_score(project, data, rec, loader=fake_loader)
    dev = er.load_corpus(project)[0]["dev"]
    rng = np.random.default_rng(1)
    for name, df in (("ajuste_dev_" + KEY + "__base_k8", dev), ("test_" + KEY + "__base_k8", dev)):
        folder = project / ("results/llm" if name.startswith("ajuste") else "results/final")
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"Id": df["Id"], "label": df["label"], "logit_diff": rng.normal(0, 4, len(df))}).to_csv(
            folder / f"{name}.csv", index=False)
    si.cmd_score(project, data, out, loader=fake_loader)
    tables = si.cmd_evaluate(project, out, out)
    assert {"material", "contextual", "fecha", "fecha_cambio_margen", "entrada_dev"} <= set(tables)
    assert set(tables["entrada_dev"]["variante"]) == {"sin_titular", "solo_titular", "palabras_25", "palabras_50",
                                                      "palabras_100"}
    assert (out / "contextual.csv").exists() and (tables["fecha"]["n"] > 0).all()
