"""evaluate_recent.py de principio a fin con un modelo falso y un proyecto sintético."""
import json

import pandas as pd
import pytest

import evaluate_recent as er
from fakes import fake_loader, make_project, make_texts


@pytest.fixture
def project(tmp_path):
    root = make_project(tmp_path, n_train=60, n_dev=40)
    final = root / "results" / "final"
    final.mkdir(parents=True)
    cfg = {"sistemas": [{"clave": "gemma4-31b", "papel": "principal", "modo": "fewshot_fijo", "prompt": "base",
                         "k": 8, "umbral": 0.0}],
           "baseline": {"nombre": "tfidf-char-svm", "kind": "char", "clf": "svm", "umbral": 0.0}}
    (final / "config_final.json").write_text(json.dumps(cfg), encoding="utf-8")
    recent = root / "data" / "recent"
    recent.mkdir()
    make_texts(30, 7).to_csv(recent / "sinteticos.csv", index=False)
    make_texts(12, 8).assign(Headline="").to_csv(recent / "originales.csv", index=False)
    return root


def test_puntuar_y_evaluar(project):
    data, out = project / "data" / "recent", project / "results" / "recent"
    paths = er.cmd_score(project, data, out, loader=fake_loader)
    assert [len(pd.read_csv(p)) for p in paths] == [30, 12, 40]

    metrics, table = er.cmd_evaluate(project, data, out)
    llm = metrics[metrics.modelo == "llm"]
    # sin puntuaciones guardadas de dev completo, dev solo tiene SVM
    assert set(llm.conjunto) == {"dev_corto", "sinteticos", "originales"}
    assert set(metrics[metrics.modelo == "svm_interno"].conjunto) == {"sinteticos", "originales"}
    assert "llm - svm" in set(table[table.referencia == "dev_corto"].sistema)
    assert (table.inf <= table.sup).all()


def test_si_cambian_los_textos_no_se_reutilizan_puntuaciones(project):
    data, out = project / "data" / "recent", project / "results" / "recent"
    first = er.cmd_score(project, data, out, short=False, loader=fake_loader)[0]
    make_texts(30, 99).to_csv(data / "sinteticos.csv", index=False)
    second = er.cmd_score(project, data, out, short=False, loader=fake_loader)[0]
    assert first != second


def test_evaluar_sin_puntuaciones_deja_solo_el_svm(project):
    metrics, _ = er.cmd_evaluate(project, project / "data" / "recent", project / "results" / "recent")
    assert set(metrics.modelo) == {"svm", "svm_interno"}


def test_dev_corto_recorta_el_cuerpo():
    df = make_texts(4, 1)
    assert er.shorten(df, 5)["Text"].str.split().str.len().max() == 5
