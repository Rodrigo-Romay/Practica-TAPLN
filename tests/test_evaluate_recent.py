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


def add_rewritten(project, n=20):
    """dev_reescrito a partir de las primeras noticias de dev, en otro orden."""
    dev = er.load_corpus(project)[0]["dev"].head(n).sample(frac=1, random_state=3).reset_index(drop=True)
    new = dev.assign(Id_dev=dev["Id"], Id=range(1, len(dev) + 1))
    new.to_csv(project / "data" / "recent" / "dev_reescrito.csv", index=False)
    return new


def test_2x2(project):
    data, out = project / "data" / "recent", project / "results" / "recent"
    er.cmd_score(project, data, out, loader=fake_loader)
    add_rewritten(project)
    paths = er.cmd_score(project, data, out, loader=fake_loader, only=["dev_reescrito"])
    assert [len(pd.read_csv(p)) for p in paths] == [20]
    er.cmd_evaluate(project, data, out)
    t = pd.read_csv(out / "efectos_2x2.csv")
    assert set(t.sistema) == {"llm", "svm"}
    v = t[(t.sistema == "svm") & (t.metrica == "auc")].set_index("nombre")["valor"]
    assert v["reescribir (antiguo)"] == pytest.approx(v["antiguo_original"] - v["antiguo_reescrito"])
    assert v["antigüedad (reescrito)"] == pytest.approx(v["antiguo_reescrito"] - v["reciente_reescrito"])


def test_2x2_empareja_por_id_dev(project):
    """Con las mismas puntuaciones en las dos celdas antiguas, el efecto y su IC son exactamente 0."""
    new = add_rewritten(project)
    dev = er.load_corpus(project)[0]["dev"]
    score = pd.Series(range(len(dev)), index=dev["Id"]).astype(float) - 10
    cell = lambda ids, y: (y, {"svm": (score.loc[ids].to_numpy(), 0.0)})   # noqa: E731
    d = {"dev_corto": cell(dev["Id"], dev["label"].to_numpy()),
         "dev_reescrito": cell(new["Id_dev"], new["label"].to_numpy())}
    d["originales"] = d["sinteticos"] = d["dev_corto"]
    t = er.two_by_two(d, dev["Id"], new, n_boot=50).set_index(["metrica", "nombre"])
    assert (t.loc[("auc", "reescribir (antiguo)"), ["valor", "inf", "sup"]] == 0).all()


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
