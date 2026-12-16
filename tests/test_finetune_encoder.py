"""Fine-tuning del encoder (B1): datos, validación cruzada, modelos finales y análisis, sin descargas."""
import numpy as np
import pandas as pd
import pytest

import finetune_encoder as fe
from fakes import make_project


@pytest.fixture
def proyecto(tmp_path):
    root = make_project(tmp_path, n_train=40, n_dev=24, n_test=24)
    train = pd.read_csv(root / "data" / "processed" / "train.csv")
    (root / "results" / "eda").mkdir(parents=True)
    pd.DataFrame({"Id": train["Id"], "grupo": train["Id"] % 13}).to_csv(
        root / "results" / "eda" / "10_train_grupos.csv", index=False)
    return root


@pytest.fixture
def tiny_loader(proyecto, tmp_path):
    """BERT diminuto (pesos aleatorios) con un vocabulario hecho con las palabras del proyecto."""
    tr = pytest.importorskip("transformers")
    sets, _ = fe.load_sets(proyecto)
    palabras = sorted({w for d in sets.values() for t in d["text"] for w in t.lower().split()})
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + palabras), encoding="utf-8")
    tok = tr.BertTokenizerFast(vocab_file=str(vocab))

    def loader(nombre):
        import torch
        torch.manual_seed(0)
        cfg = tr.BertConfig(vocab_size=tok.vocab_size, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                            intermediate_size=32, max_position_embeddings=128, num_labels=2)
        return tok, tr.BertForSequenceClassification(cfg)
    return loader


def test_load_sets(proyecto):
    sets, groups = fe.load_sets(proyecto)
    assert {"train", "dev", "test"} <= set(sets)
    assert "dev_corto" not in sets            # sin sintéticos no hay longitud de referencia
    assert len(groups) == len(sets["train"]) and not pd.isna(groups).any()
    for d in sets.values():
        assert {"Id", "label", "text"} <= set(d) and d["text"].str.len().gt(0).all()
        assert "http" not in " ".join(d["text"])   # mismo texto limpio que el SVM


def test_cv_y_eleccion(proyecto, tiny_loader, tmp_path):
    sets, groups = fe.load_sets(proyecto)
    out = tmp_path / "res"
    cv = fe.run_cv("tiny", sets["train"], groups, out, lrs=(1e-3, 5e-3), max_epocas=2, n_pliegues=2,
                   loader=tiny_loader, max_len=64, batch=8, log=False)
    assert len(cv) == 2 * 2 * 2 and set(cv["epoca"]) == {1, 2}
    assert cv["auc"].between(0, 1).all()
    cfg = fe.choose_config(cv)
    assert cfg["lr"] in (1e-3, 5e-3) and cfg["epocas"] in (1, 2) and cfg["pliegues"] == 2
    s = fe.cv_summary(cv)
    assert abs(s["auc"].max() - cfg["auc_cv"]) <= 0.001 + 1e-12
    # reanudable: no vuelve a entrenar
    llamadas = []
    fe.run_cv("tiny", sets["train"], groups, out, lrs=(1e-3, 5e-3), max_epocas=2, n_pliegues=2,
              loader=lambda n: llamadas.append(n) or tiny_loader(n), max_len=64, batch=8, log=False)
    assert llamadas == []


def test_final_puntua_y_test_sin_etiqueta(proyecto, tiny_loader, tmp_path):
    sets, _ = fe.load_sets(proyecto)
    out = tmp_path / "res"
    cfg = {"lr": 1e-3, "epocas": 1}
    paths = fe.run_final("tiny", sets, cfg, out, semillas=(0, 1), loader=tiny_loader, max_len=64, batch=8, log=False)
    assert all(fe.is_complete(p, sets) for p in paths)
    sc = fe.load_scores(out)
    assert set(sc["semilla"]) == {0, 1} and set(sc["conjunto"]) == {"dev", "test"}
    assert (sc.loc[sc["conjunto"] == "test", "label"] == -1).all()
    assert np.isfinite(sc["logit_diff"]).all()
    m = fe.mean_scores(sc)
    assert len(m) == len(sets["dev"]) + len(sets["test"]) and (m["semillas"] == 2).all()
    t = fe.metrics_by_seed(sc)
    assert set(t["semilla"]) == {"0", "1", "media"} and set(t["conjunto"]) == {"dev"}
    assert len(fe.seed_spread(t)) == 1
    # el uso de test queda registrado
    met = fe.evaluate_test(proyecto, sc, "tiny", quien="pytest", nota="prueba")
    assert len(met) == 2 and (proyecto / "results" / "test_evaluations.log").exists()


def test_errores_y_ensemble():
    y = np.array([0, 0, 1, 1, 0, 1])
    data = {"dev": (y, {"a": (np.array([-1, 1, 2, 3, -2, -1.0]), 0.0), "b": (np.array([-1, 2, 2, -3, -2, 1.0]), 0.0)})}
    o = fe.errors_overlap(data, "a", "b")
    assert (o["errores_A"], o["errores_B"], o["ambos"]) == (2, 2, 1)
    z = fe.zscore_ensemble(data, ["a", "b"], "dev")
    assert z.shape == y.shape and abs(z.mean()) < 1e-9
