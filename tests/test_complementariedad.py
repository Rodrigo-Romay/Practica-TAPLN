"""Tests del análisis de complementariedad de modelos."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import complementariedad as cp  # noqa: E402


def _logits():
    y = np.array([1, 1, 0, 0, 1, 0])
    L = pd.DataFrame({"a": [5.0, 4.0, -3.0, -2.0, 6.0, -1.0],      # perfecto
                      "b": [5.0, -1.0, -3.0, 2.0, 6.0, -1.0],       # falla las noticias 1 y 3
                      "c": [-2.0, -1.0, -3.0, 2.0, 6.0, -1.0]})     # falla 0, 1 y 3
    return y, L


def test_errores_y_metricas():
    y, L = _logits()
    err = cp.errors(y, L)
    assert err.sum().to_dict() == {"a": 0, "b": 2, "c": 3}
    m = cp.single_metrics(y, L)
    assert m.loc["a", "auc"] == 1.0 and m.loc["a", "f1_fake"] == 1.0 and m.loc["b", "errores"] == 2


def test_solapamiento_suma_n_y_detecta_errores_compartidos():
    y, L = _logits()
    o = cp.error_overlap(cp.errors(y, L))
    assert o["observado"].sum() == 6 and o["esperado_si_independientes"].sum() == pytest.approx(6)
    assert o.loc[o["modelos_que_fallan"] == 2, "observado"].iloc[0] == 2      # noticias 1 y 3 las fallan b y c


def test_ensemble_tipifica_escalas():
    y, L = _logits()
    big = L.assign(a=L["a"] * 100)                    # un modelo con otra escala no debe dominar la media
    assert np.allclose(cp.zscores(big)["a"], cp.zscores(L)["a"])
    assert cp.ensemble(L, ["a", "b"]).shape == (6,)


def test_comparar_con_referencia():
    y, L = _logits()
    out = cp.compare_to_reference(y, L, ["a", "b"], ref="a", n_boot=200)
    assert {"dif_auc", "dif_f1_fake", "p_auc", "auc_ensemble", "f1_ensemble"} <= set(out)
    assert out["dif_auc"] <= 0 + 1e-9                  # nada puede superar al clasificador perfecto


def test_acuerdo_y_confianza():
    y, L = _logits()
    d = cp.disagreement_accuracy(y, L, ["a", "b", "c"], ref="a").set_index("situacion")
    assert d.loc["coinciden", "n"] + d.loc["discrepan", "n"] == 6 and d.loc["coinciden", "exactitud"] == 1.0
    c = cp.confidence_accuracy(y, L, ref="b").set_index("confianza")
    assert c["n"].sum() == 6


def test_carga_rechaza_noticias_distintas(tmp_path):
    base = pd.DataFrame({"Id": [1, 2], "label": [0, 1], "logit_diff": [-1.0, 1.0]})
    base.to_csv(tmp_path / "a.csv", index=False)
    base.assign(Id=[1, 3]).to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(ValueError):
        cp.load_scores(tmp_path, {"a": "a.csv", "b": "b.csv"})
