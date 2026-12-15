"""Tests del análisis de errores de dev_reescrito."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analisis_reescrito as ar  # noqa: E402


def test_rasgos_del_texto():
    f = ar.text_features('Pedro Pérez dijo "algo" en 2020. No se brindaron detalles. Se espera una reacción.')
    assert f["palabras"] == 14 and f["frases"] == 3
    assert f["comillas"] == 1 and f["digitos"] == 4
    assert f["vaguedad_prop"] == pytest.approx(2 / 3)       # "no se brindaron" y "se espera"
    assert f["mayus_prop"] > 0                                # "Pérez" no abre frase


def test_rasgos_con_texto_vacio():
    f = ar.text_features(float("nan"))
    assert f["palabras"] == 0 and f["frases"] == 1 and f["vaguedad_prop"] == 0


def _datos():
    rew = pd.DataFrame({"Id": [1, 2, 3, 4], "Id_dev": [10, 20, 30, 40], "label": [0, 0, 1, 1],
                        "Text": ["Una frase.", "Otra frase.", "Fake uno.", "Fake dos."]})
    short = pd.DataFrame({"Id": [10, 20, 30, 40, 50], "logit_diff": [-5.0, -3.0, 4.0, 6.0, 0.0]})
    new = pd.DataFrame({"Id": [1, 2, 3, 4], "logit_diff": [5.0, -1.0, 3.0, 7.0]})
    return rew, short, new


def test_tabla_empareja_por_id_dev():
    t = ar.build_table(*_datos())
    assert t["m_corto"].tolist() == [-5.0, -3.0, 4.0, 6.0]
    assert t["delta"].tolist() == [10.0, 2.0, -1.0, 1.0]


def test_tabla_falla_si_falta_puntuacion():
    rew, short, new = _datos()
    with pytest.raises(ValueError):
        ar.build_table(rew, short.iloc[1:], new)


def test_cambio_por_clase():
    out = ar.shift_by_class(ar.build_table(*_datos()), n_boot=200).set_index("clase")
    assert out.loc["True", "pasan_a_fake"] == 1 and out.loc["True", "dejan_de_fake"] == 0
    assert out.loc["True", "pred_fake_antes"] == 0 and out.loc["True", "pred_fake_despues"] == 0.5
    assert out.loc["Fake", "pasan_a_fake"] == 0 and out.loc["Fake", "mediana_delta"] == 0.0
    assert out.loc["True", "inf"] <= out.loc["True", "mediana_delta"] <= out.loc["True", "sup"]


def test_asociacion_ignora_rasgos_constantes():
    rng = np.random.default_rng(0)
    t = pd.DataFrame({"label": [0] * 10 + [1] * 10, "m_rew": rng.normal(size=20), "delta": rng.normal(size=20)})
    for f in ar.FEATURES:
        t[f] = rng.normal(size=20)
    t["digitos"] = 0                                          # constante: no se puede calcular Spearman
    out = ar.feature_association(t)
    assert "digitos" not in set(out["rasgo"]) and len(out) == 2 * 2 * (len(ar.FEATURES) - 1)


def _revision():
    return pd.DataFrame({"Id_dev": [10, 20, 30, 40], "veredicto": ["inv_grave", "fiel", "fiel", "relleno"]})


def test_revision_por_veredicto():
    out = ar.review_by_verdict(ar.build_table(*_datos()), _revision())
    row = out[(out["clase"] == "True") & (out["veredicto"] == "inv_grave")].iloc[0]
    assert row["n"] == 1 and row["pred_fake"] == 1 and row["pred_fake_antes"] == 0
    assert set(out["veredicto"]) == {"inv_grave", "fiel", "relleno"}


def test_auc_quitando_veredictos():
    t = ar.build_table(*_datos())
    all_ = ar.auc_without(t, _revision(), ())
    assert all_["n"] == 4 and all_["auc_antes"] == 1.0
    sin = ar.auc_without(t, _revision(), ("inv_grave",))
    assert sin["n"] == 3 and sin["auc_reescrito"] == 1.0


def test_fisher_devuelve_probabilidad():
    t = ar.build_table(*_datos())
    p = ar.fisher_pred_fake(t, _revision(), 1, "relleno")
    assert 0.0 <= p <= 1.0
