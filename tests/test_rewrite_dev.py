"""Tests del material de dev para el diseño 2×2."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rewrite_dev as rd  # noqa: E402


def _dev(n=40):
    rows = []
    for i in range(n):
        label = i % 2
        head = "ESTO ES UN TITULAR EN MAYÚSCULAS NÚMERO %d" % i if i % 4 == 1 else "Un titular normal número %d" % i
        body = ("CDMX.- Primera frase de la noticia con bastante texto para llegar a la longitud pedida, "
                "segunda frase con más contenido, tercera frase para rellenar un poco más el cuerpo.")
        if i == 3:
            body = "Maestra de *NUMBER* años que tuvo relaciones, y sigue la frase con más texto de relleno aquí."
        rows.append(dict(Id=i, label=label, Topic="Politics", Headline=head, Text=head + " " + body))
    return pd.DataFrame(rows)


def test_material_equilibrado_y_limpio():
    out = rd.build_material(_dev(), [20, 25], per_class=10)
    assert out["Category"].value_counts().to_dict() == {"Fake": 10, "True": 10}
    assert not out["material"].str.contains(r"\*|CDMX", regex=True).any()
    assert not out["material"].str.isupper().any()          # titulares en mayúsculas normalizados
    assert (out["palabras"] >= rd.MIN_MATERIAL).all()


def test_descarta_cifras_anonimizadas_incluso_en_mayusculas_normalizadas():
    dev = _dev().assign(Headline="TITULAR CON *NUMBER* PERSONAS", Text="TITULAR CON *NUMBER* PERSONAS " + "texto " * 40)
    assert rd.build_material(dev, [20], per_class=5).empty


def test_final_conserva_id_dev(tmp_path):
    rows = [dict(revisado="si", Category=c, material="m", Headline="h", Text="texto " * 50, notas="", label=int(c == "Fake"),
                 kind="dev", Source="", Link="", Date="", origin="dev_reescrito", generador="q", Id_dev=100 + i)
            for i, c in enumerate(["Fake", "True"] * 3)]
    rd.ec.write_sheet(pd.DataFrame(rows), tmp_path / "hoja.csv")
    rd.main(["final", "--reviewed", str(tmp_path / "hoja.csv"), "--final", str(tmp_path / "out.csv")])
    out = pd.read_csv(tmp_path / "out.csv", keep_default_na=False)
    assert sorted(out["Id_dev"]) == list(range(100, 106))
    assert (out["label"] == (out["Category"].astype(str) == "Fake")).all()


def test_mismas_longitudes_en_las_dos_clases():
    out = rd.build_material(_dev(), [20, 25], per_class=8)
    med = out.groupby("Category")["palabras"].median()
    assert abs(med["Fake"] - med["True"]) <= 5
