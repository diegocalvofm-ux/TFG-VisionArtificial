"""Pruebas de src/train/etapa2/folds.py: el reparto fijo de las lechugas en pliegues (v1-08).

Lógica pura con tablas sintéticas: las lechugas son las 14 del proyecto, pero solo como nombres.
"""

import json

import pandas as pd
import pytest

from src.train.etapa2 import folds
from src.train.etapa2.cv import validar_folds

ICEBERG = [f"LI-00{i}" for i in range(1, 8)]
BATAVIA = [f"LB-00{i}" for i in range(1, 8)]
CON_ROT = {"LI-005", "LI-006", "LI-007", "LB-005", "LB-006", "LB-007"}


def _tablas(con_rot=CON_ROT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(recortes, metadata) mínimos: dos recortes por lechuga y una fila pública."""
    lechugas = ICEBERG + BATAVIA
    recortes = pd.DataFrame(
        [{"fuente": "propio", "lechuga_id": x} for x in lechugas for _ in range(2)]
        + [{"fuente": "yssp", "lechuga_id": "yssp_img1"}]
    )
    metadata = pd.DataFrame(
        [{"fuente": "propio", "lechuga_id": x,
          "variedad": "iceberg" if x.startswith("LI") else "batavia",
          "daño_bio": "ROT_DECAY" if x in con_rot and estado else "BIO_OK"}
         for x in lechugas for estado in (0, 1)]
    )  # fmt: skip
    return recortes, metadata


def _por_variedad(prueba: list[str]) -> list[str]:
    return sorted("iceberg" if x.startswith("LI") else "batavia" for x in prueba)


def test_catorce_lechugas_k7_una_de_cada_variedad_y_como_mucho_una_con_rot():
    recortes, metadata = _tablas()

    resultado = folds.folds_del_dataset(recortes, metadata, "propio", k=7, semilla=42)

    validar_folds(resultado)
    assert resultado["k"] == 7 and resultado["semilla"] == 42
    assert resultado["lechugas_rot_decay"] == sorted(CON_ROT)
    assert resultado["avisos"] == []
    for pliegue in resultado["pliegues"]:
        assert _por_variedad(pliegue["prueba"]) == ["batavia", "iceberg"]
        assert len(set(pliegue["prueba"]) & CON_ROT) <= 1
    # Con la semilla, siempre el mismo reparto.
    assert resultado == folds.folds_del_dataset(recortes, metadata, "propio", k=7, semilla=42)


def test_avisos_del_reparto_son_error():
    """Con K=3 no se pueden separar 6 lechugas con ROT_DECAY: se para, no se escribe nada."""
    recortes, metadata = _tablas()
    with pytest.raises(ValueError, match="ROT_DECAY"):
        folds.folds_del_dataset(recortes, metadata, "propio", k=3, semilla=42)


def test_escribir_no_sobrescribe_un_reparto_distinto(tmp_path):
    recortes, metadata = _tablas()
    ruta = tmp_path / "folds" / "etapa2_v3_k7.json"
    reparto = folds.folds_del_dataset(recortes, metadata, "propio", k=7, semilla=42)

    assert folds.escribir_folds(ruta, reparto) is True
    assert json.loads(ruta.read_text(encoding="utf-8")) == reparto
    antes = ruta.read_bytes()
    assert folds.escribir_folds(ruta, reparto) is False  # el mismo: no se toca
    assert ruta.read_bytes() == antes

    otro = folds.folds_del_dataset(recortes, metadata, "propio", k=7, semilla=1)
    with pytest.raises(ValueError, match="distinto"):
        folds.escribir_folds(ruta, otro)
    assert ruta.read_bytes() == antes


def test_cli_escribe_y_comprobar_no(tmp_path, monkeypatch, capsys):
    recortes, metadata = _tablas()
    monkeypatch.setattr(folds, "leer_recortes", lambda carpeta, admitir_cv: (recortes, []))
    monkeypatch.setattr(folds, "leer_metadata", lambda ruta: metadata)
    argumentos = ["--dataset", "datos", "--k", "7", "--semilla", "42",
                  "--salida", "configs/folds/x.json", "--raiz", str(tmp_path)]  # fmt: skip

    assert folds.main([*argumentos, "--comprobar"]) == 0
    assert not (tmp_path / "configs" / "folds" / "x.json").exists()
    assert "pliegue 1" in capsys.readouterr().out

    assert folds.main(argumentos) == 0
    escrito = json.loads((tmp_path / "configs" / "folds" / "x.json").read_text(encoding="utf-8"))
    assert escrito["k"] == 7 and len(escrito["pliegues"]) == 7


def test_cli_con_avisos_devuelve_error_sin_escribir(tmp_path, monkeypatch, capsys):
    recortes, metadata = _tablas()
    monkeypatch.setattr(folds, "leer_recortes", lambda carpeta, admitir_cv: (recortes, []))
    monkeypatch.setattr(folds, "leer_metadata", lambda ruta: metadata)

    codigo = folds.main(["--dataset", "datos", "--k", "3", "--salida", "f.json",
                         "--raiz", str(tmp_path)])  # fmt: skip

    assert codigo == 1
    assert "ERROR" in capsys.readouterr().err
    assert not (tmp_path / "f.json").exists()
