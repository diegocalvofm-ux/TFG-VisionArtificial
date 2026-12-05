"""Pruebas del umbral dejando una lechuga fuera (src/train/revisor_b/umbral.py)."""

import numpy as np
import pytest

from src.train.revisor_b.patchcore import OpcionesPatchCore, construir_banco
from src.train.revisor_b.umbral import umbral_dejando_una_fuera

OPCIONES = OpcionesPatchCore(vecindario=3, proporcion=1.0, dim_proyeccion=None, semilla=0, lote=8)


def _mapas(valores: list[float]) -> np.ndarray:
    """Una foto por valor: 1 x 1 parche de dimensión 1 con ese valor."""
    return np.array(valores, dtype=np.float32).reshape(-1, 1, 1, 1)


class _Espia:
    """Sustituye a ``construir_banco`` y apunta con qué lechugas se construye cada banco."""

    def __init__(self):
        self.llamadas: list[tuple[str, ...]] = []

    def __call__(self, mapas, lechugas, opciones):
        self.llamadas.append(tuple(sorted(set(lechugas))))
        return construir_banco(mapas, lechugas, opciones)


def test_cada_banco_se_hace_sin_la_lechuga_que_se_deja_fuera():
    lechugas = ["A", "A", "B", "B", "C"]
    espia = _Espia()
    resultado = umbral_dejando_una_fuera(_mapas([0, 1, 10, 11, 20]), lechugas, ["0"] * 5,
                                         OPCIONES, 50, construir=espia)  # fmt: skip
    assert espia.llamadas == [("B", "C"), ("A", "C"), ("A", "B")]
    assert resultado["modo"] == "lechuga" and resultado["avisos"] == []
    # A (0, 1) frente a {10, 11, 20}: 10 y 9; B (10, 11) frente a {0, 1, 20}: 9 y 9;
    # C (20) frente a {0, 1, 10, 11}: 9.
    assert resultado["puntuaciones"] == {"A": pytest.approx([10, 9]), "B": pytest.approx([9, 9]),
                                         "C": pytest.approx([9])}  # fmt: skip
    assert resultado["umbral"] == pytest.approx(9.0)  # percentil 50 de [10, 9, 9, 9, 9]
    assert resultado["n_puntuaciones"] == 5 and resultado["lechugas"] == ["A", "B", "C"]


def test_el_percentil_sale_de_las_puntuaciones_dejando_fuera():
    resultado = umbral_dejando_una_fuera(_mapas([0, 4]), ["A", "B"], ["0", "0"], OPCIONES, 95)
    assert resultado["umbral"] == pytest.approx(4.0)  # las dos puntúan 4
    resultado = umbral_dejando_una_fuera(_mapas([0, 1, 3]), ["A", "B", "C"], ["0"] * 3, OPCIONES,
                                         100 - 1e-9)  # fmt: skip
    assert resultado["umbral"] == pytest.approx(2.0, abs=1e-6)  # máximo de [1, 1, 2]


def test_una_sola_lechuga_deja_fuera_una_toma_cada_vez_y_avisa():
    espia = _Espia()
    resultado = umbral_dejando_una_fuera(_mapas([0, 1, 5]), ["A", "A", "A"], ["0", "0", "4"],
                                         OPCIONES, 50, construir=espia,
                                         contexto="pliegue 2, batavia")  # fmt: skip
    assert resultado["modo"] == "toma"
    assert any("una sola lechuga sana" in a and "pliegue 2, batavia" in a
               for a in resultado["avisos"])  # fmt: skip
    assert set(resultado["puntuaciones"]) == {"A estado 0", "A estado 4"}
    assert resultado["puntuaciones"]["A estado 4"] == pytest.approx([4.0])


def test_una_sola_toma_o_ninguna_foto_da_error():
    with pytest.raises(ValueError, match="una sola lechuga sana y una sola toma"):
        umbral_dejando_una_fuera(_mapas([0, 1]), ["A", "A"], ["0", "0"], OPCIONES, 95,
                                 contexto="pliegue 1, iceberg")  # fmt: skip
    with pytest.raises(ValueError, match="ninguna foto sana"):
        umbral_dejando_una_fuera(_mapas([]), [], [], OPCIONES, 95, contexto="pliegue 1, iceberg")


def test_longitudes_que_no_casan():
    with pytest.raises(ValueError, match="lechuga"):
        umbral_dejando_una_fuera(_mapas([0, 1]), ["A"], ["0", "0"], OPCIONES, 95)
