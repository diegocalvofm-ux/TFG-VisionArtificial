"""Pruebas de las métricas de detección del revisor B (src/train/revisor_b/metricas.py)."""

import pandas as pd
import pytest

from src.train.revisor_b.metricas import auroc, deteccion, evaluar_deteccion, techo_regla


def test_auroc_con_un_caso_a_mano():
    # Positivos {0,35; 0,8} frente a negativos {0,1; 0,4}: ganan 3 de 4 parejas.
    assert auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert auroc([False, True], [0.2, 0.9]) == 1.0
    assert auroc([0, 1], [0.5, 0.5]) == 0.5  # empate = medio acierto
    assert auroc([1, 1], [0.1, 0.2]) is None  # sin negativos no se define
    assert auroc([], []) is None


def test_deteccion_matriz_sensibilidad_y_especificidad():
    resultado = deteccion([1, 1, 1, 0, 0], [2.0, 1.5, 0.5, 1.2, 0.3], [1, 1, 0, 1, 0])
    assert resultado["matriz"] == {"vp": 2, "fn": 1, "fp": 1, "vn": 1}
    assert resultado["n"] == 5 and resultado["positivos"] == 3 and resultado["negativos"] == 2
    assert resultado["sensibilidad"] == pytest.approx(2 / 3)
    assert resultado["especificidad"] == pytest.approx(0.5)
    assert resultado["auroc"] == pytest.approx(5 / 6)
    vacio = deteccion([0], [0.1], [0])
    assert vacio["sensibilidad"] is None and vacio["auroc"] is None


def test_evaluar_deteccion_por_tipo_y_por_defecto():
    filas = pd.DataFrame({
        "defecto_ref": [1, 1, 0, 0, 1, None],
        "defectos_ref": ["ROT_DECAY", "color;hojas_ext", "", "", "daño_fisico", ""],
        "normalizada": [1.5, 0.8, 0.5, 1.1, 2.0, 3.0],
        "puntuacion": [3.0, 1.6, 1.0, 2.2, 4.0, 6.0],
        "anomala": [1, 0, 0, 1, 1, 1],
        "tipo": ["iceberg", "iceberg", "iceberg", "batavia", "batavia", "batavia"],
        "pliegue": [1, 1, 1, 2, 2, 2],
    })  # fmt: skip
    resultado = evaluar_deteccion(filas)
    assert resultado["sin_referencia"] == 1
    assert resultado["total"]["n"] == 5 and resultado["total"]["matriz"]["vp"] == 2
    assert resultado["por_tipo"]["iceberg"]["n"] == 3
    por_defecto = resultado["por_defecto"]
    assert set(por_defecto) == {"ROT_DECAY", "color", "hojas_ext", "daño_fisico"}
    # color: su positivo (0,8, no anómala) frente a las 2 sanas.
    assert por_defecto["color"]["positivos"] == 1 and por_defecto["color"]["negativos"] == 2
    assert por_defecto["color"]["sensibilidad"] == 0.0
    assert por_defecto["ROT_DECAY"]["sensibilidad"] == 1.0
    # AUROC por pliegue con la puntuación cruda: el pliegue 1 tiene 2 positivos y 1 negativo.
    assert resultado["auroc_por_pliegue"]["1"] == pytest.approx(1.0)
    assert resultado["auroc_por_pliegue"]["2"] == pytest.approx(1.0)


def test_techo_de_la_regla():
    tomas = pd.DataFrame({
        "salida_exp008": ["ACCEPT", "ACCEPT", "ACCEPT", "REVIEW", "ACCEPT"],
        "salida_combinada": ["REVIEW", "ACCEPT", "REVIEW", "REVIEW", "ACCEPT"],
        "salida_global_ref": ["NON-CONFORMING", "REVIEW", "ACCEPT", "REVIEW", ""],
    })  # fmt: skip
    assert techo_regla(tomas) == {
        "tomas": 4, "accept_exp008": 3, "accept_ref_peor": 2, "accept_ref_accept": 1,
        "cambiadas": 2, "cambiadas_ref_peor": 1, "cambiadas_ref_accept": 1,
    }  # fmt: skip
