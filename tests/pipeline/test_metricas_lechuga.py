"""Pruebas de src/pipeline/metricas_lechuga.py: métricas por grupo y de la salida global."""

import pytest

from src.data.schema import GLOBAL_LEVELS, GROUPS, NO_VISIBLE
from src.pipeline.metricas_lechuga import metricas_global, metricas_grupo, metricas_grupos

CORTE = GROUPS["corte"]  # CUT_OK, STEM_TOO_LONG, UNCLEAN_CUT, ROOT_REMAINS


def test_aciertos_y_fallos_con_exactitud_equilibrada():
    referencia = ["CUT_OK", "CUT_OK", "CUT_OK", "ROOT_REMAINS"]
    prediccion = ["CUT_OK", "CUT_OK", "ROOT_REMAINS", "ROOT_REMAINS"]
    m = metricas_grupo(referencia, prediccion, CORTE)
    assert m["n"] == 4
    # recall CUT_OK = 2/3, recall ROOT_REMAINS = 1/1 -> media 5/6
    assert m["exactitud_equilibrada"] == pytest.approx(5 / 6)
    assert m["etiquetas"] == [*CORTE, NO_VISIBLE]
    assert m["soporte"] == {"CUT_OK": 3, "STEM_TOO_LONG": 0, "UNCLEAN_CUT": 0, "ROOT_REMAINS": 1}
    assert m["matriz"][0] == [2, 0, 0, 1, 0]
    assert m["matriz"][3] == [0, 0, 0, 1, 0]


def test_referencia_no_visible_no_cuenta():
    referencia = [NO_VISIBLE, "CUT_OK", NO_VISIBLE]
    prediccion = ["ROOT_REMAINS", "CUT_OK", NO_VISIBLE]
    m = metricas_grupo(referencia, prediccion, CORTE)
    assert m["n"] == 1
    assert m["exactitud_equilibrada"] == 1.0
    assert sum(map(sum, m["matriz"])) == 1


def test_no_visible_predicho_donde_la_referencia_ve_es_un_error():
    m = metricas_grupo(["CUT_OK", "CUT_OK"], ["CUT_OK", NO_VISIBLE], CORTE)
    assert m["n"] == 2
    assert m["exactitud_equilibrada"] == 0.5
    assert m["matriz"][0] == [1, 0, 0, 0, 1]  # la última columna es NO_VISIBLE
    assert m["matriz"][4] == [0, 0, 0, 0, 0]  # la fila NO_VISIBLE queda vacía


def test_sin_filas_visibles_la_exactitud_es_none():
    m = metricas_grupo([NO_VISIBLE], ["CUT_OK"], CORTE)
    assert m["n"] == 0
    assert m["exactitud_equilibrada"] is None


def test_referencia_vacia_tampoco_cuenta():
    m = metricas_grupo(["", None, "CUT_OK"], ["CUT_OK", "CUT_OK", "CUT_OK"], CORTE)
    assert m["n"] == 1


def test_etiqueta_que_no_es_del_grupo_da_error():
    with pytest.raises(ValueError, match="TRIM_OK"):
        metricas_grupo(["CUT_OK"], ["TRIM_OK"], CORTE)
    with pytest.raises(ValueError, match="longitud"):
        metricas_grupo(["CUT_OK"], [], CORTE)


def test_metricas_de_los_seis_grupos():
    ok = {g: e[0] for g, e in GROUPS.items()}
    referencias = [ok, {**ok, "corte": NO_VISIBLE}]
    predicciones = [ok, {**ok, "corte": "ROOT_REMAINS"}]
    grupos = metricas_grupos(referencias, predicciones)
    assert list(grupos) == list(GROUPS)
    assert grupos["corte"]["n"] == 1
    assert grupos["recorte"]["n"] == 2
    assert grupos["recorte"]["exactitud_equilibrada"] == 1.0


def test_salida_global_matriz_3x3():
    referencia = ["ACCEPT", "REVIEW", "REVIEW", "NON-CONFORMING"]
    prediccion = ["REVIEW", "REVIEW", "REVIEW", "NON-CONFORMING"]
    m = metricas_global(referencia, prediccion)
    assert m["etiquetas"] == list(GLOBAL_LEVELS)
    assert m["matriz"] == [[0, 1, 0], [0, 2, 0], [0, 0, 1]]
    assert m["n"] == 4
    assert m["exactitud_equilibrada"] == pytest.approx(2 / 3)
    assert m["soporte"] == {"ACCEPT": 1, "REVIEW": 2, "NON-CONFORMING": 1}


def test_salida_global_vacia_y_nivel_invalido():
    assert metricas_global([], [])["exactitud_equilibrada"] is None
    with pytest.raises(ValueError, match="PENDIENTE"):
        metricas_global(["REVIEW"], ["PENDIENTE"])
