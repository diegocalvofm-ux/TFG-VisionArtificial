"""Pruebas de src/pipeline/mosaico.py: la imagen de resumen de cada toma (sin fotos reales)."""

import numpy as np
import pytest

from src.data.schema import GLOBAL_LEVELS, GROUPS, NO_VISIBLE
from src.pipeline.draw import COLORES
from src.pipeline.mosaico import COLOR_FONDO, VistaMosaico, a_ascii, crear_mosaico
from src.pipeline.toma import Eleccion

ORDEN = (("C", "cenital"), ("F", "lateral_a"), ("G", "lateral_b"), ("B", "base"))
LADO = 800


def _grupos() -> dict[str, Eleccion]:
    grupos = {g: Eleccion(e[0], 0.9, "C") for g, e in GROUPS.items()}
    grupos["corte"] = Eleccion(NO_VISIBLE, None, None)
    return grupos


def _blanca(alto=300, ancho=400) -> np.ndarray:
    return np.full((alto, ancho, 3), 255, dtype=np.uint8)


def _todas(caja=(50, 40, 350, 260)) -> dict[str, VistaMosaico]:
    return {letra: VistaMosaico(_blanca(), caja, 0.87) for letra, _ in ORDEN}


def test_tamano_y_rejilla_2x2():
    mosaico = crear_mosaico(_todas(), ORDEN, _grupos(), "REVIEW", [], "LI-003 estado 5", LADO)
    assert mosaico.shape[1] == LADO
    assert mosaico.shape[0] > LADO  # la rejilla (LADO de alto) más el panel de texto
    assert mosaico.dtype == np.uint8


@pytest.mark.parametrize("nivel", GLOBAL_LEVELS)
def test_la_banda_tiene_el_color_del_nivel(nivel):
    mosaico = crear_mosaico(_todas(), ORDEN, _grupos(), nivel, [], "t", LADO)
    esquina = mosaico[-3, 3]  # abajo a la izquierda: banda, lejos del texto centrado
    assert tuple(int(v) for v in esquina) == COLORES[GLOBAL_LEVELS.index(nivel)]


def test_nivel_invalido_da_error():
    with pytest.raises(ValueError, match="PENDIENTE"):
        crear_mosaico(_todas(), ORDEN, _grupos(), "PENDIENTE", [], "t", LADO)


def test_vista_que_falta_queda_en_gris():
    vistas = _todas()
    del vistas["B"]  # la base va abajo a la derecha
    mosaico = crear_mosaico(vistas, ORDEN, _grupos(), "REVIEW", [], "t", LADO)
    celda = LADO // 2
    abajo_derecha = mosaico[celda:LADO, celda:LADO]
    assert tuple(int(v) for v in abajo_derecha[-5, -5]) == COLOR_FONDO
    # La cenital (arriba a la izquierda) sí tiene la foto blanca.
    assert (mosaico[celda // 2, celda // 2] == 255).all()


def test_la_caja_se_dibuja_y_sin_deteccion_no():
    con = crear_mosaico(_todas(), ORDEN, _grupos(), "ACCEPT", [], "t", LADO)
    sin = crear_mosaico(_todas(caja=None), ORDEN, _grupos(), "ACCEPT", [], "t", LADO)
    celda = LADO // 2
    rojo = (con[:celda, :celda, 2] > 200) & (con[:celda, :celda, 0] < 60)
    assert rojo.any()  # la caja de RF-DETR en rojo
    # Sin detección no hay caja roja (solo el rótulo "SIN DETECCION", también en rojo, pequeño).
    rojo_sin = (sin[:celda, :celda, 2] > 200) & (sin[:celda, :celda, 0] < 60)
    assert rojo_sin.sum() < rojo.sum()


def test_texto_con_tildes_y_enes_se_pasa_a_ascii():
    assert a_ascii("daño_fisico") == "dano_fisico"
    assert a_ascii("visión ¿ñ?") == "vision ?n?"
    # Y el mosaico se dibuja sin errores con esos textos.
    crear_mosaico(_todas(), ORDEN, _grupos(), "REVIEW", ["BRUISE_CRUSH"], "LB-005 72h ñ", LADO)
