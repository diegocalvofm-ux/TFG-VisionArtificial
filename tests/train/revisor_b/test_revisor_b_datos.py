"""Pruebas de la selección de fotos sanas y de la combinación (src/train/revisor_b/datos.py)."""

import itertools

import pandas as pd
import pytest

from src.data.schema import GLOBAL_LEVELS, GROUPS, NO_VISIBLE
from src.train.revisor_b.datos import (
    ETIQUETA_OK,
    GRUPOS_ASPECTO,
    combinar_salida,
    defectos_aspecto,
    estado_de,
    fotos_sanas,
)


def _fila(recorte_id, lechuga="LI-001", vista="cenital", fuente="propio", **cambios) -> dict:
    etiquetas = {g: e[0] for g, e in GROUPS.items()}
    etiquetas.update(cambios)
    return {"recorte_id": recorte_id, "fuente": fuente, "lechuga_id": lechuga, "vista": vista,
            "imagen_origen": f"{lechuga}_0_C.jpg", **etiquetas}  # fmt: skip


def test_etiquetas_ok_salen_de_schema():
    assert GRUPOS_ASPECTO == ("hojas_ext", "color", "daño_fisico", "daño_bio")
    assert ETIQUETA_OK == {"corte": "CUT_OK", "recorte": "TRIM_OK",
                           "hojas_ext": "OUTER_LEAVES_OK", "color": "COLOR_FRESH_OK",
                           "daño_fisico": "PHYSICAL_OK", "daño_bio": "BIO_OK"}  # fmt: skip
    assert all(GROUPS[g][0] == ETIQUETA_OK[g] for g in GROUPS)


def test_fotos_sanas_quita_la_base_los_defectos_de_aspecto_y_las_publicas():
    tabla = pd.DataFrame([
        _fila("r1"),                                           # sana
        _fila("r2", vista="lateral_a", daño_fisico=NO_VISIBLE),  # NO_VISIBLE cuenta como OK
        _fila("r3", vista="lateral_b", corte="ROOT_REMAINS", recorte="UNDER_TRIMMED"),  # no cuentan
        _fila("r4", vista="base"),                             # vista B: fuera
        _fila("r5", hojas_ext="OUTER_DAMAGE_LIGHT"),
        _fila("r6", color="WILTING"),
        _fila("r7", daño_fisico="TORN_LEAF"),
        _fila("r8", daño_bio="ROT_DECAY"),
        _fila("r9", fuente="yssp"),
    ])  # fmt: skip
    assert list(fotos_sanas(tabla, "propio")["recorte_id"]) == ["r1", "r2", "r3"]


def test_defectos_de_aspecto_separa_rot_decay():
    ok = {g: e[0] for g, e in GROUPS.items()}
    assert defectos_aspecto(ok) == []
    assert defectos_aspecto({**ok, "color": NO_VISIBLE, "corte": "UNCLEAN_CUT"}) == []
    assert defectos_aspecto({**ok, "daño_bio": "ROT_DECAY", "color": "YELLOW_BROWN_MAJOR"}) == [
        "color", "ROT_DECAY"]  # fmt: skip
    assert defectos_aspecto({**ok, "daño_bio": "VISIBLE_PEST"}) == ["daño_bio_otro"]
    assert defectos_aspecto({**ok, "hojas_ext": None}) is None  # sin referencia
    assert defectos_aspecto({**ok, "hojas_ext": ""}) is None


def test_estado_de_lee_el_nombre_de_la_foto():
    assert estado_de("LB-001_48h_C.jpg") == "48h"
    assert estado_de("LI-003_0_G.jpg") == "0"
    with pytest.raises(ValueError, match="nombre"):
        estado_de("foto.jpg")


def test_la_combinacion_solo_sube_accept_a_review():
    assert combinar_salida("ACCEPT", True) == "REVIEW"
    assert combinar_salida("ACCEPT", False) == "ACCEPT"
    assert combinar_salida("REVIEW", True) == "REVIEW"
    assert combinar_salida("NON-CONFORMING", True) == "NON-CONFORMING"
    assert combinar_salida("NON-CONFORMING", False) == "NON-CONFORMING"


def test_la_combinacion_nunca_baja_la_gravedad():
    orden = {nivel: i for i, nivel in enumerate(GLOBAL_LEVELS)}
    for salida, anomala in itertools.product(GLOBAL_LEVELS, (False, True)):
        assert orden[combinar_salida(salida, anomala)] >= orden[salida]
    with pytest.raises(ValueError, match="salida global"):
        combinar_salida("OK", True)
