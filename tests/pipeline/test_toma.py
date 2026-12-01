"""Pruebas de src/pipeline/toma.py: visibilidad por vista y combinación de las vistas de una toma.

Se usa una tabla de salida global inventada (no la de configs/salida_global.yaml) para que las
pruebas de la regla no cambien cuando el tutor fije los niveles PENDIENTE.
"""

import pytest

from src.data.schema import GROUPS, NO_VISIBLE
from src.pipeline.toma import Eleccion, combinar_toma, etiquetas_visibles, rango

ORDEN = ("C", "F", "G", "B")

# La matriz de visibilidad de propio_piloto.yaml / propio_tanda1.yaml.
VISIBILIDAD = {
    "corte": frozenset({"B"}),
    "recorte": frozenset(ORDEN),
    "hojas_ext": frozenset(ORDEN),
    "color": frozenset(ORDEN),
    "daño_fisico": frozenset({"C", "F", "G"}),
    "daño_bio": frozenset(ORDEN),
}


def _tabla(**cambios) -> dict:
    """Tabla inventada: la etiqueta OK de cada grupo es ACCEPT y el resto REVIEW, salvo cambios.

    ``cambios`` es ``{etiqueta: nivel}`` (las etiquetas no se repiten entre grupos).
    """
    tabla = {}
    for grupo, etiquetas in GROUPS.items():
        tabla[grupo] = {e: ("ACCEPT" if i == 0 else "REVIEW") for i, e in enumerate(etiquetas)}
        for etiqueta in etiquetas:
            if etiqueta in cambios:
                tabla[grupo][etiqueta] = cambios[etiqueta]
    return tabla


def _ok(**cambios) -> dict[str, str]:
    """Las seis etiquetas OK, con los cambios de ``{grupo: etiqueta}``."""
    return {**{g: e[0] for g, e in GROUPS.items()}, **cambios}


def _prediccion(etiquetas: dict[str, str], probabilidad: float = 0.8) -> dict:
    """Salida de ``predecir`` para una imagen: la etiqueta elegida se lleva ``probabilidad``."""
    resultado = {}
    for grupo, etiquetas_grupo in GROUPS.items():
        resto = (1 - probabilidad) / (len(etiquetas_grupo) - 1)
        resultado[grupo] = {
            "etiqueta": etiquetas[grupo],
            "probabilidades": {
                e: (probabilidad if e == etiquetas[grupo] else resto) for e in etiquetas_grupo
            },
        }
    return resultado


# --- Visibilidad ---------------------------------------------------------------------------


def test_visibilidad_cenital_oculta_el_corte():
    visibles = etiquetas_visibles(_prediccion(_ok(corte="ROOT_REMAINS")), "C", VISIBILIDAD)
    assert visibles["corte"] == NO_VISIBLE
    assert visibles["daño_fisico"] == "PHYSICAL_OK"
    assert list(visibles) == list(GROUPS)


def test_visibilidad_base_ve_el_corte_y_no_el_dano_fisico():
    visibles = etiquetas_visibles(
        _prediccion(_ok(corte="ROOT_REMAINS", daño_fisico="TORN_LEAF")), "B", VISIBILIDAD
    )
    assert visibles["corte"] == "ROOT_REMAINS"
    assert visibles["daño_fisico"] == NO_VISIBLE
    assert visibles["recorte"] == "TRIM_OK"


def test_visibilidad_con_grupo_que_falta_en_la_prediccion_da_error():
    prediccion = _prediccion(_ok())
    del prediccion["color"]
    with pytest.raises(ValueError, match="color"):
        etiquetas_visibles(prediccion, "C", VISIBILIDAD)


# --- Rango ---------------------------------------------------------------------------------


def test_rango_pendiente_cuenta_como_review():
    tabla = _tabla(WILTING="PENDIENTE")
    assert rango("color", "WILTING", tabla) == rango("color", "YELLOW_BROWN_LIGHT", tabla)
    assert rango("color", "WILTING", tabla)[0] == 1  # posición de REVIEW


def test_rango_major_por_encima_de_light_y_ok_por_debajo():
    tabla = _tabla()
    ok = rango("hojas_ext", "OUTER_LEAVES_OK", tabla)
    leve = rango("hojas_ext", "OUTER_DAMAGE_LIGHT", tabla)
    grave = rango("hojas_ext", "OUTER_DAMAGE_MAJOR", tabla)
    assert ok == (0, 0)
    assert leve == (1, 1)
    assert grave == (1, 2)


def test_rango_de_etiqueta_sin_nivel_en_la_tabla_da_error():
    tabla = _tabla()
    del tabla["color"]["WILTING"]
    with pytest.raises(ValueError, match="WILTING"):
        rango("color", "WILTING", tabla)


# --- Combinación de las vistas -------------------------------------------------------------


def _visibles(etiquetas_por_letra: dict[str, dict]) -> dict[str, dict[str, str]]:
    return {
        letra: etiquetas_visibles(_prediccion(e), letra, VISIBILIDAD)
        for letra, e in etiquetas_por_letra.items()
    }


def test_toma_completa_sin_defectos():
    vistas = _visibles({letra: _ok() for letra in ORDEN})
    combinada = combinar_toma(vistas, ORDEN, _tabla())
    assert {g: c.etiqueta for g, c in combinada.items()} == _ok()
    assert combinada["corte"].letra == "B"  # la única vista que ve el corte
    assert combinada["recorte"].letra == "C"  # empate: la primera vista


def test_non_conforming_gana_a_review_entre_vistas():
    tabla = _tabla(ROT_DECAY="NON-CONFORMING")
    vistas = _visibles({
        "C": _ok(daño_bio="PEST_DAMAGE"),
        "F": _ok(daño_bio="ROT_DECAY"),
        "G": _ok(),
        "B": _ok(daño_bio="VISIBLE_PEST"),
    })  # fmt: skip
    combinada = combinar_toma(vistas, ORDEN, tabla)
    assert combinada["daño_bio"] == Eleccion("ROT_DECAY", None, "F")


def test_pendiente_gana_a_accept_y_empata_con_review():
    tabla = _tabla(BRUISE_CRUSH="PENDIENTE")
    vistas = _visibles({"C": _ok(), "F": _ok(daño_fisico="BRUISE_CRUSH")})
    combinada = combinar_toma(vistas, ORDEN, tabla)
    assert combinada["daño_fisico"].etiqueta == "BRUISE_CRUSH"


def test_a_igual_nivel_major_gana_a_light():
    tabla = _tabla(OUTER_DAMAGE_MAJOR="PENDIENTE")  # MAJOR PENDIENTE (=REVIEW), LIGHT REVIEW
    vistas = _visibles({
        "C": _ok(hojas_ext="OUTER_DAMAGE_LIGHT"),
        "G": _ok(hojas_ext="OUTER_DAMAGE_MAJOR"),
    })  # fmt: skip
    combinada = combinar_toma(vistas, ORDEN, tabla)
    assert combinada["hojas_ext"].etiqueta == "OUTER_DAMAGE_MAJOR"
    assert combinada["hojas_ext"].letra == "G"


def test_empate_de_rango_se_decide_por_probabilidad():
    # WILTING y YELLOW_BROWN_LIGHT: los dos REVIEW y subrango 1. Gana la más probable.
    tabla = _tabla(WILTING="PENDIENTE", YELLOW_BROWN_LIGHT="PENDIENTE")
    vistas = _visibles({"C": _ok(color="YELLOW_BROWN_LIGHT"), "F": _ok(color="WILTING")})
    probabilidades = {"C": {"color": 0.6}, "F": {"color": 0.9}}
    combinada = combinar_toma(vistas, ORDEN, tabla, probabilidades)
    assert combinada["color"] == Eleccion("WILTING", 0.9, "F")


def test_empate_total_se_decide_por_el_orden_de_las_vistas():
    tabla = _tabla()
    vistas = _visibles({"G": _ok(color="WILTING"), "C": _ok(color="YELLOW_BROWN_LIGHT")})
    probabilidades = {"C": {"color": 0.7}, "G": {"color": 0.7}}
    combinada = combinar_toma(vistas, ORDEN, tabla, probabilidades)
    assert combinada["color"] == Eleccion("YELLOW_BROWN_LIGHT", 0.7, "C")
    # Sin probabilidades (la referencia) también decide el orden de las vistas.
    assert combinar_toma(vistas, ORDEN, tabla)["color"].letra == "C"


def test_la_vista_que_no_ve_el_grupo_no_cuenta():
    # La base no ve daño_fisico: su predicción de BRUISE_CRUSH no puede ganar.
    vistas = {
        "C": etiquetas_visibles(_prediccion(_ok()), "C", VISIBILIDAD),
        "B": etiquetas_visibles(_prediccion(_ok(daño_fisico="BRUISE_CRUSH")), "B", VISIBILIDAD),
    }
    combinada = combinar_toma(vistas, ORDEN, _tabla())
    assert combinada["daño_fisico"].etiqueta == "PHYSICAL_OK"


def test_toma_incompleta_sin_base_deja_el_corte_no_visible():
    vistas = _visibles({"C": _ok(), "F": _ok(), "G": _ok()})
    combinada = combinar_toma(vistas, ORDEN, _tabla())
    assert combinada["corte"] == Eleccion(NO_VISIBLE, None, None)
    assert combinada["recorte"].etiqueta == "TRIM_OK"


def test_toma_vacia_da_error():
    with pytest.raises(ValueError, match="ninguna vista"):
        combinar_toma({}, ORDEN, _tabla())


def test_vista_que_no_esta_en_el_orden_da_error():
    with pytest.raises(ValueError, match="X"):
        combinar_toma({"X": _ok()}, ORDEN, _tabla())
