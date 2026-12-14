"""Pruebas de las configs de la v3-05 (repetición de exp008, exp009 y exp012 sobre etapa2_v3).

Cada config v3 es una copia de la de v2 que SOLO cambia el dataset, los pliegues (K=7 y el
folds.json fijo del repositorio), las fotos de entrada (más tanda2) y las rutas que dependen de
ellas (la caché del revisor A y el clasificador con que se combina el revisor B). Aquí se
comprueba que cargan con su cargador y que la diferencia con la de v2 es exactamente esa: ningún
hiperparámetro, umbral ni regla cambia.
"""

import json
from pathlib import Path

import pytest

from src.config import load_config
from src.eval.comparacion_seguridad import cargar_config as cargar_comparacion
from src.eval.ok_defecto import cargar_config as cargar_ok_defecto
from src.train.etapa2.config import cargar_config_etapa2
from src.train.revisor_a.config import cargar_config_revisor_a
from src.train.revisor_b.config import cargar_config_revisor_b

RAIZ = Path(__file__).resolve().parents[2]
FOLDS_V3 = "configs/folds/etapa2_v3_k7.json"
ENTRADAS_V3 = ["data/raw/propio/piloto/piloto_jpg", "data/raw/propio/tanda1",
               "data/raw/propio/tanda2"]  # fmt: skip
DATASET_V3 = "data/processed/etapa2_v3"

# Comunes a las tres: dataset, K, folds y entradas.
COMUNES = {
    "datos.dataset": DATASET_V3,
    "validacion_cruzada.k": 7,
    "validacion_cruzada.folds_de": FOLDS_V3,
    "validacion_cruzada.entradas": ENTRADAS_V3,
}
# (v2, v3, cargador, diferencias permitidas: clave aplanada -> valor en v3)
PARES = {
    "etapa2": ("configs/train/etapa2_effb0_cv.yaml", "configs/train/etapa2_effb0_cv_v3.yaml",
               cargar_config_etapa2, dict(COMUNES)),
    "revisor_a": ("configs/train/revisor_a.yaml", "configs/train/revisor_a_v3.yaml",
                  cargar_config_revisor_a,
                  {**COMUNES,
                   "extraccion.carpeta": "data/processed/etapa2_v3/caracteristicas"}),
    "revisor_b": ("configs/train/revisor_b.yaml", "configs/train/revisor_b_v3.yaml",
                  cargar_config_revisor_b,
                  {**COMUNES, "exp008.carpeta": "runs/exp013-repeticion-v3"}),
}  # fmt: skip


def aplanar(datos, prefijo: str = "") -> dict:
    """``{"a": {"b": 1}}`` -> ``{"a.b": 1}``. Las listas quedan como valor (se comparan enteras)."""
    if not isinstance(datos, dict):
        return {prefijo: datos}
    plano = {}
    for clave, valor in datos.items():
        plano.update(aplanar(valor, f"{prefijo}.{clave}" if prefijo else str(clave)))
    return plano


def diferencias(v2: dict, v3: dict) -> dict:
    """Claves aplanadas que faltan, sobran o cambian, con su valor en v3 (None si falta)."""
    a, b = aplanar(v2), aplanar(v3)
    return {c: b.get(c) for c in sorted(set(a) | set(b)) if a.get(c, ...) != b.get(c, ...)}


@pytest.mark.parametrize("nombre", sorted(PARES))
def test_la_config_v3_carga_con_su_cargador(nombre):
    _, v3, cargar, _ = PARES[nombre]
    config = cargar(RAIZ / v3)
    assert config.validacion_cruzada.k == 7
    assert config.validacion_cruzada.folds_de == FOLDS_V3


@pytest.mark.parametrize("nombre", sorted(PARES))
def test_solo_cambian_dataset_folds_y_salidas(nombre):
    v2, v3, _, permitidas = PARES[nombre]
    cambios = diferencias(load_config(RAIZ / v2), load_config(RAIZ / v3))
    assert cambios == permitidas


@pytest.mark.parametrize("nombre", sorted(PARES))
def test_lo_cargado_tambien_coincide_salvo_esas_claves(nombre):
    # Lo mismo, pero sobre lo que entiende el código (con los valores por defecto aplicados).
    v2, v3, cargar, permitidas = PARES[nombre]
    cambios = diferencias(cargar(RAIZ / v2).a_diccionario(), cargar(RAIZ / v3).a_diccionario())
    assert set(cambios) == set(permitidas)


def test_el_k_de_las_configs_es_el_del_folds_json():
    folds = json.loads((RAIZ / FOLDS_V3).read_text(encoding="utf-8"))
    assert folds["k"] == 7 and len(folds["pliegues"]) == 7
    assert len(folds["variedad_por_lechuga"]) == 14


def test_la_cache_del_revisor_a_v3_no_es_la_de_v2():
    v2 = cargar_config_revisor_a(RAIZ / PARES["revisor_a"][0])
    v3 = cargar_config_revisor_a(RAIZ / PARES["revisor_a"][1])
    assert v2.a_diccionario()["extraccion"]["carpeta"] == "data/processed/etapa2_v2/caracteristicas"
    assert v3.a_diccionario()["extraccion"]["carpeta"].startswith(DATASET_V3 + "/")


def test_las_configs_de_v2_siguen_como_estaban():
    # Las de v2 no se tocan: siguen en etapa2_v2, K=5 y el reparto de exp008 (o la semilla).
    etapa2 = cargar_config_etapa2(RAIZ / PARES["etapa2"][0])
    assert etapa2.dataset == "data/processed/etapa2_v2"
    assert etapa2.validacion_cruzada.k == 5 and etapa2.validacion_cruzada.folds_de is None
    for nombre in ("revisor_a", "revisor_b"):
        config = PARES[nombre][2](RAIZ / PARES[nombre][0])
        assert config.validacion_cruzada.folds_de == "runs/exp008-repeticion/folds.json"


def test_ok_defecto_v3_compara_las_tres_ejecuciones():
    config = cargar_ok_defecto(RAIZ / "configs" / "eval" / "ok_defecto_v3.yaml")
    assert config.clasificadores == {"exp013": "runs/exp013-repeticion-v3",
                                     "revA-dinov2": "runs/exp014-revA-dinov2-v3"}  # fmt: skip
    assert config.revisor_b == {"revB-dinov2": "runs/exp015-revB-dinov2-v3"}
    # El revisor B v3 se combina con el clasificador que ok_defecto espera.
    revisor_b = cargar_config_revisor_b(RAIZ / PARES["revisor_b"][1])
    assert revisor_b.exp008_carpeta == config.clasificadores["exp013"]


def test_la_comparacion_v3_usa_las_mismas_carpetas():
    comparacion = cargar_comparacion(RAIZ / "configs" / "eval" / "comparacion_v3.yaml")
    ok = cargar_ok_defecto(RAIZ / "configs" / "eval" / "ok_defecto_v3.yaml")
    assert comparacion.clasificador == ok.clasificadores["exp013"]
    assert comparacion.revisor_a == ok.clasificadores["revA-dinov2"]
    assert comparacion.revisor_b == ok.revisor_b["revB-dinov2"]


# --- v4-01: config del modelo final (exp016) ---------------------------------------------

CV_V3 = "configs/train/etapa2_effb0_cv_v3.yaml"
FINAL_V3 = "configs/train/etapa2_effb0_final_v3.yaml"


def _cambios_permitidos_final(cv_v3: dict) -> dict:
    """Lo único que puede cambiar entre la config de exp013 y la del modelo final: se quita toda
    la sección validacion_cruzada (None = falta en la final) y se añade modelo_final, con la
    selección del checkpoint y la valid informativa de cada pliegue de exp013."""
    quitadas = {f"validacion_cruzada.{c}": None for c in cv_v3["validacion_cruzada"]}
    return {**quitadas, "modelo_final.seleccion": "ultimo", "modelo_final.valid_informativa":
            cv_v3["validacion_cruzada"]["valid_informativa"]}  # fmt: skip


def test_la_config_final_solo_quita_la_cv_de_la_de_exp013():
    cv_v3, final = load_config(RAIZ / CV_V3), load_config(RAIZ / FINAL_V3)
    assert diferencias(cv_v3, final) == _cambios_permitidos_final(cv_v3)


def test_lo_cargado_de_la_final_tambien_coincide_salvo_la_cv():
    # Lo mismo sobre lo que entiende el código (valores por defecto aplicados, p. ej. folds_de).
    cv_v3 = cargar_config_etapa2(RAIZ / CV_V3).a_diccionario()
    final = cargar_config_etapa2(RAIZ / FINAL_V3).a_diccionario()
    assert diferencias(cv_v3, final) == _cambios_permitidos_final(cv_v3)


def test_la_final_valida_y_elige_el_checkpoint_como_cada_pliegue_de_exp013():
    cv_v3 = cargar_config_etapa2(RAIZ / CV_V3)
    final = cargar_config_etapa2(RAIZ / FINAL_V3)
    assert final.validacion_cruzada is None
    # Cada pliegue de exp013 usa el último punto (seleccion="ultimo" en _hacer_pliegue).
    assert final.modelo_final.seleccion == "ultimo"
    assert final.modelo_final.valid_informativa == cv_v3.validacion_cruzada.valid_informativa
    assert final.reparto_propio is None and final.dataset == DATASET_V3


def test_la_config_de_exp013_no_gana_la_seccion_modelo_final():
    # Si la ganara, su huella cambiaría y exp013 ya no se podría reanudar ni comparar.
    assert "modelo_final" not in cargar_config_etapa2(RAIZ / CV_V3).a_diccionario()
