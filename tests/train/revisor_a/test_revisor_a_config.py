"""Pruebas de src/train/revisor_a/config.py: el YAML del revisor A y sus errores.

Sin torch ni scikit-learn: solo se lee y se valida el YAML.
"""

import copy
from pathlib import Path

import pytest
import yaml

from src.train.revisor_a.config import EXTRACTORES, cargar_config_revisor_a

RAIZ_REPO = Path(__file__).resolve().parents[3]
YAML_REPO = RAIZ_REPO / "configs" / "train" / "revisor_a.yaml"


def _base() -> dict:
    return yaml.safe_load(YAML_REPO.read_text(encoding="utf-8"))


def _escribir(tmp_path: Path, config: dict) -> Path:
    ruta = tmp_path / "revisor_a.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return ruta


def _con(tmp_path: Path, ruta_clave: str, valor) -> Path:
    config = _base()
    *padres, hoja = ruta_clave.split(".")
    destino = config
    for clave in padres:
        destino = destino[clave]
    destino[hoja] = valor
    return _escribir(tmp_path, config)


def _sin(tmp_path: Path, ruta_clave: str) -> Path:
    config = _base()
    *padres, hoja = ruta_clave.split(".")
    destino = config
    for clave in padres:
        destino = destino[clave]
    del destino[hoja]
    return _escribir(tmp_path, config)


def test_el_yaml_del_repositorio_es_valido_y_usa_los_pesos_de_la_v2_04():
    config = cargar_config_revisor_a(YAML_REPO)
    assert config.extractor == "dinov2_s14"
    dinov2 = config.extractores["dinov2_s14"]
    assert dinov2.timm == "vit_small_patch14_dinov2.lvd142m" and dinov2.resolucion is None
    assert dinov2.licencia == "apache-2.0" and dinov2.parche == 14
    assert dinov2.lado == 518  # resolucion null = la del modelo
    siglip = config.extractores["siglip2_b16"]
    assert siglip.timm == "vit_base_patch16_siglip_224.v2_webli" and siglip.parche == 16
    assert siglip.lado == 224
    assert config.clasificador.pesos_clase == "inv_raiz"  # los de exp008, no "balanced"
    assert config.clasificador.tipo == "logistica"
    assert config.sobremuestreo_propio == 5 and config.fuente_propia == "propio"
    assert config.validacion_cruzada.folds_de == "runs/exp008-repeticion/folds.json"
    assert config.validacion_cruzada.pipeline == "configs/eval/pipeline_lechuga.yaml"


def test_a_diccionario_tiene_la_forma_del_yaml():
    config = cargar_config_revisor_a(YAML_REPO)
    assert config.a_diccionario() == _base()


def test_elegir_extractor_por_nombre_y_error_si_no_existe():
    config = cargar_config_revisor_a(YAML_REPO)
    assert config.elegir_extractor(None).nombre == "dinov2_s14"
    assert config.elegir_extractor("siglip2_b16").timm == "vit_base_patch16_siglip_224.v2_webli"
    with pytest.raises(ValueError, match="dinov2_s14, siglip2_b16"):
        config.elegir_extractor("clip")


@pytest.mark.parametrize(("clave", "valor", "mensaje"), [
    ("extractores.dinov2_s14.timm", "vit_large_patch14_dinov2.lvd142m", "licencia"),
    ("extractores.dinov2_s14.resolucion", 500, "múltiplo de 14"),
    ("extractores.siglip2_b16.resolucion", 0, "extractores.siglip2_b16.resolucion"),
    ("extractor", "clip", "extractor"),
    ("clasificador.tipo", "svm", "clasificador.tipo"),
    ("clasificador.pesos_clase", "raiz", "clasificador.pesos_clase"),
    ("clasificador.logistica.C", 0, "clasificador.logistica.C"),
    ("clasificador.logistica.C", -1.0, "clasificador.logistica.C"),
    ("clasificador.knn.k_vecinos", 0, "clasificador.knn.k_vecinos"),
    ("clasificador.knn.pesos", "inversos", "clasificador.knn.pesos"),
    ("clasificador.estandarizar", "si", "clasificador.estandarizar"),
    ("extraccion.batch_size", 0, "extraccion.batch_size"),
    ("extraccion.dispositivo", "tpu", "extraccion.dispositivo"),
    ("datos.sobremuestreo_propio", 0, "datos.sobremuestreo_propio"),
    ("datos.dataset", "C:/datos/etapa2_v2", "datos.dataset"),
    ("extraccion.carpeta", "/home/x/caract", "extraccion.carpeta"),
    ("validacion_cruzada.k", 1, "validacion_cruzada.k"),
    ("validacion_cruzada.folds_de", "D:/runs/folds.json", "validacion_cruzada.folds_de"),
    ("validacion_cruzada.entradas", [], "validacion_cruzada.entradas"),
    ("smoke.recortes_publicos", 0, "smoke.recortes_publicos"),
])  # fmt: skip
def test_un_valor_no_valido_da_un_error_que_nombra_la_clave(tmp_path, clave, valor, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        cargar_config_revisor_a(_con(tmp_path, clave, valor))


@pytest.mark.parametrize("clave", [
    "extractores", "extractor", "extraccion.carpeta", "clasificador.pesos_clase",
    "clasificador.logistica.max_iter", "clasificador.knn", "semilla", "datos.fuente_propia",
    "salida", "smoke.recortes_publicos", "validacion_cruzada.folds_de",
    "extractores.dinov2_s14.resolucion",
])  # fmt: skip
def test_falta_una_clave_da_un_error_que_la_nombra(tmp_path, clave):
    with pytest.raises(ValueError, match=clave.split(".")[-1]):
        cargar_config_revisor_a(_sin(tmp_path, clave))


def test_una_clave_de_mas_da_error(tmp_path):
    config = _base()
    config["clasificador"]["logistica"]["class_weight"] = "balanced"
    with pytest.raises(ValueError, match="clasificador.logistica.class_weight"):
        cargar_config_revisor_a(_escribir(tmp_path, config))
    config = _base()
    config["aumentos"] = {}
    with pytest.raises(ValueError, match="aumentos"):
        cargar_config_revisor_a(_escribir(tmp_path, config))


def test_folds_de_puede_ser_null_y_la_resolucion_un_multiplo_del_parche(tmp_path):
    config = _base()
    config["validacion_cruzada"]["folds_de"] = None
    config["extractores"]["dinov2_s14"]["resolucion"] = 224
    cargada = cargar_config_revisor_a(_escribir(tmp_path, config))
    assert cargada.validacion_cruzada.folds_de is None
    assert cargada.extractores["dinov2_s14"].resolucion == 224


def test_extractores_vacio_da_error(tmp_path):
    config = _base()
    config["extractores"] = {}
    with pytest.raises(ValueError, match="extractores"):
        cargar_config_revisor_a(_escribir(tmp_path, config))


def test_cada_extractor_admitido_tiene_licencia_y_parche():
    for nombre, datos in EXTRACTORES.items():
        assert datos["licencia"] and datos["parche"] > 0, nombre


def test_la_config_no_se_modifica_al_cargar(tmp_path):
    base = _base()
    copia = copy.deepcopy(base)
    cargar_config_revisor_a(_escribir(tmp_path, base))
    assert base == copia
