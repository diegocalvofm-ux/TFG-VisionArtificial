"""Pruebas de la configuración del revisor B (src/train/revisor_b/config.py)."""

import copy
from pathlib import Path

import pytest
import yaml

from src.train.revisor_b.config import EXTRACTORES_B, cargar_config_revisor_b

RAIZ_REPO = Path(__file__).resolve().parents[3]
YAML_REPO = RAIZ_REPO / "configs" / "train" / "revisor_b.yaml"


def _base() -> dict:
    return yaml.safe_load(YAML_REPO.read_text(encoding="utf-8"))


def _escribir(tmp_path: Path, config: dict) -> Path:
    ruta = tmp_path / "revisor_b.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return ruta


def _con(tmp_path: Path, clave: str, valor) -> Path:
    config = _base()
    *padres, hoja = clave.split(".")
    destino = config
    for nombre in padres:
        destino = destino[nombre]
    destino[hoja] = valor
    return _escribir(tmp_path, config)


def test_el_yaml_del_repositorio_es_valido():
    config = cargar_config_revisor_b(YAML_REPO)
    wrn = config.elegir_extractor(None)
    assert wrn.nombre == "wrn50" and wrn.timm == "wide_resnet50_2.tv_in1k"
    assert wrn.licencia == "bsd-3-clause" and wrn.interpolacion == "bilinear"
    assert wrn.capas == (2, 3) and wrn.lado == 224 and wrn.tipo == "cnn"
    dino = config.elegir_extractor("dinov2_s14")
    assert dino.tipo == "vit" and dino.capas == (11,) and dino.licencia == "apache-2.0"
    assert config.patchcore.vecindario == 3 and config.patchcore.proporcion == 0.10
    assert config.patchcore.dim_proyeccion == 128 and config.patchcore.semilla == 42
    assert config.percentil == 95 and config.sigma == 4 and config.fotos_mosaico == 12
    assert config.exp008_carpeta == "runs/exp008-repeticion"
    assert config.validacion_cruzada.folds_de == "runs/exp008-repeticion/folds.json"


def test_a_diccionario_tiene_la_forma_del_yaml():
    config = cargar_config_revisor_b(YAML_REPO)
    assert config.a_diccionario() == _base()


def test_licencias_de_la_tabla():
    # Leídas del pretrained_cfg de timm 1.0.30 (no supuestas).
    assert EXTRACTORES_B["wide_resnet50_2.tv_in1k"]["licencia"] == "bsd-3-clause"
    assert EXTRACTORES_B["wide_resnet50_2.racm_in1k"]["licencia"] == "apache-2.0"
    assert EXTRACTORES_B["vit_small_patch14_dinov2.lvd142m"]["licencia"] == "apache-2.0"


@pytest.mark.parametrize(
    ("clave", "valor", "mensaje"),
    [
        ("extractores.wrn50.timm", "resnet18", "extractores.wrn50.timm"),
        ("extractores.wrn50.capas", [2, 5], "extractores.wrn50.capas"),
        ("extractores.wrn50.capas", [], "extractores.wrn50.capas"),
        ("extractores.wrn50.capas", [3, 2], "extractores.wrn50.capas"),
        ("extractores.wrn50.lado", 200, "múltiplo de 16"),
        ("extractores.dinov2_s14.lado", 224 + 7, "múltiplo de 14"),
        ("extractor", "clip", "extractor"),
        ("patchcore.vecindario", 2, "patchcore.vecindario"),
        ("patchcore.coreset_proporcion", 0, "patchcore.coreset_proporcion"),
        ("patchcore.coreset_proporcion", 1.5, "patchcore.coreset_proporcion"),
        ("patchcore.coreset_dim_proyeccion", 0, "patchcore.coreset_dim_proyeccion"),
        ("umbral.percentil", 100, "umbral.percentil"),
        ("umbral.percentil", 0, "umbral.percentil"),
        ("mapas.sigma", -1, "mapas.sigma"),
        ("mapas.fotos_mosaico", 0, "mapas.fotos_mosaico"),
        ("extraccion.dispositivo", "tpu", "extraccion.dispositivo"),
        ("exp008.carpeta", "C:/runs/exp008", "exp008.carpeta"),
        ("datos.dataset", "/content/data", "datos.dataset"),
    ],
)
def test_valores_no_validos_dan_error_que_nombra_la_clave(tmp_path, clave, valor, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        cargar_config_revisor_b(_con(tmp_path, clave, valor))


def test_falta_o_sobra_una_clave(tmp_path):
    config = _base()
    del config["umbral"]["percentil"]
    with pytest.raises(ValueError, match="falta 'umbral.percentil'"):
        cargar_config_revisor_b(_escribir(tmp_path, config))
    config = _base()
    config["patchcore"]["proporcion"] = 0.1  # errata
    with pytest.raises(ValueError, match="patchcore.proporcion"):
        cargar_config_revisor_b(_escribir(tmp_path, config))
    config = copy.deepcopy(_base())
    config["anomalib"] = True
    with pytest.raises(ValueError, match="configuración.anomalib"):
        cargar_config_revisor_b(_escribir(tmp_path, config))


def test_dim_proyeccion_null_vale(tmp_path):
    config = cargar_config_revisor_b(_con(tmp_path, "patchcore.coreset_dim_proyeccion", None))
    assert config.patchcore.dim_proyeccion is None


def test_extractor_pedido_que_no_existe(tmp_path):
    config = cargar_config_revisor_b(YAML_REPO)
    with pytest.raises(ValueError, match="clip"):
        config.elegir_extractor("clip")
