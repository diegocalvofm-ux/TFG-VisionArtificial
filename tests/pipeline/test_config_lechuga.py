"""Pruebas de src/pipeline/config_lechuga.py y del YAML real del pipeline por lechuga."""

import copy
from pathlib import Path

import pytest
import yaml

from src.config import load_config
from src.pipeline.config_lechuga import cargar_config_pipeline

RAIZ = Path(__file__).resolve().parents[2]
YAML_REAL = RAIZ / "configs" / "eval" / "pipeline_lechuga.yaml"
YAML_DATASET = RAIZ / "configs" / "datasets" / "etapa2_v1.yaml"


def _escribir(tmp_path: Path, config: dict) -> Path:
    ruta = tmp_path / "pipeline.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return ruta


def _cruda() -> dict:
    return copy.deepcopy(load_config(YAML_REAL))


def test_el_yaml_real_carga():
    config = cargar_config_pipeline(YAML_REAL)
    assert config.dispositivo == "cpu"
    assert config.clasificador_pesos == "runs/exp004-etapa2-effb0/pesos/mejor.pt"
    assert config.reglas_nombre == "configs/datasets/propio_tanda1.yaml"
    assert (RAIZ / config.reglas_nombre).is_file()
    assert (RAIZ / config.tabla_salida).is_file()


@pytest.mark.parametrize("version", ["etapa2_v1.yaml", "etapa2_v2.yaml", "etapa2_v3.yaml"])
def test_detector_y_recorte_coinciden_con_el_dataset_de_la_etapa2(version):
    # El recorte del pipeline tiene que ser el mismo con el que se entrenó el clasificador: el de
    # exp004 (v1) y el de la validación cruzada (v2), que usa este YAML para predecir las propias.
    config = cargar_config_pipeline(YAML_REAL)
    dataset = load_config(YAML_DATASET.with_name(version))
    detector = dataset["fuentes"]["propio"]["detector"]
    assert config.detector_pesos == detector["pesos"]
    assert config.detector_umbral == detector["umbral"]
    assert config.recorte_margen == dataset["recorte"]["margen"]
    assert config.recorte_lado_px == dataset["recorte"]["lado_px"]
    assert config.recorte_calidad_jpeg == dataset["recorte"]["calidad_jpeg"]
    if version == "etapa2_v1.yaml":  # la fuga contra recortes.csv es solo de exp004/exp005
        assert config.fuga_recortes == f"{dataset['salida']}/recortes.csv"


def test_a_diccionario_tiene_la_forma_del_yaml(tmp_path):
    config = cargar_config_pipeline(YAML_REAL)
    assert config.a_diccionario() == _cruda()
    assert cargar_config_pipeline(_escribir(tmp_path, config.a_diccionario())) == config


def test_nulos_permitidos(tmp_path):
    cruda = _cruda()
    cruda["referencia"] = None
    cruda["fuga"]["recortes"] = None
    cruda["recorte"]["calidad_jpeg"] = None
    config = cargar_config_pipeline(_escribir(tmp_path, cruda))
    assert config.referencia is None
    assert config.fuga_recortes is None
    assert config.recorte_calidad_jpeg is None


@pytest.mark.parametrize(
    ("cambio", "mensaje"),
    [
        (lambda c: c.update(extra=1), "desconocidas: extra"),
        (lambda c: c["detector"].update(umbarl=0.5), "detector: claves desconocidas"),
        (lambda c: c.pop("tabla_salida"), "faltan las claves: tabla_salida"),
        (lambda c: c["recorte"].pop("margen"), "recorte: faltan"),
        (lambda c: c.update(dispositivo="auto"), "dispositivo"),
        (lambda c: c["detector"].update(umbral=1.5), "detector.umbral"),
        (lambda c: c["recorte"].update(margen=-0.1), "recorte.margen"),
        (lambda c: c["recorte"].update(lado_px=8), "recorte.lado_px"),
        (lambda c: c["recorte"].update(calidad_jpeg=101), "recorte.calidad_jpeg"),
        (lambda c: c["recorte"].update(calidad_jpeg=95.5), "recorte.calidad_jpeg"),
        (lambda c: c["medicion"].update(repeticiones=0), "medicion.repeticiones"),
        (lambda c: c["medicion"].update(calentamiento=True), "medicion.calentamiento"),
        (lambda c: c["clasificador"].update(pesos="C:/pesos/mejor.pt"), "clasificador.pesos"),
        (lambda c: c.update(referencia="/home/x/metadata.csv"), "referencia"),
        (lambda c: c["fuga"].update(fuente=""), "fuga.fuente"),
        (lambda c: c.update(salida="runs"), "salida: debe ser un diccionario"),
    ],
)
def test_valores_invalidos_dan_error_con_la_clave(tmp_path, cambio, mensaje):
    cruda = _cruda()
    cambio(cruda)
    with pytest.raises(ValueError, match=mensaje):
        cargar_config_pipeline(_escribir(tmp_path, cruda))
