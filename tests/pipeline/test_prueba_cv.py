"""Pruebas de src/pipeline/prueba_cv.py: tomas de prueba de la validación cruzada.

Sin modelos ni fotos reales. Dos carpetas de entrada (como piloto y tanda1) con fotos sintéticas
de un solo gris; el detector y el clasificador son falsos (como en ``test_lechuga.py``). LB-001
estado 4 no tiene cenital, como en el piloto real.
"""

import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.propio import validar_reglas
from src.data.schema import GROUPS, NO_VISIBLE
from src.pipeline.config_lechuga import cargar_config_pipeline
from src.pipeline.lechuga import COLUMNAS_FOTO, COLUMNAS_TOMA, Modelo, leer_referencia
from src.pipeline.prueba_cv import (
    COLUMNAS_FOTO_CV,
    COLUMNAS_TOMA_CV,
    comprobar_tomas_prueba,
    config_para_pliegue,
    escribir_predicciones,
    leer_tomas,
    predecir_pliegue,
)
from src.pipeline.types import Detection

RAIZ_REPO = Path(__file__).resolve().parents[2]
REGLAS = validar_reglas(load_config(RAIZ_REPO / "configs" / "datasets" / "propio_tanda1.yaml"))
VISTA = {"C": "cenital", "F": "lateral_a", "G": "lateral_b", "B": "base"}

# carpeta -> fotos (sin extensión)
FOTOS = {
    "piloto": ["LB-001_0_C", "LB-001_0_F", "LB-001_0_G", "LB-001_0_B",
               "LB-001_4_F", "LB-001_4_G", "LB-001_4_B"],  # estado 4 sin cenital
    "tanda1": ["LI-003_0_C", "LI-003_0_F", "LI-003_0_G", "LI-003_0_B",
               "LI-003_48h_C", "LI-003_48h_F", "LI-003_48h_G", "LI-003_48h_B"],
}  # fmt: skip


def _ok(**cambios) -> dict:
    return {**{g: e[0] for g, e in GROUPS.items()}, **cambios}


def _escribir_jpg(ruta: Path, gris: int) -> None:
    correcto, datos = cv2.imencode(".jpg", np.full((60, 80, 3), gris, dtype=np.uint8))
    assert correcto
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(datos.tobytes())


def _fila_metadata(image_id: str) -> dict:
    lechuga, _, letra = image_id.split("_")
    etiquetas = _ok()
    if letra != "B":
        etiquetas["corte"] = NO_VISIBLE
    if letra == "B":
        etiquetas["daño_fisico"] = NO_VISIBLE
    return {"image_id": image_id, "fuente": "propio", "lechuga_id": lechuga, "vista": VISTA[letra],
            "sesion": "piloto" if lechuga == "LB-001" else "tanda1", **etiquetas}  # fmt: skip


@pytest.fixture
def raiz(tmp_path) -> Path:
    for relativa in ("configs/datasets/propio_tanda1.yaml", "configs/salida_global.yaml",
                     "configs/eval/pipeline_lechuga.yaml"):  # fmt: skip
        destino = tmp_path / relativa
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RAIZ_REPO / relativa, destino)
    gris = 30
    for carpeta, fotos in FOTOS.items():
        for image_id in fotos:
            _escribir_jpg(tmp_path / "entradas" / carpeta / f"{image_id}.jpg", gris)
            gris += 10
    filas = [_fila_metadata(i) for fotos in FOTOS.values() for i in fotos]
    (tmp_path / "data").mkdir()
    pd.DataFrame(filas).to_csv(tmp_path / "data" / "metadata.csv", index=False, encoding="utf-8")
    return tmp_path


def _entradas(raiz: Path) -> list[Path]:
    return [raiz / "entradas" / "piloto", raiz / "entradas" / "tanda1"]


# --- Lectura y comprobación previa ----------------------------------------------------------


def test_leer_tomas_junta_las_entradas_y_filtra_por_lechuga(raiz):
    tomas = leer_tomas(_entradas(raiz), REGLAS)
    assert list(tomas) == [("LB-001", "0"), ("LB-001", "4"), ("LI-003", "0"), ("LI-003", "48h")]
    carpeta, fotos = tomas[("LB-001", "4")]
    assert carpeta == raiz / "entradas" / "piloto"
    assert [f.letra for f in fotos] == ["F", "G", "B"]

    solo = leer_tomas(_entradas(raiz), REGLAS, lechugas={"LI-003"})
    assert list(solo) == [("LI-003", "0"), ("LI-003", "48h")]


def test_una_toma_en_dos_entradas_da_error(raiz):
    _escribir_jpg(raiz / "entradas" / "tanda1" / "LB-001_0_C.jpg", 200)
    with pytest.raises(ValueError, match="LB-001"):
        leer_tomas(_entradas(raiz), REGLAS)


def test_comprobacion_previa_correcta_con_toma_sin_cenital(raiz):
    resultado = comprobar_tomas_prueba(_entradas(raiz), REGLAS, raiz / "data" / "metadata.csv",
                                       ["LB-001", "LI-003"])  # fmt: skip
    assert resultado == {"tomas": 4, "fotos": 15, "por_lechuga": {"LB-001": 2, "LI-003": 2},
                         "tomas_incompletas": [{"lechuga": "LB-001", "estado": "4",
                                                "faltan": ["C"]}]}  # fmt: skip


def test_comprobacion_previa_con_foto_sin_referencia_da_error(raiz):
    _escribir_jpg(raiz / "entradas" / "tanda1" / "LI-003_72h_C.jpg", 220)
    with pytest.raises(ValueError, match="LI-003_72h_C"):
        comprobar_tomas_prueba(_entradas(raiz), REGLAS, raiz / "data" / "metadata.csv",
                               ["LB-001", "LI-003"])  # fmt: skip


def test_comprobacion_previa_con_foto_de_metadata_que_no_esta_en_las_entradas(raiz):
    (raiz / "entradas" / "tanda1" / "LI-003_48h_G.jpg").unlink()
    with pytest.raises(ValueError, match="LI-003_48h_G"):
        comprobar_tomas_prueba(_entradas(raiz), REGLAS, raiz / "data" / "metadata.csv",
                               ["LB-001", "LI-003"])  # fmt: skip


def test_comprobacion_previa_con_lechuga_sin_tomas_da_error(raiz):
    with pytest.raises(ValueError, match="LB-005"):
        comprobar_tomas_prueba(_entradas(raiz), REGLAS, raiz / "data" / "metadata.csv",
                               ["LB-001", "LB-005"])  # fmt: skip


def test_comprobacion_previa_sin_carpeta_de_entrada_da_error(raiz):
    with pytest.raises(FileNotFoundError):
        comprobar_tomas_prueba([raiz / "no_existe"], REGLAS, raiz / "data" / "metadata.csv",
                               ["LB-001"])  # fmt: skip


# --- Config del pliegue -------------------------------------------------------------------


def test_config_para_pliegue_cambia_pesos_dispositivo_y_medicion(raiz):
    original = cargar_config_pipeline(raiz / "configs" / "eval" / "pipeline_lechuga.yaml")
    config = config_para_pliegue(original, "runs/cv/pliegue_2/pesos/ultimo.pt", "cuda")

    assert config.clasificador_pesos == "runs/cv/pliegue_2/pesos/ultimo.pt"
    assert config.dispositivo == "cuda"
    assert (config.repeticiones, config.calentamiento) == (1, 0)
    assert config.fuga_recortes is None  # en CV la fuga se mira contra el train del pliegue
    for campo in ("detector_pesos", "detector_umbral", "recorte_margen", "recorte_lado_px",
                  "recorte_calidad_jpeg", "reglas_nombre", "tabla_salida"):  # fmt: skip
        assert getattr(config, campo) == getattr(original, campo)


# --- Predicción con modelos falsos --------------------------------------------------------


def _detector(imagen):
    return [Detection(box=(5, 5, 70, 50), score=0.9)]


def _clasificar(recortes):
    salidas = []
    for _ in recortes:
        etiquetas = _ok(hojas_ext="OUTER_DAMAGE_LIGHT")
        salidas.append({g: {"etiqueta": etiquetas[g],
                            "probabilidades": {e: (0.8 if e == etiquetas[g] else 0.2 / (len(v) - 1))
                                               for e in v}}
                        for g, v in GROUPS.items()})  # fmt: skip
    return salidas


def test_predecir_pliegue_solo_las_lechugas_de_prueba_y_toma_sin_cenital(raiz, tmp_path):
    config = config_para_pliegue(
        cargar_config_pipeline(raiz / "configs" / "eval" / "pipeline_lechuga.yaml"),
        "runs/x.pt", "cpu",
    )
    tabla = load_config(raiz / "configs" / "salida_global.yaml")
    tomas = leer_tomas(_entradas(raiz), REGLAS, lechugas={"LB-001"})
    fotos = [f for _, lista in tomas.values() for f in lista]
    referencia = leer_referencia(raiz / "data" / "metadata.csv", fotos, REGLAS)

    resultado = predecir_pliegue(tomas, Modelo(_detector, 0.1), Modelo(_clasificar, 0.1), config,
                                 REGLAS, tabla, referencia, pliegue=3)  # fmt: skip

    filas_toma = resultado["filas_toma"]
    assert [(f["lechuga_id"], f["estado"]) for f in filas_toma] == [("LB-001", "0"),
                                                                    ("LB-001", "4")]  # fmt: skip
    sin_cenital = filas_toma[1]
    assert sin_cenital["vistas"] == "FGB" and sin_cenital["completa"] is False
    assert sin_cenital["salida_global_ref"] is not None  # la referencia se combina igual
    assert all(f["pliegue"] == 3 for f in [*filas_toma, *resultado["filas_foto"]])
    assert len(resultado["filas_foto"]) == 7
    assert resultado["tomas_incompletas"] == [{"lechuga": "LB-001", "estado": "4",
                                               "faltan": ["C"]}]  # fmt: skip

    carpeta = tmp_path / "pliegue_3"
    escribir_predicciones(carpeta, resultado)
    leidas = pd.read_csv(carpeta / "predicciones_toma.csv", dtype=str, keep_default_na=False)
    assert list(leidas.columns) == list(COLUMNAS_TOMA_CV)
    assert list(COLUMNAS_TOMA_CV) == ["pliegue", *COLUMNAS_TOMA]
    leidas = pd.read_csv(carpeta / "predicciones_foto.csv", dtype=str, keep_default_na=False)
    assert list(leidas.columns) == list(COLUMNAS_FOTO_CV) == ["pliegue", *COLUMNAS_FOTO]
    assert not (carpeta / "mosaicos").exists()
