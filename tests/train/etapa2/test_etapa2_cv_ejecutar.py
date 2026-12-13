"""Pruebas de la validación cruzada por lechuga de principio a fin (src/train/etapa2/cv_ejecutar).

Se entrena de verdad (1 o 2 épocas, imágenes de 32 px) con el extractor diminuto del conftest y un
dataset sintético con 4 lechugas propias (2 iceberg y 2 batavia) en la partición ``cv``. Las fotos
de prueba son JPEG sintéticos de un solo gris en dos carpetas de entrada (como piloto y tanda1) y
el detector y el clasificador del pipeline son falsos: nada usa pesos ni fotos reales.
"""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")

from src.data.schema import GROUPS, NO_VISIBLE  # noqa: E402
from src.experimentos.privacidad import contiene_ruta_absoluta  # noqa: E402
from src.pipeline.lechuga import Modelo  # noqa: E402
from src.pipeline.types import Detection  # noqa: E402
from src.train.etapa2 import entrenar  # noqa: E402
from src.train.etapa2.config import cargar_config_etapa2  # noqa: E402
from src.train.etapa2.cv import MARCADOR, pliegue_hecho  # noqa: E402
from src.train.etapa2.cv_ejecutar import datos_de_pliegue, ejecutar_cv  # noqa: E402
from src.train.etapa2.datos import leer_recortes  # noqa: E402
from src.train.etapa2.entrenar import entrenar_en_carpeta, preparar_datos  # noqa: E402

RAIZ_REPO = Path(__file__).resolve().parents[3]
ENTORNO = {"python": "3.12.10", "torch": "2.14.1", "gpu": None, "plataforma": "local",
           "commit": "abc1234", "dirty": False, "timm": "1.0.30"}  # fmt: skip
LECHUGAS = {"LI-001": "iceberg", "LI-002": "iceberg", "LB-001": "batavia", "LB-002": "batavia"}
SESION = {"LI-001": "piloto", "LB-001": "piloto", "LI-002": "tanda1", "LB-002": "tanda1"}
VISTA = {"C": "cenital", "F": "lateral_a", "G": "lateral_b", "B": "base"}
# Tomas de cada lechuga: (estado, vistas). LB-001 estado 4 sin cenital, como en el piloto.
TOMAS = {"LI-001": [("0", "CFGB")], "LI-002": [("0", "CFGB"), ("48h", "CFGB")],
         "LB-001": [("0", "CFGB"), ("4", "FGB")], "LB-002": [("0", "CFGB")]}  # fmt: skip
CV = {
    "k": 2,
    "metadata": "data/metadata.csv",
    "valid_informativa": True,
    "pipeline": "configs/eval/pipeline_lechuga.yaml",
    "entradas": ["entradas/piloto", "entradas/tanda1"],
    "smoke_pliegues": 1,
    "smoke_tomas": 1,
}


def _ok(**cambios) -> dict:
    return {**{g: e[0] for g, e in GROUPS.items()}, **cambios}


# --- Raíz sintética -------------------------------------------------------------------------


def _filas_dataset(fabricas) -> list[dict]:
    """Las filas sintéticas del conftest, con 4 lechugas propias reales y la partición cv.

    ``recorte`` = OVER_TRIMMED solo en LI-001: así se ve que los pesos de clase salen del train de
    cada pliegue (en el pliegue que deja fuera a LI-001, esa clase no tiene muestras).
    """
    nombres = {"L1": "LI-001", "L2": "LI-002", "L3": "LB-001", "L4": "LB-002"}
    filas = []
    for fila in fabricas.filas():
        if fila["fuente"] != "propio":
            filas.append(fila)
            continue
        if fila["lechuga_id"] not in nombres:
            continue
        lechuga = nombres[fila["lechuga_id"]]
        letra = "C" if fila["vista"] == "cenital" else "B"
        fila.update(lechuga_id=lechuga, particion="cv", imagen_origen=f"{lechuga}_0_{letra}.jpg")
        fila["recorte"] = "OVER_TRIMMED" if lechuga == "LI-001" else "TRIM_OK"
        filas.append(fila)
    return filas


def _escribir_jpg(ruta: Path, gris: int) -> None:
    correcto, datos = cv2.imencode(".jpg", np.full((60, 80, 3), gris, dtype=np.uint8))
    assert correcto
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(datos.tobytes())


def _preparar_raiz(raiz: Path, fabricas, cambios: dict | None = None) -> Path:
    """Dataset, YAML de entrenamiento, YAML del pipeline, reglas, fotos y metadata en ``raiz``."""
    for relativa in ("configs/datasets/propio_tanda1.yaml", "configs/salida_global.yaml",
                     "configs/eval/pipeline_lechuga.yaml"):  # fmt: skip
        destino = raiz / relativa
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RAIZ_REPO / relativa, destino)
    fabricas.escribir_dataset(raiz / "data" / "processed" / "etapa2_v2", _filas_dataset(fabricas))
    filas, gris = [], 20
    for lechuga, tomas in TOMAS.items():
        for estado, vistas in tomas:
            for letra in vistas:
                image_id = f"{lechuga}_{estado}_{letra}"
                _escribir_jpg(raiz / "entradas" / SESION[lechuga] / f"{image_id}.jpg", gris)
                gris += 7
                etiquetas = _ok()
                if letra != "B":
                    etiquetas["corte"] = NO_VISIBLE
                else:
                    etiquetas["daño_fisico"] = NO_VISIBLE
                if estado == "48h":
                    etiquetas["daño_bio"] = "ROT_DECAY"
                filas.append({"image_id": image_id, "fuente": "propio", "lechuga_id": lechuga,
                              "vista": VISTA[letra], "sesion": SESION[lechuga],
                              "variedad": LECHUGAS[lechuga], **etiquetas})  # fmt: skip
    pd.DataFrame(filas).to_csv(raiz / "data" / "metadata.csv", index=False, encoding="utf-8")
    todos = {"datos.dataset": "data/processed/etapa2_v2", "datos.sobremuestreo_propio": 5,
             "validacion_cruzada": dict(CV), **(cambios or {})}  # fmt: skip
    return fabricas.escribir_config(raiz, todos)


class _Clasificadores:
    """Fábrica de clasificadores falsos: apunta con qué pesos se pidió cada uno."""

    def __init__(self):
        self.pesos = []

    def __call__(self, config, raiz):
        self.pesos.append(config.clasificador_pesos)
        assert (raiz / config.clasificador_pesos).is_file()  # el último punto del pliegue
        assert (config.repeticiones, config.calentamiento) == (1, 0)

        def clasificar(recortes):
            etiquetas = _ok()
            return [{g: {"etiqueta": etiquetas[g],
                         "probabilidades": {e: (0.9 if e == etiquetas[g] else 0.1) for e in v}}
                     for g, v in GROUPS.items()} for _ in recortes]  # fmt: skip

        return Modelo(clasificar, 0.0)


class _Detectores:
    def __init__(self):
        self.cargas = 0

    def __call__(self, config, raiz):
        self.cargas += 1
        return Modelo(lambda imagen: [Detection(box=(5, 5, 70, 50), score=0.9)], 0.0)


def _correr(raiz, ruta_config, fabricas, *, exp_id="cv_a", clasificadores=None, detectores=None,
            crear_extractor=None, **kw) -> dict:  # fmt: skip
    config = cargar_config_etapa2(ruta_config)
    return ejecutar_cv(
        config, exp_id, raiz=raiz,
        crear_extractor=crear_extractor or fabricas.extractor,
        entorno=lambda: dict(ENTORNO), memoria_gpu=lambda: None,
        fabricas={"detector": detectores or _Detectores(),
                  "clasificador": clasificadores or _Clasificadores()},
        **kw,
    )  # fmt: skip


def _extractor_prohibido(arquitectura, preentrenado):
    raise AssertionError("no debería entrenarse ningún pliegue")


@pytest.fixture(scope="module")
def ejecucion(tmp_path_factory, fabricas):
    """Una CV completa (K=2, 2 épocas) compartida por las pruebas que solo leen sus salidas."""
    raiz = tmp_path_factory.mktemp("cv")
    ruta = _preparar_raiz(raiz, fabricas)
    clasificadores, detectores = _Clasificadores(), _Detectores()
    resumen = _correr(raiz, ruta, fabricas, clasificadores=clasificadores, detectores=detectores)
    return raiz, ruta, resumen, clasificadores, detectores


def _leer(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8"))


# --- Pesos por clase y último punto -------------------------------------------------------


def test_los_pesos_de_clase_salen_solo_del_train_del_pliegue(tmp_path, fabricas):
    ruta = _preparar_raiz(tmp_path, fabricas)
    config = cargar_config_etapa2(ruta)
    tabla, sin_etiquetas = leer_recortes(tmp_path / config.dataset, admitir_cv=True)

    sin_li001 = datos_de_pliegue(config, tabla, sin_etiquetas, ["LI-001", "LB-002"], smoke=False)
    con_li001 = datos_de_pliegue(config, tabla, sin_etiquetas, ["LI-002", "LB-001"], smoke=False)

    pesos = sin_li001["resumen"]["pesos_clase"]["recorte"]
    assert pesos["OVER_TRIMMED"] == 0  # solo la tiene LI-001, que está en prueba
    assert "OVER_TRIMMED" in sin_li001["resumen"]["clases_sin_muestras_train"]["recorte"]
    assert con_li001["resumen"]["pesos_clase"]["recorte"]["OVER_TRIMMED"] > 0
    # El sobremuestreo x5 cuenta solo las propias de train del pliegue (2 lechugas x 2 recortes).
    train = sin_li001["tablas"]["train"]
    propias = int((train["fuente"] == "propio").sum())
    assert propias == 4
    assert sin_li001["resumen"]["muestras_por_epoca"] == len(train) - propias + propias * 5
    assert not set(train["lechuga_id"]) & {"LI-001", "LB-002"}
    assert set(sin_li001["prueba"]["lechuga_id"]) == {"LI-001", "LB-002"}


def _criterio_decreciente(monkeypatch):
    """Hace que el criterio de valid baje en cada evaluación (1, 1/2, 1/3...)."""
    real = entrenar.evaluar_conjunto
    llamadas = []

    def falso(*args, **kwargs):
        resultado = real(*args, **kwargs)
        llamadas.append(1)
        resultado["criterio"] = 1.0 / len(llamadas)
        return resultado

    monkeypatch.setattr(entrenar, "evaluar_conjunto", falso)


def test_en_modo_ultimo_se_guarda_el_ultimo_punto_aunque_valid_fuera_mejor_antes(
    tmp_path, dataset_sintetico, escribir_config, extractor_diminuto, monkeypatch
):
    dataset_sintetico(tmp_path / "data" / "processed" / "etapa2_v1")
    config = cargar_config_etapa2(escribir_config({"entrenamiento.epocas": 2}))
    datos = preparar_datos(config, tmp_path / config.dataset, smoke=False)
    _criterio_decreciente(monkeypatch)

    carpeta = tmp_path / "runs" / "pliegue"
    resumen = entrenar_en_carpeta(
        config, datos, carpeta, "pliegue", smoke=False, raiz=tmp_path, env=dict(ENTORNO),
        seleccion="ultimo", valid_por_epoca=True, crear_extractor=extractor_diminuto,
        memoria_gpu=lambda: None,
    )  # fmt: skip

    assert (carpeta / "pesos" / "ultimo.pt").is_file()
    assert not (carpeta / "pesos" / "mejor.pt").exists()
    assert resumen["mejor"] is None
    assert resumen["punto_final"] == {"seleccion": "ultimo", "epoca": 2}
    guardado = torch.load(carpeta / "pesos" / "ultimo.pt", weights_only=True)
    assert guardado["epoca"] == 2
    historial = _leer(carpeta / "metricas_por_epoca.json")["epocas"]
    assert [e["valid"]["criterio"] for e in historial] == [1.0, 0.5]  # valid solo se vigila
    assert resumen["test"] is not None


def test_en_modo_mejor_valid_sigue_eligiendo_el_mejor(tmp_path, dataset_sintetico, escribir_config,
                                                      extractor_diminuto, monkeypatch):  # fmt: skip
    dataset_sintetico(tmp_path / "data" / "processed" / "etapa2_v1")
    config = cargar_config_etapa2(escribir_config({"entrenamiento.epocas": 2}))
    datos = preparar_datos(config, tmp_path / config.dataset, smoke=False)
    _criterio_decreciente(monkeypatch)

    carpeta = tmp_path / "runs" / "normal"
    resumen = entrenar_en_carpeta(
        config, datos, carpeta, "normal", smoke=False, raiz=tmp_path, env=dict(ENTORNO),
        seleccion="mejor_valid", valid_por_epoca=True, crear_extractor=extractor_diminuto,
        memoria_gpu=lambda: None,
    )  # fmt: skip

    assert resumen["mejor"]["epoca"] == 1
    assert (carpeta / "pesos" / "mejor.pt").is_file()


def test_sin_valid_informativa_no_se_evalua_valid(tmp_path, dataset_sintetico, escribir_config,
                                                  extractor_diminuto):  # fmt: skip
    dataset_sintetico(tmp_path / "data" / "processed" / "etapa2_v1")
    config = cargar_config_etapa2(escribir_config({"entrenamiento.epocas": 1}))
    datos = preparar_datos(config, tmp_path / config.dataset, smoke=False)
    carpeta = tmp_path / "runs" / "sin_valid"
    resumen = entrenar_en_carpeta(
        config, datos, carpeta, "sin_valid", smoke=False, raiz=tmp_path, env=dict(ENTORNO),
        seleccion="ultimo", valid_por_epoca=False, crear_extractor=extractor_diminuto,
        memoria_gpu=lambda: None,
    )  # fmt: skip
    assert resumen["valid"] is None
    assert _leer(carpeta / "metricas_por_epoca.json")["epocas"][0]["valid"] is None


def test_el_entrenamiento_normal_con_filas_cv_da_error(tmp_path, fabricas, escribir_config):
    _preparar_raiz(tmp_path, fabricas)
    config = cargar_config_etapa2(escribir_config({"datos.dataset": "data/processed/etapa2_v2"}))
    with pytest.raises(ValueError, match="--cv-lechuga"):
        entrenar.ejecutar(config, "normal", raiz=tmp_path, entorno=lambda: dict(ENTORNO))


# --- La CV completa ---------------------------------------------------------------------------


def test_cada_pliegue_queda_hecho_con_sus_pesos_y_predicciones(ejecucion):
    raiz, _, _, clasificadores, detectores = ejecucion
    estado = raiz / "runs" / "cv_a"
    folds = _leer(estado / "folds.json")

    assert folds["k"] == 2 and folds["semilla"] == 42
    assert folds["lechugas_rot_decay"] == ["LI-002"]  # su toma 48h tiene ROT_DECAY en metadata
    for pliegue in folds["pliegues"]:
        carpeta = estado / f"pliegue_{pliegue['pliegue']}"
        assert pliegue_hecho(carpeta)
        assert (carpeta / "pesos" / "ultimo.pt").is_file()
        assert not (carpeta / "pesos" / "mejor.pt").exists()
        tomas = pd.read_csv(carpeta / "predicciones_toma.csv", dtype=str, keep_default_na=False)
        assert set(tomas["lechuga_id"]) == set(pliegue["prueba"])
        resumen = _leer(carpeta / "resumen.json")
        assert resumen["fuga"]["contra"] == "train del pliegue"
        assert resumen["fuga"]["lechugas_en_train"]["n"] == 0
        assert resumen["prueba"]["lechugas"] == pliegue["prueba"]
        assert sorted(LECHUGAS[x] for x in pliegue["prueba"]) == ["batavia", "iceberg"]
    assert clasificadores.pesos == ["runs/cv_a/pliegue_1/pesos/ultimo.pt",
                                    "runs/cv_a/pliegue_2/pesos/ultimo.pt"]  # fmt: skip
    assert detectores.cargas == 1  # el detector se carga una sola vez


def test_la_union_predice_cada_lechuga_una_vez_y_da_el_resumen(ejecucion):
    raiz, _, resumen, _, _ = ejecucion
    estado = raiz / "runs" / "cv_a"
    tomas = pd.read_csv(estado / "predicciones_toma.csv", dtype=str, keep_default_na=False)

    assert len(tomas) == sum(len(t) for t in TOMAS.values())
    assert sorted(set(tomas["lechuga_id"])) == sorted(LECHUGAS)
    sin_cenital = tomas[(tomas["lechuga_id"] == "LB-001") & (tomas["estado"] == "4")].iloc[0]
    assert sin_cenital["vistas"] == "FGB" and sin_cenital["salida_global_ref"] != ""
    guardado = _leer(estado / "resumen_cv.json")
    assert guardado == resumen
    assert guardado["todas"]["tomas"] == 6 and guardado["sesiones"]["tanda1"]["tomas"] == 3
    assert set(guardado["variedades"]) == {"iceberg", "batavia"}
    assert set(guardado["daño_bio_test"]["por_pliegue"]) == {"1", "2"}
    assert guardado["fuga"] == {"contra": "train del pliegue",
                                "fotos_en_train": 0, "lechugas_en_train": 0}  # fmt: skip
    assert (estado / "tabla_cv.md").is_file()
    for ruta in estado.rglob("*"):
        if ruta.suffix in (".json", ".csv", ".md", ".yaml"):
            assert not contiene_ruta_absoluta(ruta.read_text(encoding="utf-8")), ruta


def test_reanudar_una_cv_completa_no_entrena_nada(ejecucion, fabricas):
    raiz, ruta, resumen, _, _ = ejecucion
    otra = _correr(raiz, ruta, fabricas, crear_extractor=_extractor_prohibido)
    assert otra["todas"] == resumen["todas"]


def test_un_pliegue_a_medias_se_repite_y_el_hecho_se_salta(tmp_path, fabricas):
    ruta = _preparar_raiz(tmp_path, fabricas)
    _correr(tmp_path, ruta, fabricas)
    estado = tmp_path / "runs" / "cv_a"
    (estado / "pliegue_2" / MARCADOR).unlink()  # como si se hubiera cortado al copiar
    folds_antes = (estado / "folds.json").read_bytes()

    llamadas = []

    def extractor_que_cuenta(arquitectura, preentrenado):
        llamadas.append(1)
        return fabricas.extractor(arquitectura, preentrenado)

    clasificadores = _Clasificadores()
    _correr(tmp_path, ruta, fabricas, crear_extractor=extractor_que_cuenta,
            clasificadores=clasificadores)  # fmt: skip

    assert len(llamadas) == 1  # solo el pliegue 2
    assert clasificadores.pesos == ["runs/cv_a/pliegue_2/pesos/ultimo.pt"]
    assert pliegue_hecho(estado / "pliegue_2")
    assert (estado / "folds.json").read_bytes() == folds_antes  # se reutiliza, no se recalcula
    assert (estado / "pliegue_2.descartado-1").is_dir()  # el intento anterior no se borra


def test_con_otra_config_al_reanudar_se_para(tmp_path, fabricas):
    ruta = _preparar_raiz(tmp_path, fabricas)
    _correr(tmp_path, ruta, fabricas)
    otra = _preparar_raiz(tmp_path, fabricas, {"entrenamiento.epocas": 3})
    with pytest.raises(ValueError, match="config"):
        _correr(tmp_path, otra, fabricas, crear_extractor=_extractor_prohibido)


def test_con_copiar_a_el_estado_va_a_la_otra_carpeta(tmp_path, fabricas):
    ruta = _preparar_raiz(tmp_path, fabricas)
    drive = tmp_path / "drive"
    medio = drive / "cv_a" / "pliegue_1"
    medio.mkdir(parents=True)
    (medio / "de_otra_sesion.txt").write_text("a medias", encoding="utf-8")

    _correr(tmp_path, ruta, fabricas, copiar_a=drive)

    estado = drive / "cv_a"
    assert (estado / "folds.json").is_file() and (estado / "resumen_cv.json").is_file()
    assert pliegue_hecho(estado / "pliegue_1") and pliegue_hecho(estado / "pliegue_2")
    assert not (estado / "pliegue_1" / "de_otra_sesion.txt").exists()
    assert (estado / "pliegue_1.descartado-1" / "de_otra_sesion.txt").is_file()
    assert (tmp_path / "runs" / "cv_a" / "pliegue_1" / "pesos" / "ultimo.pt").is_file()

    # Una sesión nueva de Colab: el disco local está vacío y se reanuda desde Drive.
    shutil.rmtree(tmp_path / "runs" / "cv_a")
    _correr(tmp_path, ruta, fabricas, copiar_a=drive, crear_extractor=_extractor_prohibido)


def test_la_comprobacion_previa_para_antes_de_entrenar(tmp_path, fabricas):
    ruta = _preparar_raiz(tmp_path, fabricas)
    (tmp_path / "entradas" / "tanda1" / "LI-002_48h_G.jpg").unlink()
    with pytest.raises(ValueError, match="LI-002_48h_G"):
        _correr(tmp_path, ruta, fabricas, crear_extractor=_extractor_prohibido)


def test_smoke_hace_solo_los_primeros_pliegues_y_tomas(tmp_path, fabricas):
    ruta = _preparar_raiz(tmp_path, fabricas)
    resumen = _correr(tmp_path, ruta, fabricas, smoke=True)

    estado = tmp_path / "runs" / "cv_a"
    assert pliegue_hecho(estado / "pliegue_1") and not (estado / "pliegue_2").exists()
    tomas = pd.read_csv(estado / "pliegue_1" / "predicciones_toma.csv", dtype=str)
    assert len(tomas) == 1
    assert any("smoke" in aviso for aviso in resumen["avisos"])

    # Como el smoke de la v2-02: smoke.epocas (1, no las 2 del YAML) y pocos recortes, y por
    # tanto pocos lotes por época (con el sobremuestreo x5 de las propias que queden).
    pliegue = estado / "pliegue_1"
    config = cargar_config_etapa2(ruta)
    resumen_pliegue = _leer(pliegue / "resumen.json")
    assert config.epocas == 2 and config.smoke_epocas == 1
    assert resumen_pliegue["smoke"] is True
    assert resumen_pliegue["epocas_pedidas"] == resumen_pliegue["epocas_completadas"] == 1
    assert resumen_pliegue["punto_final"] == {"seleccion": "ultimo", "epoca": 1}
    historial = _leer(pliegue / "metricas_por_epoca.json")["epocas"]
    assert len(historial) == 1
    recuentos = _leer(pliegue / "datos.json")["recuentos"]
    en = {p: sum(f["recortes"] for f in recuentos[p].values()) for p in recuentos}
    assert en["train"] == config.smoke_recortes_train
    assert en["valid"] <= config.smoke_recortes_eval and en["test"] <= config.smoke_recortes_eval
    muestras = resumen_pliegue["muestras"]["train_por_epoca"]
    assert muestras <= config.smoke_recortes_train * config.sobremuestreo_propio
    assert historial[0]["pasos"] == -(-muestras // config.batch_size)  # techo de muestras/lote
    usada = yaml.safe_load((pliegue / "config_usada.yaml").read_text(encoding="utf-8"))
    assert usada["entrenamiento"]["epocas"] == 1 and usada["ejecucion"]["smoke"] is True


# --- v3-05: reparto fijo (folds_de) -------------------------------------------------------


def _folds_fijos(raiz: Path, ruta_config: Path, *, cambiar: bool) -> dict:
    """Escribe configs/folds/fijo.json: el reparto de la semilla o, con ``cambiar``, otro."""
    from src.train.etapa2.cv import crear_folds

    semilla = cargar_config_etapa2(ruta_config).semilla
    folds = crear_folds(LECHUGAS, 2, semilla, ["LI-002"])
    if cambiar:  # los dos pliegues intercambian su prueba: sigue siendo un reparto válido
        primero, segundo = folds["pliegues"]
        primero["prueba"], segundo["prueba"] = segundo["prueba"], primero["prueba"]
        primero["train"], segundo["train"] = segundo["train"], primero["train"]
    destino = raiz / "configs" / "folds" / "fijo.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(folds, ensure_ascii=False, indent=1), encoding="utf-8")
    return folds


def test_con_folds_de_usa_ese_reparto_y_avisa_si_no_es_el_de_la_semilla(tmp_path, fabricas):
    ruta = _preparar_raiz(tmp_path, fabricas, {
        "validacion_cruzada": {**CV, "folds_de": "configs/folds/fijo.json"}})
    fijos = _folds_fijos(tmp_path, ruta, cambiar=True)

    resumen = _correr(tmp_path, ruta, fabricas)

    estado = tmp_path / "runs" / "cv_a"
    assert _leer(estado / "folds.json") == fijos
    tomas = pd.read_csv(estado / "predicciones_toma.csv", dtype=str)
    pliegue_de = {x: str(p["pliegue"]) for p in fijos["pliegues"] for x in p["prueba"]}
    assert all(pliegue_de[x] == p for x, p in zip(tomas["lechuga_id"], tomas["pliegue"]))
    assert any("configs/folds/fijo.json" in a and "semilla" in a for a in resumen["avisos"])
    assert resumen["folds_de"] == "configs/folds/fijo.json"
    usada = yaml.safe_load((estado / "config_usada.yaml").read_text(encoding="utf-8"))
    assert usada["validacion_cruzada"]["folds_de"] == "configs/folds/fijo.json"


def test_con_folds_de_igual_al_de_la_semilla_no_avisa(tmp_path, fabricas):
    ruta = _preparar_raiz(tmp_path, fabricas, {
        "validacion_cruzada": {**CV, "folds_de": "configs/folds/fijo.json"}})
    fijos = _folds_fijos(tmp_path, ruta, cambiar=False)

    resumen = _correr(tmp_path, ruta, fabricas, smoke=True)

    assert _leer(tmp_path / "runs" / "cv_a" / "folds.json") == fijos
    assert not any("semilla" in a for a in resumen["avisos"])


def test_con_folds_de_que_no_existe_para_antes_de_entrenar(tmp_path, fabricas):
    ruta = _preparar_raiz(tmp_path, fabricas, {
        "validacion_cruzada": {**CV, "folds_de": "configs/folds/no_existe.json"}})
    with pytest.raises(FileNotFoundError, match="no_existe.json"):
        _correr(tmp_path, ruta, fabricas, crear_extractor=_extractor_prohibido)
    assert not (tmp_path / "runs" / "cv_a" / "folds.json").exists()


def test_con_folds_de_y_otro_k_para_antes_de_entrenar(tmp_path, fabricas):
    ruta = _preparar_raiz(tmp_path, fabricas, {
        "validacion_cruzada": {**CV, "folds_de": "configs/folds/fijo.json"}})
    _folds_fijos(tmp_path, ruta, cambiar=False)
    with pytest.raises(ValueError, match="K=2"):
        _correr(tmp_path, ruta, fabricas, k=3, crear_extractor=_extractor_prohibido)


def test_sin_seccion_validacion_cruzada_da_error(tmp_path, fabricas, escribir_config):
    _preparar_raiz(tmp_path, fabricas)
    config = cargar_config_etapa2(escribir_config({"datos.dataset": "data/processed/etapa2_v2"}))
    with pytest.raises(ValueError, match="validacion_cruzada"):
        ejecutar_cv(config, "cv_a", raiz=tmp_path)


def test_main_con_cv_lechuga_usa_k_del_yaml_y_reanuda(tmp_path, fabricas, capsys):
    ruta = _preparar_raiz(tmp_path, fabricas)
    inyecciones = {"crear_extractor": fabricas.extractor, "entorno": lambda: dict(ENTORNO),
                   "memoria_gpu": lambda: None,
                   "fabricas": {"detector": _Detectores(), "clasificador": _Clasificadores()}}
    argumentos = ["--config", str(ruta), "--exp-id", "cv_main", "--cv-lechuga", "--raiz",
                  str(tmp_path)]  # fmt: skip
    assert entrenar.main(argumentos, **inyecciones) == 0
    assert _leer(tmp_path / "runs" / "cv_main" / "folds.json")["k"] == 2

    # Con otro K al reanudar, error con mensaje y código 1.
    assert entrenar.main([*argumentos[:4], "--cv-lechuga", "3", "--raiz", str(tmp_path)],
                         **inyecciones) == 1  # fmt: skip
    assert "K" in capsys.readouterr().err
    config = yaml.safe_load((tmp_path / "runs" / "cv_main" / "config_usada.yaml").read_text(
        encoding="utf-8"))  # fmt: skip
    assert config["validacion_cruzada"]["k"] == 2
