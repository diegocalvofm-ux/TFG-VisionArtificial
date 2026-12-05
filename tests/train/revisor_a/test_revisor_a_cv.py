"""Pruebas de la validación cruzada del revisor A de principio a fin (src/train/revisor_a/cv.py).

Como las de la v2-04 (``test_etapa2_cv_ejecutar.py``): un dataset sintético con 4 lechugas
propias (2 iceberg y 2 batavia) en la partición ``cv``, fotos de prueba que son JPEG de un solo
gris en dos carpetas de entrada, un detector falso y el extractor simulado del conftest. La caché
se crea con ``ejecutar_extraccion`` y ese mismo extractor. Nada usa pesos ni fotos reales.
"""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from src.data.schema import GROUPS, NO_VISIBLE  # noqa: E402
from src.experimentos.privacidad import contiene_ruta_absoluta  # noqa: E402
from src.pipeline.lechuga import Modelo  # noqa: E402
from src.pipeline.types import Detection  # noqa: E402
from src.train.etapa2.cv import crear_folds, pliegue_hecho  # noqa: E402
from src.train.etapa2.cv_metricas import juntar_pliegues  # noqa: E402
from src.train.revisor_a import cv as modulo  # noqa: E402
from src.train.revisor_a.config import cargar_config_revisor_a  # noqa: E402
from src.train.revisor_a.cv import coseno_con_cache, ejecutar_cv_revisor_a, main  # noqa: E402
from src.train.revisor_a.extraer import ejecutar_extraccion  # noqa: E402

RAIZ_REPO = Path(__file__).resolve().parents[3]
ENTORNO = {"python": "3.12.10", "torch": "2.14.1", "gpu": None, "plataforma": "local",
           "commit": "abc1234", "dirty": False, "timm": "1.0.30",
           "scikit_learn": "1.9.1"}  # fmt: skip
LECHUGAS = {"LI-001": "iceberg", "LI-002": "iceberg", "LB-001": "batavia", "LB-002": "batavia"}
SESION = {"LI-001": "piloto", "LB-001": "piloto", "LI-002": "tanda1", "LB-002": "tanda1"}
VISTA = {"C": "cenital", "F": "lateral_a", "G": "lateral_b", "B": "base"}
TOMAS = {"LI-001": [("0", "CFGB")], "LI-002": [("0", "CFGB"), ("48h", "CFGB")],
         "LB-001": [("0", "CFGB"), ("4", "FGB")], "LB-002": [("0", "CFGB")]}  # fmt: skip


def _ok(**cambios) -> dict:
    return {**{g: e[0] for g, e in GROUPS.items()}, **cambios}


def _filas_dataset(sinteticos) -> list[dict]:
    """Las filas sintéticas de la etapa 2 con 4 lechugas propias reales y la partición cv.

    ``recorte`` = OVER_TRIMMED solo en LI-001: en el pliegue que la deja fuera, esa clase no tiene
    muestras en train (sirve para ver el aviso de la v2-04).
    """
    nombres = {"L1": "LI-001", "L2": "LI-002", "L3": "LB-001", "L4": "LB-002"}
    filas = []
    for fila in sinteticos.filas():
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


def _yaml(raiz: Path, cambios: dict | None = None) -> Path:
    config = yaml.safe_load((RAIZ_REPO / "configs" / "train" / "revisor_a.yaml")
                            .read_text(encoding="utf-8"))  # fmt: skip
    config["extractores"]["dinov2_s14"]["resolucion"] = 28
    config["extractores"]["siglip2_b16"]["resolucion"] = 32
    config["extraccion"].update(batch_size=4, num_workers=0, dispositivo="cpu")
    config["clasificador"]["logistica"]["max_iter"] = 300
    config["smoke"]["recortes_publicos"] = 6
    entradas = ["entradas/piloto", "entradas/tanda1"]
    config["validacion_cruzada"].update(k=2, folds_de=None, smoke_tomas=1, entradas=entradas)
    for clave, valor in (cambios or {}).items():
        *padres, hoja = clave.split(".")
        destino = config
        for nombre in padres:
            destino = destino[nombre]
        destino[hoja] = valor
    ruta = raiz / "revisor_a.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return ruta


def _preparar_raiz(raiz: Path, sinteticos, cambios: dict | None = None, *,
                   extraer: bool = True) -> Path:  # fmt: skip
    """Dataset, YAML, YAML del pipeline, reglas, fotos, metadata y las cachés en ``raiz``."""
    for relativa in ("configs/datasets/propio_tanda1.yaml", "configs/salida_global.yaml",
                     "configs/eval/pipeline_lechuga.yaml"):  # fmt: skip
        destino = raiz / relativa
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RAIZ_REPO / relativa, destino)
    sinteticos.escribir_dataset(raiz / "data" / "processed" / "etapa2_v2",
                                _filas_dataset(sinteticos))  # fmt: skip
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
    ruta = _yaml(raiz, cambios)
    if extraer:
        config = cargar_config_revisor_a(ruta)
        for smoke in (False, True):
            ejecutar_extraccion(config, None, smoke=smoke, raiz=raiz,
                                crear_extractor=sinteticos.extractor, barra=False)  # fmt: skip
    return ruta


class _Detectores:
    def __init__(self):
        self.cargas = 0

    def __call__(self, config, raiz):
        self.cargas += 1
        return Modelo(lambda imagen: [Detection(box=(5, 5, 70, 50), score=0.9)], 0.0)


class _Extractores:
    """El extractor simulado, contando cuántas veces se carga."""

    def __init__(self, fabrica):
        self.fabrica, self.cargas = fabrica, 0

    def __call__(self, extractor, dispositivo):
        self.cargas += 1
        return self.fabrica(extractor, dispositivo)


def _correr(raiz, ruta, sinteticos, *, exp_id="revA", detectores=None, extractores=None, **kw):
    return ejecutar_cv_revisor_a(
        cargar_config_revisor_a(ruta), exp_id, raiz=raiz,
        crear_extractor=extractores or sinteticos.extractor,
        fabricas={"detector": detectores or _Detectores()},
        entorno=lambda: dict(ENTORNO), **kw,
    )  # fmt: skip


def _prohibido(*args, **kwargs):
    raise AssertionError("no debería cargarse ningún extractor")


def _leer(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ejecucion(tmp_path_factory, sinteticos):
    """Una CV completa (K=2) compartida por las pruebas que solo leen sus salidas."""
    raiz = tmp_path_factory.mktemp("revA")
    ruta = _preparar_raiz(raiz, sinteticos)
    detectores, extractores = _Detectores(), _Extractores(sinteticos.extractor)
    resumen = _correr(raiz, ruta, sinteticos, detectores=detectores, extractores=extractores)
    return raiz, ruta, resumen, detectores, extractores


# --- La CV completa -----------------------------------------------------------------------


def test_escribe_las_salidas_de_la_v2_04_y_cada_lechuga_una_vez(ejecucion):
    raiz, _, resumen, detectores, extractores = ejecucion
    estado = raiz / "runs" / "revA"
    for nombre in ("resumen_cv.json", "tabla_cv.md", "predicciones_foto.csv",
                   "predicciones_toma.csv", "folds.json", "huellas.json", "config_usada.yaml"):
        assert (estado / nombre).is_file(), nombre
    folds = _leer(estado / "folds.json")
    fotos, tomas = juntar_pliegues(estado, folds)  # las mismas comprobaciones que la v2-04
    assert len(tomas) == sum(len(t) for t in TOMAS.values())
    assert sorted(set(tomas["lechuga_id"])) == sorted(LECHUGAS)
    assert len(fotos) == sum(len(v) for t in TOMAS.values() for _, v in t)
    guardado = _leer(estado / "resumen_cv.json")
    assert guardado == resumen
    assert guardado["todas"]["tomas"] == 6 and set(guardado["variedades"]) == {"iceberg",
                                                                                "batavia"}
    assert set(guardado["daño_bio_test"]["por_pliegue"]) == {"1", "2"}
    assert guardado["fuga"] == {"contra": "train del pliegue",
                                "fotos_en_train": 0, "lechugas_en_train": 0}  # fmt: skip
    assert guardado["registro"]["metrica_principal"] == "exactitud_equilibrada_salida_global_toma"
    assert detectores.cargas == 1 and extractores.cargas == 1  # una vez por proceso


def test_el_resumen_lleva_extractor_tiempos_y_coseno(ejecucion):
    raiz, _, resumen, _, _ = ejecucion
    revisor = resumen["revisor_a"]
    assert revisor["extractor"]["timm"] == "vit_small_patch14_dinov2.lvd142m"
    assert revisor["extractor"]["licencia"] == "apache-2.0" and revisor["extractor"]["lado"] == 28
    assert revisor["cache"]["tiempo_extraccion_s"] >= 0
    assert set(revisor["tiempos_por_pliegue"]) == {"1", "2"}
    for tiempos in revisor["tiempos_por_pliegue"].values():
        assert tiempos["ajuste_s"] >= 0 and tiempos["prediccion_s"] >= 0
    for coseno in revisor["coseno_cache_por_pliegue"].values():
        assert coseno["n"] > 0 and -1 <= coseno["minimo"] <= coseno["media"] <= 1
    assert revisor["clasificador"]["pesos_clase"] == "inv_raiz"
    csv = pd.read_csv(raiz / "runs" / "revA" / "pliegue_1" / "coseno_cache.csv", dtype=str,
                      keep_default_na=False)  # fmt: skip
    assert list(csv.columns) == ["pliegue", "image_id", "recorte_id", "coseno"]


def test_cada_pliegue_entrena_sin_sus_lechugas_de_prueba(ejecucion):
    raiz, _, _, _, _ = ejecucion
    estado = raiz / "runs" / "revA"
    folds = _leer(estado / "folds.json")
    for pliegue in folds["pliegues"]:
        carpeta = estado / f"pliegue_{pliegue['pliegue']}"
        assert pliegue_hecho(carpeta)
        resumen = _leer(carpeta / "resumen.json")
        assert resumen["fuga"]["lechugas_en_train"]["n"] == 0
        assert resumen["prueba"]["lechugas"] == pliegue["prueba"]
        # 2 lechugas propias en train x 2 recortes x 5 + las públicas de train.
        datos = resumen["datos"]
        assert datos["muestras_por_ajuste"] == datos["muestras_train"] + 4 * 4
        if "LI-001" in pliegue["prueba"]:  # OVER_TRIMMED solo la tiene LI-001
            assert "OVER_TRIMMED" in datos["clases_sin_muestras_train"]["recorte"]
            assert any("clases sin muestras en train" in a for a in resumen["avisos"])
        assert (carpeta / "entorno.json").is_file()
        assert resumen["test"]["grupos"]["daño_bio"]["modelo"]["n"] > 0


def test_las_salidas_no_tienen_rutas_absolutas(ejecucion):
    raiz, _, _, _, _ = ejecucion
    for ruta in (raiz / "runs" / "revA").rglob("*"):
        if ruta.suffix in (".json", ".csv", ".md", ".yaml"):
            assert not contiene_ruta_absoluta(ruta.read_text(encoding="utf-8")), ruta


def test_reanudar_una_cv_completa_no_carga_el_extractor(ejecucion, sinteticos):
    raiz, ruta, resumen, _, _ = ejecucion
    otra = _correr(raiz, ruta, sinteticos, extractores=_prohibido)
    assert otra["todas"] == resumen["todas"]


# --- Sin fuga y estandarización con el train del pliegue -------------------------------------


def test_el_clasificador_solo_ve_filas_del_train_del_pliegue(tmp_path, sinteticos, monkeypatch):
    ruta = _preparar_raiz(tmp_path, sinteticos)
    vistas = []
    real = modulo.ajustar_pliegue

    def espia(x, train, *args, **kwargs):
        vistas.append(train.copy())
        return real(x, train, *args, **kwargs)

    monkeypatch.setattr(modulo, "ajustar_pliegue", espia)
    _correr(tmp_path, ruta, sinteticos)

    folds = _leer(tmp_path / "runs" / "revA" / "folds.json")
    assert len(vistas) == len(folds["pliegues"])
    for train, pliegue in zip(vistas, folds["pliegues"], strict=True):
        assert set(train["particion"]) == {"train"}
        propias = set(train.loc[train["fuente"] == "propio", "lechuga_id"])
        assert propias == set(pliegue["train"]) and not propias & set(pliegue["prueba"])


# --- Coseno ---------------------------------------------------------------------------------


def test_coseno_con_cache_empareja_por_image_id():
    class _Cache:
        recorte_ids = ["r1", "r2"]

        def filas(self, ids):
            tabla = {"r1": [1.0, 0.0], "r2": [0.0, 2.0]}
            return np.array([tabla[i] for i in ids])

    filas_foto = [{"image_id": "LI-001_0_C"}, {"image_id": "LI-001_0_F"},
                  {"image_id": "LI-001_0_B"}]  # fmt: skip
    vivos = np.array([[2.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    mapa = {"LI-001_0_C": "r1", "LI-001_0_B": "r2"}
    filas, resumen = coseno_con_cache(filas_foto, vivos, _Cache(), mapa, pliegue=3)
    assert [f["coseno"] for f in filas] == [pytest.approx(1.0), None,
                                            pytest.approx(np.sqrt(0.5))]  # fmt: skip
    assert filas[0] == {"pliegue": 3, "image_id": "LI-001_0_C", "recorte_id": "r1",
                        "coseno": pytest.approx(1.0)}  # fmt: skip
    assert resumen["n"] == 2 and resumen["sin_cache"] == 1
    assert resumen["minimo"] == pytest.approx(np.sqrt(0.5))
    with pytest.raises(RuntimeError, match="vectores"):
        coseno_con_cache(filas_foto, vivos[:2], _Cache(), mapa, pliegue=3)


# --- folds_de, smoke, caché y errores -------------------------------------------------------


def test_con_folds_de_se_usa_ese_reparto(tmp_path, sinteticos):
    folds = crear_folds(LECHUGAS, 2, 7)  # otra semilla: otro reparto
    (tmp_path / "otra").mkdir()
    (tmp_path / "otra" / "folds.json").write_text(json.dumps(folds), encoding="utf-8")
    ruta = _preparar_raiz(tmp_path, sinteticos, {"validacion_cruzada.folds_de": "otra/folds.json"})
    resumen = _correr(tmp_path, ruta, sinteticos)
    assert _leer(tmp_path / "runs" / "revA" / "folds.json") == folds
    assert resumen["revisor_a"]["folds_de"] == "otra/folds.json"


def test_folds_de_que_no_existe_da_error(tmp_path, sinteticos):
    ruta = _preparar_raiz(tmp_path, sinteticos, {"validacion_cruzada.folds_de": "no/folds.json"})
    with pytest.raises(FileNotFoundError, match="folds_de"):
        _correr(tmp_path, ruta, sinteticos, extractores=_prohibido)


def test_sin_cache_da_error_antes_de_cargar_nada(tmp_path, sinteticos):
    ruta = _preparar_raiz(tmp_path, sinteticos, extraer=False)
    with pytest.raises(FileNotFoundError, match="extraer"):
        _correr(tmp_path, ruta, sinteticos, extractores=_prohibido)


def test_si_la_cache_cambia_al_reanudar_se_para(tmp_path, sinteticos):
    ruta = _preparar_raiz(tmp_path, sinteticos)
    _correr(tmp_path, ruta, sinteticos)
    config = cargar_config_revisor_a(ruta)
    nombre = "vit_small_patch14_dinov2.lvd142m_28px"
    carpeta = tmp_path / config.carpeta_caracteristicas
    vectores = np.load(carpeta / f"{nombre}.npy")
    np.save(carpeta / f"{nombre}.npy", vectores + 1)  # otra extracción con la misma forma
    with pytest.raises(ValueError, match="config"):
        _correr(tmp_path, ruta, sinteticos, extractores=_prohibido)


def test_smoke_hace_un_pliegue_y_una_toma_con_la_cache_smoke(tmp_path, sinteticos):
    ruta = _preparar_raiz(tmp_path, sinteticos)
    resumen = _correr(tmp_path, ruta, sinteticos, smoke=True)
    estado = tmp_path / "runs" / "revA"
    assert pliegue_hecho(estado / "pliegue_1") and not (estado / "pliegue_2").exists()
    tomas = pd.read_csv(estado / "pliegue_1" / "predicciones_toma.csv", dtype=str)
    assert len(tomas) == 1
    assert any("smoke" in aviso for aviso in resumen["avisos"])
    assert resumen["revisor_a"]["cache"]["archivo"].endswith(".smoke")


def test_main_con_otro_extractor_y_errores_con_codigo_1(tmp_path, sinteticos, capsys):
    ruta = _preparar_raiz(tmp_path, sinteticos)
    config = cargar_config_revisor_a(ruta)
    ejecutar_extraccion(config, "siglip2_b16", raiz=tmp_path, crear_extractor=sinteticos.extractor,
                        barra=False)  # fmt: skip
    inyecciones = {"crear_extractor": sinteticos.extractor, "entorno": lambda: dict(ENTORNO),
                   "fabricas": {"detector": _Detectores()}}  # fmt: skip
    base = ["--config", str(ruta), "--raiz", str(tmp_path)]
    assert main([*base, "--exp-id", "revA_siglip", "--extractor", "siglip2_b16"],
                **inyecciones) == 0  # fmt: skip
    resumen = _leer(tmp_path / "runs" / "revA_siglip" / "resumen_cv.json")
    assert resumen["revisor_a"]["extractor"]["nombre"] == "siglip2_b16"

    assert main([*base, "--exp-id", "mal/id"], **inyecciones) == 1
    assert main([*base, "--exp-id", "otro", "--extractor", "clip"], **inyecciones) == 1
    error = capsys.readouterr().err
    assert "exp-id" in error and "clip" in error and not contiene_ruta_absoluta(error)
