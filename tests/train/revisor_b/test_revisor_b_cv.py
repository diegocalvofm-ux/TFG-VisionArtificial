"""Pruebas de la CV del revisor B de principio a fin (src/train/revisor_b/cv.py).

Un dataset sintético con 6 lechugas propias (3 iceberg y 3 batavia) en la partición ``cv``, K=3
(cada pliegue deja fuera una de cada tipo y entrena con dos), fotos de prueba que son JPEG de un
solo gris, un detector falso, el extractor simulado del conftest y unas predicciones de "exp008"
escritas a mano (todas ACCEPT). Nada usa pesos ni fotos reales.
"""

import importlib.util
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("torch")

from src.data.schema import GROUPS, NO_VISIBLE  # noqa: E402
from src.experimentos.privacidad import contiene_ruta_absoluta, contiene_usuario  # noqa: E402
from src.pipeline.lechuga import Modelo  # noqa: E402
from src.pipeline.types import Detection  # noqa: E402
from src.train.etapa2.cv import crear_folds, pliegue_hecho  # noqa: E402
from src.train.etapa2.cv_metricas import juntar_pliegues  # noqa: E402
from src.train.revisor_b import cv as modulo  # noqa: E402
from src.train.revisor_b.config import cargar_config_revisor_b  # noqa: E402
from src.train.revisor_b.cv import ejecutar_cv_revisor_b, main  # noqa: E402
from src.train.revisor_b.datos import combinar_salida  # noqa: E402

_RUTA = Path(__file__).resolve().parents[1] / "etapa2" / "conftest.py"
_spec = importlib.util.spec_from_file_location("conftest_etapa2_para_revisor_b", _RUTA)
etapa2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(etapa2)

RAIZ_REPO = Path(__file__).resolve().parents[3]
ENTORNO = {"python": "3.12.10", "torch": "2.14.1", "gpu": None, "plataforma": "local",
           "commit": "abc1234", "dirty": False, "timm": "1.0.30"}  # fmt: skip
LECHUGAS = {"LI-001": "iceberg", "LI-002": "iceberg", "LI-003": "iceberg",
            "LB-001": "batavia", "LB-002": "batavia", "LB-003": "batavia"}  # fmt: skip
SESION = {"LI-001": "piloto", "LB-001": "piloto", "LI-002": "tanda1", "LB-002": "tanda1",
          "LI-003": "tanda1", "LB-003": "tanda1"}  # fmt: skip
VISTA = {"C": "cenital", "F": "lateral_a", "G": "lateral_b", "B": "base"}
TOMAS = {x: [("0", "CFGB"), ("4", "CFGB")] for x in LECHUGAS}
TOMAS["LB-001"] = [("0", "CFGB"), ("4", "FGB")]  # toma incompleta
TOMAS["LI-002"] = [("0", "CFGB"), ("4", "CFGB"), ("48h", "CFGB")]
REF_GLOBAL = {"0": "ACCEPT", "4": "REVIEW", "48h": "NON-CONFORMING"}


def _etiquetas(estado: str, letra: str) -> dict:
    """Referencia de una foto: estado 0 sana; 4 con hojas_ext dañadas; 48h con ROT_DECAY."""
    etiquetas = {g: e[0] for g, e in GROUPS.items()}
    if letra != "B":
        etiquetas["corte"] = NO_VISIBLE
    else:
        etiquetas["daño_fisico"] = NO_VISIBLE
    if estado == "4":
        etiquetas["hojas_ext"] = "OUTER_DAMAGE_LIGHT"
    if estado == "48h":
        etiquetas["daño_bio"] = "ROT_DECAY"
    return etiquetas


def _fotos():
    for lechuga, tomas in TOMAS.items():
        for estado, vistas in tomas:
            for letra in vistas:
                yield lechuga, estado, letra, f"{lechuga}_{estado}_{letra}"


def _filas_dataset() -> list[dict]:
    filas = [f for f in etapa2.filas_sinteticas() if f["fuente"] != "propio"]
    for numero, (lechuga, estado, letra, image_id) in enumerate(_fotos(), start=1):
        fila = etapa2._fila("propio", numero, "cv", lechuga, _etiquetas(estado, letra),
                            VISTA[letra])  # fmt: skip
        fila["imagen_origen"] = f"{image_id}.jpg"
        filas.append(fila)
    return filas


def _escribir_jpg(ruta: Path, gris: int) -> None:
    correcto, datos = cv2.imencode(".jpg", np.full((60, 80, 3), gris, dtype=np.uint8))
    assert correcto
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(datos.tobytes())


def _exp008(raiz: Path, folds: dict, quitar: tuple[str, str] | None = None) -> None:
    """Predicciones de "exp008": grupos = referencia y salida global siempre ACCEPT."""
    pliegue_de = {x: p["pliegue"] for p in folds["pliegues"] for x in p["prueba"]}
    fotos, tomas = [], []
    for lechuga, estado, letra, image_id in _fotos():
        etiquetas = _etiquetas(estado, letra)
        fotos.append({"pliegue": pliegue_de[lechuga], "image_id": image_id, "lechuga_id": lechuga,
                      "estado": estado, "vista": VISTA[letra],
                      **etiquetas, **{f"{g}_ref": v for g, v in etiquetas.items()}})  # fmt: skip
    for lechuga, lista in TOMAS.items():
        for estado, _ in lista:
            if (lechuga, estado) == quitar:
                continue
            etiquetas = _etiquetas(estado, "C")
            tomas.append({"pliegue": pliegue_de[lechuga], "lechuga_id": lechuga, "estado": estado,
                          **etiquetas, **{f"{g}_ref": v for g, v in etiquetas.items()},
                          "salida_global": "ACCEPT", "salida_global_ref": REF_GLOBAL[estado]})
    carpeta = raiz / "runs" / "exp008"
    carpeta.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fotos).to_csv(carpeta / "predicciones_foto.csv", index=False, encoding="utf-8")
    pd.DataFrame(tomas).to_csv(carpeta / "predicciones_toma.csv", index=False, encoding="utf-8")
    (carpeta / "folds.json").write_text(json.dumps(folds), encoding="utf-8")


def _preparar_raiz(raiz: Path, cambios: dict | None = None, *, quitar=None) -> Path:
    for relativa in ("configs/datasets/propio_tanda1.yaml", "configs/salida_global.yaml",
                     "configs/eval/pipeline_lechuga.yaml"):  # fmt: skip
        destino = raiz / relativa
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RAIZ_REPO / relativa, destino)
    etapa2.escribir_dataset(raiz / "data" / "processed" / "etapa2_v2", _filas_dataset())
    filas = []
    for gris, (lechuga, estado, letra, image_id) in enumerate(_fotos()):
        _escribir_jpg(raiz / "entradas" / SESION[lechuga] / f"{image_id}.jpg", 20 + 3 * gris)
        filas.append({"image_id": image_id, "fuente": "propio", "lechuga_id": lechuga,
                      "vista": VISTA[letra], "sesion": SESION[lechuga],
                      "variedad": LECHUGAS[lechuga], **_etiquetas(estado, letra)})  # fmt: skip
    pd.DataFrame(filas).to_csv(raiz / "data" / "metadata.csv", index=False, encoding="utf-8")
    _exp008(raiz, crear_folds(LECHUGAS, 3, 42, ["LI-002"]), quitar)

    config = yaml.safe_load((RAIZ_REPO / "configs" / "train" / "revisor_b.yaml")
                            .read_text(encoding="utf-8"))  # fmt: skip
    config["extraccion"].update(batch_size=4, dispositivo="cpu")
    config["patchcore"]["coreset_proporcion"] = 0.25
    config["patchcore"]["coreset_dim_proyeccion"] = 3
    config["mapas"]["fotos_mosaico"] = 6
    config["exp008"]["carpeta"] = "runs/exp008"
    config["validacion_cruzada"].update(k=3, folds_de="runs/exp008/folds.json", smoke_tomas=1,
                                        entradas=["entradas/piloto", "entradas/tanda1"])
    for clave, valor in (cambios or {}).items():
        *padres, hoja = clave.split(".")
        destino = config
        for nombre in padres:
            destino = destino[nombre]
        destino[hoja] = valor
    ruta = raiz / "revisor_b.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return ruta


class _Detectores:
    def __init__(self):
        self.cargas = 0

    def __call__(self, config, raiz):
        self.cargas += 1
        return Modelo(lambda imagen: [Detection(box=(5, 5, 70, 50), score=0.9)], 0.0)


class _Extractores:
    def __init__(self, fabrica):
        self.fabrica, self.cargas = fabrica, 0

    def __call__(self, *args):
        self.cargas += 1
        return self.fabrica(*args)


def _prohibido(*args, **kwargs):
    raise AssertionError("no debería cargarse ningún modelo")


def _correr(raiz, ruta, extractor, *, exp_id="revB", detectores=None, **kw):
    return ejecutar_cv_revisor_b(cargar_config_revisor_b(ruta), exp_id, raiz=raiz,
                                 crear_extractor=kw.pop("crear_extractor", extractor),
                                 fabricas={"detector": detectores or _Detectores()},
                                 entorno=lambda: dict(ENTORNO), **kw)  # fmt: skip


def _leer(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ejecucion(tmp_path_factory, extractor_simulado):
    raiz = tmp_path_factory.mktemp("revB")
    ruta = _preparar_raiz(raiz)
    detectores, extractores = _Detectores(), _Extractores(extractor_simulado)
    resumen = _correr(raiz, ruta, extractores, detectores=detectores)
    return raiz, ruta, resumen, detectores, extractores


# --- La CV completa -----------------------------------------------------------------------


def test_escribe_las_salidas_y_cada_lechuga_una_vez(ejecucion):
    raiz, _, resumen, detectores, extractores = ejecucion
    estado = raiz / "runs" / "revB"
    for nombre in ("resumen_cv.json", "tabla_cv.md", "predicciones_foto.csv",
                   "predicciones_toma.csv", "folds.json", "huellas.json", "config_usada.yaml",
                   "umbrales.json", "mapas/mosaico_calor.jpg"):  # fmt: skip
        assert (estado / nombre).is_file(), nombre
    folds = _leer(estado / "folds.json")
    assert folds == _leer(raiz / "runs" / "exp008" / "folds.json")  # el reparto de exp008
    fotos, tomas = juntar_pliegues(estado, folds)
    assert len(tomas) == sum(len(t) for t in TOMAS.values())
    assert set(fotos["vista"]) == {"cenital", "lateral_a", "lateral_b"}  # la base no se puntúa
    assert len(fotos) == sum(len(v.replace("B", "")) for t in TOMAS.values() for _, v in t)
    assert _leer(estado / "resumen_cv.json") == resumen
    assert detectores.cargas == 1 and extractores.cargas == 1
    for pliegue in folds["pliegues"]:
        carpeta = estado / f"pliegue_{pliegue['pliegue']}"
        assert pliegue_hecho(carpeta)
        umbrales = _leer(carpeta / "umbrales.json")
        assert set(umbrales) == {"iceberg", "batavia"}
        for tipo, u in umbrales.items():
            assert u["modo"] == "lechuga" and len(u["lechugas"]) == 2
            assert not set(u["lechugas"]) & set(pliegue["prueba"])
            assert set(u["lechugas"]) <= set(pliegue["train"])
            assert u["banco"]["parches"] < u["banco"]["parches_antes"]
            assert u["umbral"] > 0


def test_la_toma_es_anomala_si_alguna_vista_supera_el_umbral(ejecucion):
    raiz, _, _, _, _ = ejecucion
    estado = raiz / "runs" / "revB"
    fotos = pd.read_csv(estado / "predicciones_foto.csv", dtype=str, keep_default_na=False)
    tomas = pd.read_csv(estado / "predicciones_toma.csv", dtype=str, keep_default_na=False)
    for toma in tomas.to_dict("records"):
        suyas = fotos[(fotos["lechuga_id"] == toma["lechuga_id"])
                      & (fotos["estado"] == toma["estado"])]  # fmt: skip
        assert toma["anomala"] == str(int((suyas["anomala"] == "1").any()))
        assert float(toma["normalizada"]) == pytest.approx(suyas["normalizada"].astype(float).max())
        assert toma["salida_combinada"] == combinar_salida(toma["salida_exp008"],
                                                           toma["anomala"] == "1")  # fmt: skip
    for foto in fotos.to_dict("records"):
        assert foto["anomala"] == str(int(float(foto["puntuacion"]) > float(foto["umbral"])))


def test_resumen_deteccion_rot_decay_y_techo(ejecucion):
    _, _, resumen, _, _ = ejecucion
    tomas = sum(len(t) for t in TOMAS.values())
    assert resumen["deteccion_toma"]["total"]["n"] == tomas
    assert resumen["deteccion_toma"]["total"]["positivos"] == tomas - len(LECHUGAS)
    assert set(resumen["deteccion_toma"]["por_defecto"]) == {"hojas_ext", "ROT_DECAY"}
    assert "nota" in resumen["deteccion_foto"]
    assert [(t["lechuga_id"], t["estado"]) for t in resumen["rot_decay_tomas"]] == [
        ("LI-002", "48h")]  # fmt: skip
    techo = resumen["combinacion"]["techo"]["todas"]
    assert techo["accept_exp008"] == tomas and techo["accept_ref_accept"] == len(LECHUGAS)
    assert techo["accept_ref_peor"] == tomas - len(LECHUGAS)
    assert set(resumen["combinacion"]["techo"]) == {"todas", "piloto", "tanda1", "batavia",
                                                    "iceberg"}  # fmt: skip
    sin = resumen["combinacion"]["exp008"]["todas"]["gravedad"]
    con = resumen["combinacion"]["combinada"]["todas"]["gravedad"]
    assert con["rebajan"] <= sin["rebajan"] and sin["suben"] == 0
    assert resumen["registro"]["metrica_principal"] == "auroc_deteccion_toma"
    assert resumen["extractor"]["licencia"] == "bsd-3-clause"
    assert len(resumen["mosaico"]["fotos"]) == 6
    tabla = (ejecucion[0] / "runs" / "revB" / "tabla_cv.md").read_text(encoding="utf-8")
    assert tabla.index("Detección por toma") < tabla.index("Detección por foto")
    assert "Techo de la regla" in tabla and "Tomas con ROT_DECAY" in tabla


def test_las_salidas_no_tienen_rutas_absolutas_ni_usuario(ejecucion):
    raiz, _, _, _, _ = ejecucion
    for ruta in (raiz / "runs" / "revB").rglob("*"):
        if ruta.suffix in (".json", ".csv", ".md", ".yaml"):
            texto = ruta.read_text(encoding="utf-8")
            assert not contiene_ruta_absoluta(texto) and not contiene_usuario(texto), ruta


def test_reanudar_una_cv_completa_no_carga_ningun_modelo(ejecucion):
    raiz, ruta, resumen, _, _ = ejecucion
    otra = _correr(raiz, ruta, _prohibido, detectores=_prohibido)
    assert otra["deteccion_toma"] == resumen["deteccion_toma"]


# --- Sin fuga -------------------------------------------------------------------------------


def test_ningun_banco_tiene_lechugas_de_prueba(tmp_path, extractor_simulado, monkeypatch):
    ruta = _preparar_raiz(tmp_path)
    actual, bancos = {}, []
    real_banco, real_pliegue = modulo.construir_banco, modulo._hacer_pliegue

    def espia_banco(mapas, lechugas, opciones):
        bancos.append((actual["prueba"], set(lechugas)))
        return real_banco(mapas, lechugas, opciones)

    def espia_pliegue(config, pliegue, *args, **kwargs):
        actual["prueba"] = set(pliegue["prueba"])
        return real_pliegue(config, pliegue, *args, **kwargs)

    monkeypatch.setattr(modulo, "construir_banco", espia_banco)
    monkeypatch.setattr(modulo, "_hacer_pliegue", espia_pliegue)
    _correr(tmp_path, ruta, extractor_simulado)
    # Por pliegue y tipo: 2 bancos dejando una fuera (1 lechuga cada uno) y el final (2).
    assert len(bancos) == 3 * 2 * 3
    assert all(not prueba & lechugas for prueba, lechugas in bancos)
    assert sorted(len(lechugas) for _, lechugas in bancos).count(1) == 12


# --- exp008, smoke y errores ----------------------------------------------------------------


def test_exp008_con_otras_tomas_da_error_antes_de_cargar_nada(tmp_path):
    ruta = _preparar_raiz(tmp_path, quitar=("LB-002", "4"))
    with pytest.raises(ValueError, match="exp008 no tiene: LB-002 4"):
        _correr(tmp_path, ruta, _prohibido, detectores=_prohibido)


def test_sin_exp008_da_error(tmp_path):
    ruta = _preparar_raiz(tmp_path, {"exp008.carpeta": "runs/otra"})
    with pytest.raises(FileNotFoundError, match="exp008.carpeta"):
        _correr(tmp_path, ruta, _prohibido, detectores=_prohibido)


def test_smoke_hace_un_pliegue_y_una_toma(tmp_path, extractor_simulado):
    ruta = _preparar_raiz(tmp_path)
    resumen = _correr(tmp_path, ruta, extractor_simulado, smoke=True)
    estado = tmp_path / "runs" / "revB"
    assert pliegue_hecho(estado / "pliegue_1") and not (estado / "pliegue_2").exists()
    assert len(pd.read_csv(estado / "pliegue_1" / "predicciones_toma.csv")) == 1
    assert resumen["smoke"] and any("smoke" in a for a in resumen["avisos"])
    assert resumen["combinacion"]["techo"]["todas"]["tomas"] == 1


def test_main_errores_con_codigo_1(tmp_path, extractor_simulado, capsys):
    ruta = _preparar_raiz(tmp_path)
    inyecciones = {"crear_extractor": extractor_simulado, "entorno": lambda: dict(ENTORNO),
                   "fabricas": {"detector": _Detectores()}}  # fmt: skip
    base = ["--config", str(ruta), "--raiz", str(tmp_path)]
    assert main([*base, "--exp-id", "revB", "--smoke"], **inyecciones) == 0
    assert main([*base, "--exp-id", "mal/id"], **inyecciones) == 1
    assert main([*base, "--exp-id", "otro", "--extractor", "clip"], **inyecciones) == 1
    error = capsys.readouterr().err
    assert "exp-id" in error and "clip" in error and not contiene_ruta_absoluta(error)
