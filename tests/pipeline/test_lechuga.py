"""Pruebas de src/pipeline/lechuga.py de extremo a extremo, con modelos simulados.

Nada usa pesos ni fotos reales. La "raíz" es ``tmp_path``: allí se copian el YAML de la tanda 1
(nombres, vistas y visibilidad) y la tabla de salida global, y se escriben fotos sintéticas de un
solo gris. El detector y el clasificador falsos reconocen cada foto por su gris:

- el detector devuelve una caja fija, salvo para ``GRIS_SIN_CAJA`` (ninguna detección);
- el clasificador devuelve las seis etiquetas OK, con los cambios de ``PREDICCIONES[gris]``.
"""

import json
import shutil
import struct
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from src.config import load_config
from src.data.schema import GROUPS, NO_VISIBLE
from src.experimentos.privacidad import contiene_ruta_absoluta
from src.pipeline.config_lechuga import cargar_config_pipeline
from src.pipeline.lechuga import (
    COLUMNAS_FOTO,
    COLUMNAS_TOMA,
    Modelo,
    ejecutar,
    generar_tabla_md,
    main,
)
from src.pipeline.metricas_lechuga import metricas_global, metricas_grupos
from src.pipeline.types import Detection

RAIZ_REPO = Path(__file__).resolve().parents[2]
ANCHO, ALTO = 120, 100
CAJA = (10, 10, 90, 70)
GRIS_SIN_CAJA = 150

# Foto -> gris. Dos tomas: LI-003 en estado 5 (completa) y LB-003 en estado 0 (sin base).
FOTOS = {
    "LI-003_5_C": 40, "LI-003_5_F": 60, "LI-003_5_G": 80, "LI-003_5_B": 100,
    "LB-003_0_C": 120, "LB-003_0_F": 140, "LB-003_0_G": GRIS_SIN_CAJA,
}  # fmt: skip

# Gris -> cambios sobre las seis etiquetas OK (lo que "predice" el clasificador falso).
PREDICCIONES = {
    40: {"daño_fisico": "TORN_LEAF", "corte": "ROOT_REMAINS"},  # cenital: el corte no se ve
    60: {"hojas_ext": "OUTER_DAMAGE_LIGHT"},
    100: {"corte": "CUT_OK", "daño_fisico": "BRUISE_CRUSH"},  # base: el daño físico no se ve
}


def _ok(**cambios) -> dict[str, str]:
    return {**{g: e[0] for g, e in GROUPS.items()}, **cambios}


def _gris(imagen: np.ndarray) -> int:
    return int(round(float(imagen.mean())))


class _Detector:
    """Detector falso: guarda el tamaño de cada imagen que recibe."""

    def __init__(self):
        self.tamanos = []

    def __call__(self, imagen):
        self.tamanos.append(imagen.shape)
        if _gris(imagen) == GRIS_SIN_CAJA:
            return []
        return [Detection(box=(5, 5, 20, 20), score=0.3), Detection(box=CAJA, score=0.9)][::-1]


def _clasificar(recortes):
    """Clasificador falso: la etiqueta elegida con probabilidad 0,8 y el resto a partes iguales."""
    salidas = []
    for recorte in recortes:
        etiquetas = _ok(**PREDICCIONES.get(_gris(recorte), {}))
        salida = {}
        for grupo, validas in GROUPS.items():
            resto = 0.2 / (len(validas) - 1)
            salida[grupo] = {
                "etiqueta": etiquetas[grupo],
                "probabilidades": {e: (0.8 if e == etiquetas[grupo] else resto) for e in validas},
            }
        salidas.append(salida)
    return salidas


def _fabricas(detector=None):
    detector = detector or _Detector()
    return {
        "detector": lambda config, raiz: Modelo(detector, 1.5),
        "clasificador": lambda config, raiz: Modelo(_clasificar, 0.5),
    }


def _fabricas_prohibidas():
    def prohibida(config, raiz):
        raise AssertionError("no debería cargarse ningún modelo")

    return {"detector": prohibida, "clasificador": prohibida}


def _reloj():
    """Reloj simulado: cada llamada avanza un milisegundo."""
    estado = {"t": 0.0}

    def reloj():
        estado["t"] += 0.001
        return estado["t"]

    return reloj


def _entorno():
    return {"commit": "abc1234", "dirty": False, "device": "cpu"}


# --- Preparación de la raíz sintética ------------------------------------------------------


def _escribir_jpg(ruta: Path, gris: int, ancho=ANCHO, alto=ALTO, orientacion=None) -> None:
    """JPEG de un solo gris; con ``orientacion`` lleva un EXIF mínimo con esa orientación."""
    imagen = np.full((alto, ancho, 3), gris, dtype=np.uint8)
    correcto, datos = cv2.imencode(".jpg", imagen)
    assert correcto
    datos = datos.tobytes()
    if orientacion is not None:
        entrada = struct.pack("<HHIHH", 0x0112, 3, 1, orientacion, 0)
        tabla = struct.pack("<H", 1) + entrada + struct.pack("<I", 0)
        carga = b"Exif\x00\x00" + b"II*\x00" + struct.pack("<I", 8) + tabla
        segmento = b"\xff\xe1" + struct.pack(">H", len(carga) + 2) + carga
        fin_app0 = 4 + struct.unpack(">H", datos[4:6])[0]
        datos = datos[:fin_app0] + segmento + datos[fin_app0:]
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(datos)


def _referencia_li003() -> list[dict]:
    """Referencia de las cuatro fotos de LI-003 estado 5 (LB-003 no tiene)."""
    base = _ok(daño_fisico="TORN_LEAF")  # hojas_ext OK: la F del modelo (LIGHT) es un fallo
    filas = []
    for letra, vista in (("C", "cenital"), ("F", "lateral_a"), ("G", "lateral_b"), ("B", "base")):
        etiquetas = dict(base)
        if letra != "B":
            etiquetas["corte"] = NO_VISIBLE
        else:
            etiquetas["daño_fisico"] = NO_VISIBLE
        filas.append({"image_id": f"LI-003_5_{letra}", "fuente": "propio", "lechuga_id": "LI-003",
                      "vista": vista, **etiquetas})  # fmt: skip
    return filas


@pytest.fixture
def raiz(tmp_path):
    """Raíz sintética con YAML del pipeline, reglas, tabla, fotos y referencia."""
    for relativa in ("configs/datasets/propio_tanda1.yaml", "configs/salida_global.yaml"):
        destino = tmp_path / relativa
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RAIZ_REPO / relativa, destino)
    config = load_config(RAIZ_REPO / "configs" / "eval" / "pipeline_lechuga.yaml")
    config["salida"]["mosaico_lado_px"] = 400
    (tmp_path / "pipeline.yaml").write_text(yaml.safe_dump(config, allow_unicode=True),
                                            encoding="utf-8")  # fmt: skip
    for nombre, gris in FOTOS.items():
        _escribir_jpg(tmp_path / "entrada" / f"{nombre}.jpg", gris)
    (tmp_path / "data").mkdir()
    pd.DataFrame(_referencia_li003()).to_csv(tmp_path / "data" / "metadata.csv", index=False,
                                             encoding="utf-8")  # fmt: skip
    return tmp_path


def _recortes(raiz: Path, filas: list[dict]) -> None:
    ruta = raiz / "data" / "processed" / "etapa2_v1" / "recortes.csv"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    columnas = ["recorte_id", "fuente", "imagen_origen", "lechuga_id"]
    pd.DataFrame(filas, columns=columnas).to_csv(ruta, index=False, encoding="utf-8")


def _ejecutar(raiz: Path, exp_id="prueba", detector=None, **opciones) -> dict:
    config = cargar_config_pipeline(raiz / "pipeline.yaml")
    return ejecutar(config, raiz / "entrada", exp_id, raiz=raiz, fabricas=_fabricas(detector),
                    entorno=_entorno, reloj=_reloj(), **opciones)  # fmt: skip


def _csv(ruta: Path) -> pd.DataFrame:
    return pd.read_csv(ruta, dtype=str, keep_default_na=False, encoding="utf-8")


# --- De extremo a extremo ------------------------------------------------------------------


def test_crea_las_cinco_salidas(raiz):
    _ejecutar(raiz)
    carpeta = raiz / "runs" / "prueba"
    for nombre in ("predicciones_foto.csv", "predicciones_toma.csv", "resumen.json", "tabla.md"):
        assert (carpeta / nombre).is_file()
    mosaicos = sorted(p.name for p in (carpeta / "mosaicos").iterdir())
    assert mosaicos == ["LB-003_0.jpg", "LI-003_5.jpg"]
    assert list(_csv(carpeta / "predicciones_foto.csv").columns) == list(COLUMNAS_FOTO)
    assert list(_csv(carpeta / "predicciones_toma.csv").columns) == list(COLUMNAS_TOMA)


def test_por_foto_caja_visibilidad_y_sin_deteccion(raiz):
    resumen = _ejecutar(raiz)
    fotos = _csv(raiz / "runs" / "prueba" / "predicciones_foto.csv").set_index("image_id")
    # Orden determinista: LB antes que LI, y las vistas en C, F, G, B.
    assert list(fotos.index) == ["LB-003_0_C", "LB-003_0_F", "LB-003_0_G", "LI-003_5_C",
                                 "LI-003_5_F", "LI-003_5_G", "LI-003_5_B"]  # fmt: skip
    c = fotos.loc["LI-003_5_C"]
    assert (c["origen_caja"], c["confianza"]) == ("rfdetr", "0.9")
    assert [c[k] for k in ("caja_x1", "caja_y1", "caja_x2", "caja_y2")] == ["10", "10", "90", "70"]
    assert c["corte"] == NO_VISIBLE and c["corte_modelo"] == "ROOT_REMAINS"
    assert c["daño_fisico"] == "TORN_LEAF" and c["daño_fisico_prob"] == "0.8"
    assert fotos.loc["LI-003_5_B", "daño_fisico"] == NO_VISIBLE
    assert fotos.loc["LI-003_5_B", "corte"] == "CUT_OK"
    sin = fotos.loc["LB-003_0_G"]
    assert sin["origen_caja"] == "imagen_entera" and sin["caja_x1"] == "" and sin["confianza"] == ""
    assert any("LB-003_0_G" in a and "imagen entera" in a for a in resumen["avisos"])
    assert fotos.loc["LI-003_5_C", "corte_ref"] == NO_VISIBLE
    assert fotos.loc["LB-003_0_C", "corte_ref"] == ""  # sin referencia


def test_por_toma_regla_de_la_mas_grave_y_salida_global(raiz):
    resumen = _ejecutar(raiz)
    tomas = _csv(raiz / "runs" / "prueba" / "predicciones_toma.csv").set_index("lechuga_id")
    li = tomas.loc["LI-003"]
    assert li["estado"] == "5" and li["vistas"] == "CFGB" and li["completa"] == "True"
    assert (li["corte"], li["corte_vista"]) == ("CUT_OK", "B")
    assert (li["daño_fisico"], li["daño_fisico_vista"]) == ("TORN_LEAF", "C")  # BRUISE de B no ve
    assert (li["hojas_ext"], li["hojas_ext_vista"], li["hojas_ext_prob"]) == (
        "OUTER_DAMAGE_LIGHT", "F", "0.8")  # fmt: skip
    assert li["salida_global"] == "REVIEW"
    assert li["salida_global_ref"] == "REVIEW"
    lb = tomas.loc["LB-003"]
    assert lb["completa"] == "False" and lb["vistas"] == "CFG"
    assert (lb["corte"], lb["corte_vista"], lb["corte_prob"]) == (NO_VISIBLE, "", "")
    assert lb["salida_global"] == "REVIEW"  # NO_VISIBLE cuenta como REVIEW
    assert lb["salida_global_ref"] == ""
    assert resumen["entrada"]["tomas_incompletas"] == [
        {"lechuga": "LB-003", "estado": "0", "faltan": ["B"]}
    ]
    assert resumen["salida_global"] == {"ACCEPT": 0, "REVIEW": 2, "NON-CONFORMING": 0}


def test_metricas_con_referencia(raiz):
    resumen = _ejecutar(raiz)
    assert resumen["referencia"] == {
        "archivo": "data/metadata.csv", "fotos_con_referencia": 4, "fotos_sin_referencia": 3,
        "tomas_con_referencia": 1, "tomas_sin_referencia": 1,
    }  # fmt: skip
    por_foto = resumen["metricas"]["por_foto"]
    assert por_foto["corte"]["n"] == 1  # solo la base ve el corte
    assert por_foto["corte"]["exactitud_equilibrada"] == 1.0
    assert por_foto["hojas_ext"]["n"] == 4
    assert por_foto["hojas_ext"]["exactitud_equilibrada"] == 0.75  # F dice LIGHT y era OK
    assert por_foto["daño_fisico"]["n"] == 3
    por_toma = resumen["metricas"]["por_toma"]
    assert por_toma["hojas_ext"]["n"] == 1
    assert por_toma["hojas_ext"]["exactitud_equilibrada"] == 0.0
    glob = resumen["metricas"]["salida_global_toma"]
    assert glob["n"] == 1 and glob["matriz"][1][1] == 1


def test_sin_referencia_no_hay_metricas(raiz):
    config = load_config(raiz / "pipeline.yaml")
    config["referencia"] = None
    (raiz / "pipeline.yaml").write_text(yaml.safe_dump(config, allow_unicode=True),
                                        encoding="utf-8")  # fmt: skip
    resumen = _ejecutar(raiz)
    assert resumen["metricas"] is None and resumen["referencia"] is None
    assert "Sin referencia" in (raiz / "runs" / "prueba" / "tabla.md").read_text(encoding="utf-8")


def test_referencia_que_no_casa_con_el_nombre_da_error_sin_cargar_modelos(raiz):
    filas = _referencia_li003()
    filas[0]["vista"] = "base"
    pd.DataFrame(filas).to_csv(raiz / "data" / "metadata.csv", index=False, encoding="utf-8")
    config = cargar_config_pipeline(raiz / "pipeline.yaml")
    with pytest.raises(ValueError, match="LI-003_5_C"):
        ejecutar(config, raiz / "entrada", "x", raiz=raiz, fabricas=_fabricas_prohibidas(),
                 entorno=_entorno)  # fmt: skip


def test_latencia_por_foto_y_por_lechuga(raiz):
    resumen = _ejecutar(raiz)
    fotos = _csv(raiz / "runs" / "prueba" / "predicciones_foto.csv")
    tomas = _csv(raiz / "runs" / "prueba" / "predicciones_toma.csv").set_index("lechuga_id")
    for lechuga in ("LI-003", "LB-003"):
        suma = fotos[fotos["lechuga_id"] == lechuga]["ms_total"].astype(float).sum()
        assert float(tomas.loc[lechuga, "latencia_ms"]) == pytest.approx(suma)
    latencia = resumen["latencia"]
    assert latencia["por_foto"]["mediana_ms"] > 0
    assert latencia["por_lechuga"]["mediana_ms"] > latencia["por_foto"]["mediana_ms"]
    assert (latencia["carga_detector_s"], latencia["carga_clasificador_s"]) == (1.5, 0.5)
    assert set(latencia["etapas_mediana_ms"]) == {"detectar", "recortar", "clasificar"}
    assert latencia["repeticiones"] == 1 and latencia["calentamiento"] == 1


def test_resumen_sin_rutas_absolutas(raiz):
    _ejecutar(raiz)
    texto = (raiz / "runs" / "prueba" / "resumen.json").read_text(encoding="utf-8")
    assert not contiene_ruta_absoluta(texto)
    resumen = json.loads(texto)
    assert resumen["entrada"]["carpeta"] == "entrada"
    assert resumen["entorno"] == _entorno()
    assert resumen["config_usada"]["clasificador"]["pesos"].startswith("runs/")


def test_orientacion_exif_se_aplica(raiz):
    for foto in (raiz / "entrada").iterdir():
        foto.unlink()
    # Foto apaisada de 40x20 con EXIF "girar 90º": el detector debe recibirla ya vertical.
    _escribir_jpg(raiz / "entrada" / "LI-004_0_C.jpg", 90, ancho=40, alto=20, orientacion=6)
    detector = _Detector()
    _ejecutar(raiz, detector=detector)
    assert set(detector.tamanos) == {(40, 20, 3)}


# --- Orden de las tomas y --max-tomas ------------------------------------------------------


def test_max_tomas_toma_las_primeras_por_lechuga_y_estado(raiz):
    for foto in (raiz / "entrada").iterdir():
        foto.unlink()
    # Se crean desordenadas a propósito: el orden no puede depender del disco.
    for nombre in ("LI-003_100h_C", "LI-003_24h_C", "LI-003_5_C", "LI-003_0_C", "LB-004_8_C"):
        _escribir_jpg(raiz / "entrada" / f"{nombre}.jpg", 70)
    _ejecutar(raiz, exp_id="cuatro", max_tomas=4)
    tomas = _csv(raiz / "runs" / "cuatro" / "predicciones_toma.csv")
    # LB antes que LI; los estados del YAML en su orden (0 antes que 5) y después los <N>h
    # de menos a más horas (24h antes que 100h). La quinta (100h) queda fuera.
    assert list(zip(tomas["lechuga_id"], tomas["estado"], strict=True)) == [
        ("LB-004", "8"), ("LI-003", "0"), ("LI-003", "5"), ("LI-003", "24h"),
    ]  # fmt: skip
    resumen = json.loads((raiz / "runs" / "cuatro" / "resumen.json").read_text(encoding="utf-8"))
    assert resumen["entrada"]["tomas"] == 4 and resumen["entrada"]["max_tomas"] == 4


def test_max_tomas_invalido_da_error(raiz):
    with pytest.raises(ValueError, match="max-tomas"):
        _ejecutar(raiz, max_tomas=0)


# --- Fuga de datos -------------------------------------------------------------------------


def test_fuga_por_foto_y_por_lechuga(raiz):
    _recortes(raiz, [{"recorte_id": "propio_000001", "fuente": "propio",
                      "imagen_origen": "LI-003_5_C.jpg", "lechuga_id": "LI-003"}])  # fmt: skip
    resumen = _ejecutar(raiz)
    assert resumen["fuga"]["fotos_en_train"] == {"n": 1, "ids": ["LI-003_5_C"]}
    assert resumen["fuga"]["lechugas_en_train"] == {"n": 1, "ids": ["LI-003"]}
    fugas = [a for a in resumen["avisos"] if a.startswith("FUGA")]
    assert len(fugas) == 2
    assert "FUGA: 1 foto(s)" in (raiz / "runs" / "prueba" / "tabla.md").read_text(encoding="utf-8")


def test_fuga_solo_por_lechuga_con_otras_fotos(raiz):
    _recortes(raiz, [
        {"recorte_id": "propio_000001", "fuente": "propio", "imagen_origen": "LB-003_7_C.jpg",
         "lechuga_id": "LB-003"},
        # Una fila de otra fuente con el mismo nombre no cuenta.
        {"recorte_id": "yssp_000001", "fuente": "yssp", "imagen_origen": "LI-003_5_C.jpg",
         "lechuga_id": ""},
    ])  # fmt: skip
    resumen = _ejecutar(raiz)
    assert resumen["fuga"]["fotos_en_train"]["n"] == 0
    assert resumen["fuga"]["lechugas_en_train"] == {"n": 1, "ids": ["LB-003"]}
    fugas = [a for a in resumen["avisos"] if a.startswith("FUGA")]
    assert len(fugas) == 1 and "LB-003" in fugas[0] and "otras fotos" in fugas[0]


def test_sin_coincidencias_no_hay_aviso_de_fuga(raiz):
    _recortes(raiz, [{"recorte_id": "propio_000001", "fuente": "propio",
                      "imagen_origen": "LB-001_0_C.jpg", "lechuga_id": "LB-001"}])  # fmt: skip
    resumen = _ejecutar(raiz)
    assert resumen["fuga"]["fotos_en_train"]["n"] == 0
    assert resumen["fuga"]["lechugas_en_train"]["n"] == 0
    assert not [a for a in resumen["avisos"] if a.startswith("FUGA")]


def test_sin_recortes_csv_se_avisa_que_no_se_comprobo(raiz):
    resumen = _ejecutar(raiz)
    assert resumen["fuga"] is None
    assert any("no se ha comprobado la fuga" in a for a in resumen["avisos"])


# --- Errores antes de cargar modelos -------------------------------------------------------


def test_exp_id_repetido_no_pisa_nada(raiz):
    previa = raiz / "runs" / "prueba"
    previa.mkdir(parents=True)
    (previa / "nota.txt").write_text("anterior", encoding="utf-8")
    config = cargar_config_pipeline(raiz / "pipeline.yaml")
    with pytest.raises(ValueError, match="ya existe"):
        ejecutar(config, raiz / "entrada", "prueba", raiz=raiz, fabricas=_fabricas_prohibidas(),
                 entorno=_entorno)  # fmt: skip
    assert [p.name for p in previa.iterdir()] == ["nota.txt"]


def test_nombre_invalido_da_error_antes_de_cargar_modelos(raiz):
    _escribir_jpg(raiz / "entrada" / "foto_rara.jpg", 50)
    config = cargar_config_pipeline(raiz / "pipeline.yaml")
    with pytest.raises(ValueError, match="foto_rara.jpg"):
        ejecutar(config, raiz / "entrada", "x", raiz=raiz, fabricas=_fabricas_prohibidas(),
                 entorno=_entorno)  # fmt: skip
    assert not (raiz / "runs").exists()


def test_main_sin_pesos_da_error_con_ruta_relativa(raiz, capsys):
    codigo = main(["--config", str(raiz / "pipeline.yaml"), "--entrada", "entrada",
                   "--exp-id", "x", "--raiz", str(raiz)], entorno=_entorno)  # fmt: skip
    assert codigo == 1
    error = capsys.readouterr().err
    assert "runs/exp002-etapa1-rfdert-n/pesos/checkpoint_best_total.pth" in error
    assert not contiene_ruta_absoluta(error)
    assert not (raiz / "runs" / "x").exists()


def test_main_con_modelos_simulados(raiz):
    codigo = main(["--config", str(raiz / "pipeline.yaml"), "--entrada", "entrada",
                   "--exp-id", "cli", "--raiz", str(raiz), "--max-tomas", "1"],
                  fabricas=_fabricas(), entorno=_entorno, reloj=_reloj())  # fmt: skip
    assert codigo == 0
    assert len(_csv(raiz / "runs" / "cli" / "predicciones_toma.csv")) == 1


# --- tabla.md ------------------------------------------------------------------------------


def _resumen_fijo() -> dict:
    """Resumen mínimo con métricas calculadas a mano: dos fotos y una toma."""
    ok = _ok()
    fallo = _ok(corte="ROOT_REMAINS")
    metricas = {
        "por_foto": metricas_grupos([ok, ok], [ok, fallo]),
        "por_toma": metricas_grupos([ok], [fallo]),
        "salida_global_toma": metricas_global(["ACCEPT"], ["NON-CONFORMING"]),
    }
    latencia = {"mediana_ms": 10.0, "p90_ms": 12.0}
    return {
        "exp_id": "fijo",
        "entrada": {"carpeta": "entrada", "fotos": 2, "tomas": 1, "tomas_incompletas": []},
        "avisos": [],
        "metricas": metricas,
        "latencia": {"dispositivo": "cpu", "repeticiones": 1, "calentamiento": 1,
                     "por_foto": latencia, "por_lechuga": latencia, "carga_detector_s": 1.0,
                     "carga_clasificador_s": 0.5, "rss_mb": 900.0},  # fmt: skip
    }


def test_tabla_md_muestra_n_y_soporte_junto_a_cada_exactitud():
    tabla = generar_tabla_md(_resumen_fijo())
    fila_corte = next(linea for linea in tabla.splitlines() if linea.startswith("| corte |"))
    celdas = [c.strip() for c in fila_corte.strip("|").split("|")]
    soporte_foto = "CUT_OK: 2, STEM_TOO_LONG: 0, UNCLEAN_CUT: 0, ROOT_REMAINS: 0"
    soporte_toma = "CUT_OK: 1, STEM_TOO_LONG: 0, UNCLEAN_CUT: 0, ROOT_REMAINS: 0"
    assert celdas == ["corte", "0,500", "2", soporte_foto, "0,000", "1", soporte_toma]
    assert "| 0,000 | 1 | ACCEPT: 1, REVIEW: 0, NON-CONFORMING: 0 |" in tabla
    assert "| Por foto | 10,0 | 12,0 |" in tabla
    assert "NO_VISIBLE" not in fila_corte  # el soporte no lista la columna NO_VISIBLE
