"""Pipeline completo por lechuga: etapa 1 (RF-DETR) + etapa 2 (6 grupos) + decisión global.

Uso (desde la raíz del repositorio; ``--entrada`` es relativa a ella):
    python -m src.pipeline.lechuga --config configs/eval/pipeline_lechuga.yaml \
        --entrada data/raw/propio/tanda1 --exp-id <id> [--max-tomas N]

Qué hace, en lenguaje llano:

1. Lee los nombres de las fotos (``<lechuga>_<estado>_<vista>.jpg``, con las reglas del YAML de
   la ingesta) y las agrupa en *tomas* (una lechuga en un estado), ordenadas por lechuga y estado.
2. Por cada foto: la lee aplicando su orientación EXIF; RF-DETR da la caja de mayor confianza
   (si no hay ninguna, la imagen entera y un aviso); se recorta igual que en el dataset de la
   etapa 2 (margen, 512 px, JPEG 95); el clasificador da una etiqueta por grupo; y los grupos que
   esa vista no ve pasan a NO_VISIBLE (matriz de visibilidad).
3. Por cada toma: en cada grupo, la etiqueta más grave entre las vistas que lo ven
   (``src/pipeline/toma.py``) y, con esas seis, la salida global de ``aggregate``.
4. Si hay referencia (``metadata.csv``), métricas por grupo (por foto y por toma) y de la salida
   global por toma. Avisa si la entrada comparte fotos o lechugas con el entrenamiento.
5. Guarda en ``runs/<exp-id>/``: ``predicciones_foto.csv``, ``predicciones_toma.csv``,
   ``resumen.json`` (métricas, latencias en CPU, entorno), ``tabla.md`` y ``mosaicos/``.

Todo lo que puede fallar por los datos (nombres, referencia, exp-id repetido) se comprueba antes
de cargar los modelos, y la carpeta de la ejecución solo se crea al final.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from src.config import load_config
from src.data.dataset_etapa2 import mejor_deteccion
from src.data.propio import Foto, Reglas, _orden_toma, leer_fotos, validar_reglas
from src.data.publicos import leer_metadata
from src.data.recortes import recortar
from src.data.schema import GLOBAL_LEVELS, GROUPS
from src.eval.localizacion import _ID_EJECUCION, _escribir_json, entorno_evaluacion
from src.eval.metodos import cargar_rfdetr, predictor_rfdetr
from src.eval.metricas import resumen_latencia
from src.eval.salidas import escribir_csv, formato
from src.evaluation.aggregate import aggregate
from src.experimentos.privacidad import mostrar, sanear
from src.pipeline.config_lechuga import ConfigPipeline, cargar_config_pipeline
from src.pipeline.imagenes import decodificar_imagen, guardar_imagen, leer_imagen
from src.pipeline.metricas_lechuga import metricas_global, metricas_grupos
from src.pipeline.mosaico import VistaMosaico, crear_mosaico
from src.pipeline.toma import combinar_toma, etiquetas_visibles
from src.utils.profiling import medir, rss_mb, validar_repeticiones

RAIZ = Path(__file__).resolve().parents[2]
CONFIG_POR_DEFECTO = RAIZ / "configs" / "eval" / "pipeline_lechuga.yaml"

_DECIMALES_PROB = 4
_DECIMALES_MS = 3
_ETAPAS = ("detectar", "recortar", "clasificar")

COLUMNAS_FOTO = (
    "image_id", "lechuga_id", "estado", "vista", "origen_caja",
    "caja_x1", "caja_y1", "caja_x2", "caja_y2", "confianza",
    *(c for g in GROUPS for c in (g, f"{g}_modelo", f"{g}_prob", f"{g}_ref")),
    "ms_detectar", "ms_recortar", "ms_clasificar", "ms_total",
)  # fmt: skip
COLUMNAS_TOMA = (
    "lechuga_id", "estado", "vistas", "completa",
    *(c for g in GROUPS for c in (g, f"{g}_prob", f"{g}_vista", f"{g}_ref")),
    "salida_global", "etiquetas_provisionales", "salida_global_ref", "latencia_ms",
)  # fmt: skip


# --- Modelos -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Modelo:
    """Un modelo ya cargado: su función de predicción y cuánto tardó en cargarse (segundos).

    Detector: ``predecir(imagen_BGR) -> list[Detection]`` (de mayor a menor confianza).
    Clasificador: ``predecir([recortes_BGR]) -> [{grupo: {"etiqueta", "probabilidades"}}]``.
    """

    predecir: Callable
    tiempo_carga_s: float | None


def _pesos(config_ruta: str, raiz: Path, que: str) -> Path:
    ruta = raiz / config_ruta
    if not ruta.is_file():
        raise FileNotFoundError(f"No existen los pesos del {que}: {config_ruta}")
    return ruta


def crear_detector(config: ConfigPipeline, raiz: Path) -> Modelo:
    """RF-DETR con los pesos de exp002, ejecutado con el umbral del YAML (como en la v2-01)."""
    ruta = _pesos(config.detector_pesos, raiz, "detector")
    inicio = time.perf_counter()
    modelo = cargar_rfdetr(ruta, config.dispositivo)
    carga = time.perf_counter() - inicio
    return Modelo(predictor_rfdetr(modelo, config.detector_umbral), carga)


def crear_clasificador(config: ConfigPipeline, raiz: Path) -> Modelo:
    """El clasificador de la etapa 2 (``mejor.pt`` de exp004). torch solo se importa aquí."""
    from src.train.etapa2.modelo import cargar_modelo, predecir

    ruta = _pesos(config.clasificador_pesos, raiz, "clasificador")
    inicio = time.perf_counter()
    modelo = cargar_modelo(ruta, config.dispositivo)
    carga = time.perf_counter() - inicio
    return Modelo(lambda recortes: predecir(modelo, recortes, tamano_lote=1), carga)


FABRICAS: dict[str, Callable[[ConfigPipeline, Path], Modelo]] = {
    "detector": crear_detector,
    "clasificador": crear_clasificador,
}


# --- Entrada, referencia y fuga ------------------------------------------------------------


def ordenar_tomas(fotos: Sequence[Foto], reglas: Reglas) -> dict[tuple[str, str], list[Foto]]:
    """Agrupa las fotos por toma, en un orden que no depende de cómo lista el disco los archivos.

    En lenguaje llano: la clave es la misma que usa la ingesta (``_orden_toma``): por lechuga;
    dentro, los estados en el orden del YAML y detrás los ``<N>h`` de menos a más horas (24h antes
    que 100h). Las fotos de cada toma van en el orden de las vistas del YAML (C, F, G, B).
    """
    letras = list(reglas.vistas)
    tomas: dict[tuple[str, str], list[Foto]] = {}
    for foto in fotos:
        tomas.setdefault(foto.toma, []).append(foto)
    return {
        toma: sorted(tomas[toma], key=lambda f: letras.index(f.letra))
        for toma in sorted(tomas, key=_orden_toma(reglas))
    }


def leer_referencia(
    ruta: Path, fotos: Sequence[Foto], reglas: Reglas
) -> dict[str, dict[str, str]]:
    """Etiquetas de referencia de cada foto que tenga fila en ``metadata.csv`` (por ``image_id``).

    En lenguaje llano: se buscan las filas cuyo ``image_id`` es el nombre de la foto sin
    extensión. Una foto sin fila no tiene referencia (no es un error). Pero si la fila dice otra
    lechuga u otra vista que el nombre, algo está mal emparejado y se para.

    Errores (``ValueError``): faltan columnas, ``image_id`` repetido o datos que no casan.
    """
    tabla = leer_metadata(ruta)
    faltan = [c for c in ("image_id", "lechuga_id", "vista", *GROUPS) if c not in tabla.columns]
    if faltan:
        raise ValueError(f"A la referencia le faltan las columnas: {', '.join(faltan)}")
    ids = {f.image_id for f in fotos}
    filas = tabla[tabla["image_id"].isin(ids)]
    repetidos = sorted(set(filas["image_id"][filas["image_id"].duplicated()]))
    if repetidos:
        raise ValueError(f"image_id repetido en la referencia: {', '.join(repetidos)}")
    por_id = {fila["image_id"]: fila for fila in filas.to_dict("records")}
    errores = []
    for foto in fotos:
        fila = por_id.get(foto.image_id)
        if fila is None:
            continue
        vista = reglas.vistas[foto.letra]
        if fila["lechuga_id"] != foto.lechuga or fila["vista"] != vista:
            errores.append(
                f"{foto.image_id}: la referencia dice lechuga {fila['lechuga_id']!r} y vista "
                f"{fila['vista']!r}; el nombre, {foto.lechuga!r} y {vista!r}"
            )
    if errores:
        raise ValueError("La referencia no casa con los nombres:\n  - " + "\n  - ".join(errores))
    return {i: {g: fila[g] for g in GROUPS} for i, fila in por_id.items()}


def comprobar_fuga(ruta: Path, fuente: str, fotos: Sequence[Foto]) -> dict:
    """Fotos y lechugas de la entrada que ya estaban en el dataset de entrenamiento de exp004.

    En lenguaje llano: en ``recortes.csv`` (el dataset de la etapa 2) se miran las filas de la
    ``fuente`` propia. Se hacen dos comprobaciones por separado: por foto (``image_id`` = nombre
    de ``imagen_origen`` sin extensión) y por lechuga (``lechuga_id``). Que coincida una lechuga
    aunque las fotos sean otras (otro estado, otra sesión) también es una fuga: el modelo ya ha
    visto esa planta. Devuelve ``{"fotos_en_train": {"n", "ids"}, "lechugas_en_train": {...}}``.

    Error: ``ValueError`` si a ``recortes.csv`` le faltan columnas.
    """
    tabla = pd.read_csv(ruta, dtype=str, keep_default_na=False, encoding="utf-8")
    faltan = [c for c in ("fuente", "imagen_origen", "lechuga_id") if c not in tabla.columns]
    if faltan:
        raise ValueError(f"A {ruta.name} le faltan las columnas: {', '.join(faltan)}")
    propias = tabla[tabla["fuente"] == fuente]
    ids_train = {Path(n).stem for n in propias["imagen_origen"]}
    lechugas_train = set(propias["lechuga_id"]) - {""}
    fotos_comunes = sorted({f.image_id for f in fotos} & ids_train)
    lechugas_comunes = sorted({f.lechuga for f in fotos} & lechugas_train)
    return {
        "fotos_en_train": {"n": len(fotos_comunes), "ids": fotos_comunes},
        "lechugas_en_train": {"n": len(lechugas_comunes), "ids": lechugas_comunes},
    }


def avisos_de_fuga(fuga: Mapping) -> list[str]:
    """Un aviso por cada comprobación de fuga con coincidencias (por foto y por lechuga)."""
    avisos = []
    fotos, lechugas = fuga["fotos_en_train"], fuga["lechugas_en_train"]
    if fotos["n"]:
        avisos.append(
            f"FUGA: {fotos['n']} foto(s) de la entrada están en el dataset de entrenamiento: "
            "sus métricas no miden la generalización"
        )
    if lechugas["n"]:
        avisos.append(
            f"FUGA: {lechugas['n']} lechuga(s) de la entrada ({', '.join(lechugas['ids'])}) "
            "están en el dataset de entrenamiento, aunque sea con otras fotos"
        )
    return avisos


# --- Una foto ------------------------------------------------------------------------------


def pasar_por_jpeg(imagen: np.ndarray, calidad: int) -> np.ndarray:
    """La imagen tras codificarla en JPEG con ``calidad`` y decodificarla, todo en memoria.

    En lenguaje llano: los recortes del entrenamiento se guardaron en JPEG 95, que pierde algo de
    detalle; haciéndolo también aquí, el clasificador ve recortes como los que aprendió.
    """
    correcto, datos = cv2.imencode(".jpg", imagen, [cv2.IMWRITE_JPEG_QUALITY, int(calidad)])
    if not correcto:
        raise ValueError("No se pudo codificar el recorte en JPEG")
    return decodificar_imagen(datos, "recorte")


def procesar_foto(
    imagen: np.ndarray,
    letra: str,
    detector: Callable,
    clasificador: Callable,
    config: ConfigPipeline,
    reglas: Reglas,
    *,
    reloj: Callable[[], float] = time.perf_counter,
) -> dict:
    """Caja, recorte y etiquetas de una foto ya leída, con su latencia en milisegundos.

    En lenguaje llano: un "ciclo" es detectar, elegir la caja (``mejor_deteccion``; sin ninguna,
    la imagen entera), recortar como en la v2-01 y clasificar. Se repite ``calentamiento`` veces
    sin medir y ``repeticiones`` veces midiendo (como ``src/pipeline/run.py``); los ms de cada
    etapa son la mediana de las pasadas medidas y ``total`` la del ciclo completo. Leer el
    archivo no entra en la medida. Después, los grupos que la vista no ve pasan a NO_VISIBLE.

    Devuelve ``caja`` (esquinas, o ``None`` si se usó la imagen entera), ``confianza``,
    ``prediccion`` (la de ``predecir``), ``visibles`` (``{grupo: etiqueta o NO_VISIBLE}``) y ``ms``.
    """
    validar_repeticiones(config.repeticiones, config.calentamiento)
    alto, ancho = imagen.shape[:2]
    medidas: dict[str, list[float]] = {etapa: [] for etapa in _ETAPAS}
    ultimo: dict = {}

    def ciclo() -> None:
        antes = reloj()
        mejor = mejor_deteccion(detector(imagen), config.detector_umbral, ancho, alto)
        medio = reloj()
        medidas["detectar"].append((medio - antes) * 1000)
        if mejor is None:
            caja = (0, 0, ancho, alto)
        else:
            x1, y1, x2, y2 = mejor.box
            caja = (x1, y1, x2 - x1, y2 - y1)
        recorte = recortar(imagen, caja, config.recorte_margen, config.recorte_lado_px)
        if config.recorte_calidad_jpeg is not None:
            recorte = pasar_por_jpeg(recorte, config.recorte_calidad_jpeg)
        antes = reloj()
        medidas["recortar"].append((antes - medio) * 1000)
        prediccion = clasificador([recorte])[0]
        medidas["clasificar"].append((reloj() - antes) * 1000)
        ultimo.update(mejor=mejor, prediccion=prediccion)

    total = medir(ciclo, config.repeticiones, config.calentamiento, reloj=reloj)
    ms = {etapa: float(np.median(medidas[etapa][config.calentamiento :])) for etapa in _ETAPAS}
    mejor, prediccion = ultimo["mejor"], ultimo["prediccion"]
    return {
        "caja": None if mejor is None else tuple(int(v) for v in mejor.box),
        "confianza": None if mejor is None else float(mejor.score),
        "prediccion": prediccion,
        "visibles": etiquetas_visibles(prediccion, letra, reglas.visibilidad),
        "ms": {**ms, "total": total},
    }


# --- Filas de los CSV ----------------------------------------------------------------------


def _probabilidad(prediccion: Mapping, grupo: str) -> float:
    """Probabilidad que da el modelo a la etiqueta que eligió en ese grupo."""
    return float(prediccion[grupo]["probabilidades"][prediccion[grupo]["etiqueta"]])


def _fila_foto(foto: Foto, reglas: Reglas, resultado: dict, referencia: Mapping | None) -> dict:
    caja = resultado["caja"]
    fila = {
        "image_id": foto.image_id,
        "lechuga_id": foto.lechuga,
        "estado": foto.estado,
        "vista": reglas.vistas[foto.letra],
        "origen_caja": "imagen_entera" if caja is None else "rfdetr",
        "confianza": None if caja is None else round(resultado["confianza"], _DECIMALES_PROB),
    }
    for nombre, valor in zip(("caja_x1", "caja_y1", "caja_x2", "caja_y2"), caja or (None,) * 4,
                             strict=True):  # fmt: skip
        fila[nombre] = valor
    prediccion = resultado["prediccion"]
    for grupo in GROUPS:
        fila[grupo] = resultado["visibles"][grupo]
        fila[f"{grupo}_modelo"] = prediccion[grupo]["etiqueta"]
        fila[f"{grupo}_prob"] = round(_probabilidad(prediccion, grupo), _DECIMALES_PROB)
        fila[f"{grupo}_ref"] = None if referencia is None else referencia[grupo]
    for etapa, valor in resultado["ms"].items():
        fila[f"ms_{etapa}"] = round(valor, _DECIMALES_MS)
    return fila


# --- Una toma ------------------------------------------------------------------------------


@dataclass
class ResultadoToma:
    """Todo lo que sale de una toma.

    ``pares_foto`` son ``(referencia, predicción)`` de las fotos con referencia; ``par_toma`` y
    ``par_global`` los de la toma y su salida global, o ``None`` si alguna foto no tiene referencia.
    """

    filas_foto: list[dict]
    fila: dict
    mosaico: np.ndarray
    faltan: list[str]  # letras de las vistas que faltan
    avisos: list[str]
    pares_foto: list[tuple[dict, dict]]
    par_toma: tuple[dict, dict] | None
    par_global: tuple[str, str] | None
    ms_fotos: list[dict]  # los ms de cada foto (detectar, recortar, clasificar, total)


def procesar_toma(
    fotos_toma: Sequence[Foto],
    entrada: Path,
    detector: Modelo,
    clasificador: Modelo,
    config: ConfigPipeline,
    reglas: Reglas,
    tabla: Mapping,
    referencia: Mapping[str, dict] | None,
    *,
    reloj: Callable[[], float] = time.perf_counter,
) -> ResultadoToma:
    """Procesa las fotos de una toma, combina sus vistas y decide la salida global.

    En lenguaje llano: cada foto pasa por ``procesar_foto``; con las etiquetas visibles de todas,
    ``combinar_toma`` elige la más grave de cada grupo y ``aggregate`` da el nivel global. Si
    todas las fotos tienen referencia, la referencia de la toma se combina con la misma regla
    (así se compara lo mismo con lo mismo). La latencia de la lechuga es la suma de las de sus
    fotos. También se dibuja el mosaico (se guarda en memoria; se escribe al final).
    """
    letras = list(reglas.vistas)
    filas_foto, avisos, pares_foto, ms_fotos = [], [], [], []
    visibles, probabilidades, ref_toma, para_mosaico = {}, {}, {}, {}
    for foto in fotos_toma:
        imagen = leer_imagen(entrada / foto.nombre)
        resultado = procesar_foto(imagen, foto.letra, detector.predecir, clasificador.predecir,
                                  config, reglas, reloj=reloj)  # fmt: skip
        if resultado["caja"] is None:
            avisos.append(f"{foto.image_id}: sin detección de RF-DETR por encima de "
                          f"{config.detector_umbral}: se usa la imagen entera")  # fmt: skip
        ref = None if referencia is None else referencia.get(foto.image_id)
        filas_foto.append(_fila_foto(foto, reglas, resultado, ref))
        visibles[foto.letra] = resultado["visibles"]
        probabilidades[foto.letra] = {g: _probabilidad(resultado["prediccion"], g) for g in GROUPS}
        para_mosaico[foto.letra] = VistaMosaico(imagen, resultado["caja"], resultado["confianza"])
        if ref is not None:
            pares_foto.append((ref, resultado["visibles"]))
            ref_toma[foto.letra] = ref
        ms_fotos.append(resultado["ms"])

    lechuga, estado = fotos_toma[0].toma
    combinada = combinar_toma(visibles, letras, tabla, probabilidades)
    etiquetas = {g: e.etiqueta for g, e in combinada.items()}
    agregado = aggregate(etiquetas, tabla)
    faltan = [letra for letra in letras if letra not in visibles]
    if faltan:
        avisos.append(f"{lechuga} estado {estado}: toma incompleta, faltan las vistas "
                      f"{', '.join(faltan)}")  # fmt: skip
    ref_combinada, par_toma, par_global = None, None, None
    if len(ref_toma) == len(fotos_toma):
        ref_combinada = {g: e.etiqueta for g, e in combinar_toma(ref_toma, letras, tabla).items()}
        par_toma = (ref_combinada, etiquetas)
        par_global = (aggregate(ref_combinada, tabla).level, agregado.level)

    fila = {
        "lechuga_id": lechuga,
        "estado": estado,
        "vistas": "".join(f.letra for f in fotos_toma),
        "completa": not faltan,
        "salida_global": agregado.level,
        "etiquetas_provisionales": ";".join(agregado.provisional_labels),
        "salida_global_ref": None if par_global is None else par_global[0],
        "latencia_ms": round(sum(ms["total"] for ms in ms_fotos), _DECIMALES_MS),
    }
    for grupo, eleccion in combinada.items():
        probabilidad = eleccion.probabilidad
        fila[grupo] = eleccion.etiqueta
        fila[f"{grupo}_prob"] = None if probabilidad is None else round(probabilidad,
                                                                         _DECIMALES_PROB)
        fila[f"{grupo}_vista"] = eleccion.letra
        fila[f"{grupo}_ref"] = None if ref_combinada is None else ref_combinada[grupo]
    mosaico = crear_mosaico(para_mosaico, [(letra, reglas.vistas[letra]) for letra in letras],
                            combinada, agregado.level, agregado.provisional_labels,
                            f"{lechuga}  estado {estado}", config.mosaico_lado_px)  # fmt: skip
    return ResultadoToma(filas_foto, fila, mosaico, faltan, avisos, pares_foto, par_toma,
                         par_global, ms_fotos)  # fmt: skip


def _separar(pares: Sequence[tuple]) -> tuple[list, list]:
    """De ``[(referencia, predicción), ...]`` a ``([referencias], [predicciones])``."""
    return [r for r, _ in pares], [p for _, p in pares]


# --- Ejecución -----------------------------------------------------------------------------


def _comprobar_exp_id(exp_id: str, carpeta: Path, salida: str) -> None:
    if not _ID_EJECUCION.fullmatch(exp_id or ""):
        raise ValueError(
            f"exp-id no válido: {exp_id!r} (solo letras, números, '-', '_' y '.', sin espacios "
            "ni barras, y sin empezar por un punto)"
        )
    if carpeta.exists() and any(carpeta.iterdir()):
        raise ValueError(
            f"La ejecución '{exp_id}' ya existe en {salida}/: usa otro --exp-id "
            "(no se pisa una ejecución anterior)"
        )


def _leer_entrada(entrada: Path, reglas: Reglas, max_tomas: int | None):
    """Fotos de la entrada agrupadas y ordenadas por toma; las ``max_tomas`` primeras si se pide."""
    if not entrada.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de entrada {entrada.name}")
    fotos, errores = leer_fotos(entrada, reglas)
    if errores:
        raise ValueError("La carpeta de entrada tiene errores:\n  - " + "\n  - ".join(errores))
    tomas = ordenar_tomas(fotos, reglas)
    if max_tomas is not None:
        if max_tomas < 1:
            raise ValueError(f"--max-tomas debe ser un entero >= 1 (llegó {max_tomas})")
        tomas = dict(list(tomas.items())[:max_tomas])
    return tomas


def ejecutar(
    config: ConfigPipeline,
    entrada: Path,
    exp_id: str,
    *,
    raiz: Path = RAIZ,
    max_tomas: int | None = None,
    fabricas: Mapping[str, Callable[[ConfigPipeline, Path], Modelo]] | None = None,
    entorno: Callable[[], dict] | None = None,
    reloj: Callable[[], float] = time.perf_counter,
) -> dict:
    """Ejecuta el pipeline sobre ``entrada`` y guarda todo en ``<salida>/<exp_id>/``.

    En lenguaje llano, en orden: comprueba el exp-id; lee los nombres, la referencia y la fuga
    (sin cargar ningún modelo, para fallar pronto); carga los dos modelos; procesa cada toma
    (fotos, combinación y salida global, y su mosaico en memoria); calcula las métricas; y solo al
    final crea la carpeta y escribe los CSV, el resumen, la tabla y los mosaicos. ``fabricas``,
    ``entorno`` y ``reloj`` se pueden sustituir al probar. Devuelve el resumen.

    Errores: ``ValueError`` (exp-id, nombres o referencia), ``FileNotFoundError`` (entrada o
    pesos) e ``ImportError`` (falta rfdetr, timm o torch).
    """
    carpeta = raiz / config.salida / exp_id
    _comprobar_exp_id(exp_id, carpeta, config.salida)
    reglas = validar_reglas(load_config(raiz / config.reglas_nombre))
    tabla = load_config(raiz / config.tabla_salida)
    tomas = _leer_entrada(entrada, reglas, max_tomas)
    fotos = [foto for fotos_toma in tomas.values() for foto in fotos_toma]
    avisos: list[str] = []

    referencia: dict[str, dict[str, str]] | None = None
    if config.referencia is not None:
        if (raiz / config.referencia).is_file():
            referencia = leer_referencia(raiz / config.referencia, fotos, reglas)
        else:
            avisos.append(f"No existe la referencia {config.referencia}: no hay métricas")
    fuga = None
    if config.fuga_recortes is not None:
        if (raiz / config.fuga_recortes).is_file():
            fuga = comprobar_fuga(raiz / config.fuga_recortes, config.fuga_fuente, fotos)
            avisos += avisos_de_fuga(fuga)
        else:
            avisos.append(f"No existe {config.fuga_recortes}: no se ha comprobado la fuga")

    fabricas = {**FABRICAS, **(fabricas or {})}
    detector = fabricas["detector"](config, raiz)
    clasificador = fabricas["clasificador"](config, raiz)
    env = (entorno or (lambda: entorno_evaluacion(
        config.dispositivo, raiz, nombre="pipeline_lechuga", paquetes_extra=("rfdetr", "timm"),
    )))()  # fmt: skip

    filas_foto, filas_toma, mosaicos, incompletas = [], [], {}, []
    pares_foto, pares_toma, pares_global = [], [], []
    ms_fotos, ms_lechugas, ms_etapas = [], [], {etapa: [] for etapa in _ETAPAS}
    for numero, ((lechuga, estado), fotos_toma) in enumerate(tomas.items(), start=1):
        print(f"[{numero}/{len(tomas)}] {lechuga} estado {estado}", flush=True)
        toma = procesar_toma(fotos_toma, entrada, detector, clasificador, config, reglas, tabla,
                             referencia, reloj=reloj)  # fmt: skip
        avisos += toma.avisos
        filas_foto += toma.filas_foto
        filas_toma.append(toma.fila)
        mosaicos[f"{lechuga}_{estado}.jpg"] = toma.mosaico
        if toma.faltan:
            incompletas.append({"lechuga": lechuga, "estado": estado, "faltan": toma.faltan})
        pares_foto += toma.pares_foto
        if toma.par_toma is not None:
            pares_toma.append(toma.par_toma)
            pares_global.append(toma.par_global)
        ms_fotos += [ms["total"] for ms in toma.ms_fotos]
        ms_lechugas.append(sum(ms["total"] for ms in toma.ms_fotos))
        for etapa in _ETAPAS:
            ms_etapas[etapa] += [ms[etapa] for ms in toma.ms_fotos]

    metricas = None
    if referencia is not None:
        metricas = {
            "por_foto": metricas_grupos(*_separar(pares_foto)),
            "por_toma": metricas_grupos(*_separar(pares_toma)),
            "salida_global_toma": metricas_global(*_separar(pares_global)),
        }
    resumen = {
        "exp_id": exp_id,
        "entrada": {
            "carpeta": mostrar(entrada, raiz),
            "fotos": len(fotos),
            "tomas": len(tomas),
            "max_tomas": max_tomas,
            "tomas_incompletas": incompletas,
        },
        "avisos": avisos,
        "fuga": fuga,
        "referencia": None if referencia is None else {
            "archivo": config.referencia,
            "fotos_con_referencia": len(pares_foto),
            "fotos_sin_referencia": len(fotos) - len(pares_foto),
            "tomas_con_referencia": len(pares_toma),
            "tomas_sin_referencia": len(tomas) - len(pares_toma),
        },  # fmt: skip
        "salida_global": {nivel: sum(f["salida_global"] == nivel for f in filas_toma)
                          for nivel in GLOBAL_LEVELS},  # fmt: skip
        "metricas": metricas,
        "latencia": {
            "dispositivo": config.dispositivo,
            "repeticiones": config.repeticiones,
            "calentamiento": config.calentamiento,
            "por_foto": resumen_latencia(ms_fotos),
            "por_lechuga": resumen_latencia(ms_lechugas),
            "etapas_mediana_ms": {e: float(np.median(v)) for e, v in ms_etapas.items()},
            "carga_detector_s": detector.tiempo_carga_s,
            "carga_clasificador_s": clasificador.tiempo_carga_s,
            "rss_mb": rss_mb(),
        },
        "entorno": env,
        "config_usada": config.a_diccionario(),
    }
    resumen = json.loads(json.dumps(resumen))  # solo tipos de JSON: lo devuelto = lo guardado

    carpeta.mkdir(parents=True, exist_ok=True)
    escribir_csv(carpeta / "predicciones_foto.csv", COLUMNAS_FOTO, filas_foto)
    escribir_csv(carpeta / "predicciones_toma.csv", COLUMNAS_TOMA, filas_toma)
    _escribir_json(carpeta / "resumen.json", resumen)
    (carpeta / "tabla.md").write_text(generar_tabla_md(resumen), encoding="utf-8", newline="\n")
    (carpeta / "mosaicos").mkdir(exist_ok=True)
    for nombre, mosaico in mosaicos.items():
        guardar_imagen(carpeta / "mosaicos" / nombre, mosaico, calidad_jpeg=90)

    for aviso in avisos:
        print(f"AVISO: {aviso}")
    print(f"Ejecución guardada en {mostrar(carpeta, raiz)}")
    if env.get("dirty"):
        print("AVISO: el código tiene cambios sin commitear (dirty): esta ejecución no se "
              "reproduce solo con el commit.")  # fmt: skip
    return resumen


# --- tabla.md ------------------------------------------------------------------------------


def _soporte(metricas: Mapping) -> str:
    """``ETIQUETA: n`` de cada clase de la referencia, separadas por comas."""
    return ", ".join(f"{etiqueta}: {n}" for etiqueta, n in metricas["soporte"].items())


def generar_tabla_md(resumen: Mapping) -> str:
    """Tabla de resultados en Markdown, lista para la memoria (coma decimal).

    Junto a cada exactitud equilibrada van ``n`` (muestras que cuentan) y el soporte de cada clase,
    para que se vea con cuántos ejemplos se calculó: con pocas muestras, el número dice poco.
    """
    entrada = resumen["entrada"]
    lineas = [
        f"# Pipeline por lechuga: {resumen['exp_id']}",
        "",
        f"Entrada: `{entrada['carpeta']}`, {entrada['fotos']} fotos en {entrada['tomas']} tomas "
        f"({len(entrada['tomas_incompletas'])} incompletas).",
        "",
    ]
    if resumen["avisos"]:
        lineas += ["## Avisos", "", *(f"- {a}" for a in resumen["avisos"]), ""]

    metricas = resumen["metricas"]
    if metricas is None:
        lineas += ["Sin referencia: no hay métricas.", ""]
    else:
        lineas += [
            "## Exactitud equilibrada por grupo",
            "",
            "Solo cuentan las muestras con referencia visible; predecir NO_VISIBLE donde la "
            "referencia ve algo cuenta como error. La referencia de una toma se combina con la "
            "misma regla que la predicción.",
            "",
            "| Grupo | Por foto | n | Soporte | Por toma | n | Soporte |",
            "|---|---|---|---|---|---|---|",
        ]
        for grupo in GROUPS:
            foto, toma = metricas["por_foto"][grupo], metricas["por_toma"][grupo]
            lineas.append(
                f"| {grupo} | {formato(foto['exactitud_equilibrada'])} | {foto['n']} | "
                f"{_soporte(foto)} | {formato(toma['exactitud_equilibrada'])} | {toma['n']} | "
                f"{_soporte(toma)} |"
            )
        glob = metricas["salida_global_toma"]
        lineas += [
            "",
            "## Salida global por toma",
            "",
            "La referencia es `aggregate` de la referencia combinada de la toma (la salida_global "
            "por foto de metadata.csv no sirve: cada vista tiene algún grupo NO_VISIBLE).",
            "",
            "| Exactitud equilibrada | n | Soporte |",
            "|---|---|---|",
            f"| {formato(glob['exactitud_equilibrada'])} | {glob['n']} | {_soporte(glob)} |",
            "",
            "| Referencia \\ Predicción | " + " | ".join(glob["etiquetas"]) + " |",
            "|---|" + "---|" * len(glob["etiquetas"]),
        ]
        for etiqueta, fila in zip(glob["etiquetas"], glob["matriz"], strict=True):
            lineas.append(f"| {etiqueta} | " + " | ".join(str(v) for v in fila) + " |")
        lineas.append("")

    latencia = resumen["latencia"]
    lineas += [
        f"## Latencia ({latencia['dispositivo']})",
        "",
        f"Cada foto es la mediana de {latencia['repeticiones']} pasada(s) tras "
        f"{latencia['calentamiento']} de calentamiento; por lechuga, la suma de sus fotos.",
        "",
        "| | Mediana (ms) | P90 (ms) |",
        "|---|---|---|",
        f"| Por foto | {formato(latencia['por_foto']['mediana_ms'], 1)} | "
        f"{formato(latencia['por_foto']['p90_ms'], 1)} |",
        f"| Por lechuga | {formato(latencia['por_lechuga']['mediana_ms'], 1)} | "
        f"{formato(latencia['por_lechuga']['p90_ms'], 1)} |",
        "",
        "Carga de modelos: detector "
        f"{formato(latencia['carga_detector_s'], 2)} s, clasificador "
        f"{formato(latencia['carga_clasificador_s'], 2)} s. Memoria residente al final: "
        f"{formato(latencia['rss_mb'], 0)} MB.",
        "",
    ]
    return "\n".join(lineas)


# --- Línea de comandos ---------------------------------------------------------------------


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.pipeline.lechuga",
        description="Pipeline completo por lechuga (etapa 1 + etapa 2 + decisión) sobre una "
        "carpeta de fotos; guarda la ejecución en runs/<exp-id>/.",
    )
    parser.add_argument(
        "--config", type=Path, default=CONFIG_POR_DEFECTO, help="YAML del pipeline"
    )
    parser.add_argument(
        "--entrada", type=Path, required=True,
        help="carpeta con fotos <lechuga>_<estado>_<vista>.jpg (relativa a la raíz)",
    )  # fmt: skip
    parser.add_argument("--exp-id", required=True, help="nombre de la carpeta runs/<exp-id>/")
    parser.add_argument(
        "--max-tomas", type=int, default=None,
        help="procesa solo las N primeras tomas por (lechuga, estado): para probar en CPU",
    )  # fmt: skip
    parser.add_argument(
        "--raiz", type=Path, default=RAIZ, help="raíz a la que son relativas las rutas"
    )
    return parser


def main(argv: list[str] | None = None, **inyecciones) -> int:
    """Ejecuta el pipeline. Devuelve 0 si va bien y 1 si hay un error (con mensaje saneado).

    ``inyecciones`` (``fabricas``, ``entorno``, ``reloj``) se pasan a ``ejecutar``: sirven para
    probarlo sin cargar modelos de verdad.
    """
    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(errors="replace")
    args = crear_parser().parse_args(argv)
    try:
        config = cargar_config_pipeline(args.config)
        entrada = args.entrada if args.entrada.is_absolute() else args.raiz / args.entrada
        ejecutar(config, entrada, args.exp_id, raiz=args.raiz, max_tomas=args.max_tomas,
                 **inyecciones)  # fmt: skip
    except (ValueError, OSError, ImportError, RuntimeError, yaml.YAMLError) as error:
        print(f"ERROR: {sanear(str(error), args.raiz)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
