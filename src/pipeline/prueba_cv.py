"""Predicción de las lechugas de prueba de cada pliegue de la validación cruzada (v2-04).

Qué hace, en lenguaje llano: para que la CV (exp006) se pueda comparar con exp005, las lechugas
de prueba se predicen EXACTAMENTE como en el pipeline de la v2-03: mismas fotos sin procesar
(con su EXIF), misma caja de RF-DETR (``mejor_deteccion``), mismo recorte (``recortar``, margen y
512 px) y mismo JPEG 95 en memoria, misma matriz de visibilidad, misma combinación por toma y
misma salida global. Por eso aquí no se reescribe nada de eso: se llama a ``procesar_toma`` de
``src/pipeline/lechuga.py``; solo cambian los pesos del clasificador (el último punto del
pliegue).

También está la comprobación previa (``comprobar_tomas_prueba``): antes de entrenar el primer
pliegue, todas las tomas de prueba tienen que estar en las carpetas de entrada y todas sus fotos
tener referencia en ``metadata.csv`` (y al revés). Así un fallo de datos sale en segundos, no
tras horas de entrenamiento.
"""

import dataclasses
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from src.data.propio import Foto, Reglas, _orden_toma
from src.data.publicos import leer_metadata
from src.eval.salidas import escribir_csv
from src.pipeline.config_lechuga import ConfigPipeline
from src.pipeline.lechuga import (
    COLUMNAS_FOTO,
    COLUMNAS_TOMA,
    Modelo,
    _leer_entrada,
    procesar_toma,
)

COLUMNAS_FOTO_CV = ("pliegue", *COLUMNAS_FOTO)
COLUMNAS_TOMA_CV = ("pliegue", *COLUMNAS_TOMA)

Tomas = dict[tuple[str, str], tuple[Path, list[Foto]]]


def leer_tomas(entradas: Sequence[Path], reglas: Reglas,
               lechugas: Collection[str] | None = None) -> Tomas:  # fmt: skip
    """Las tomas de todas las carpetas de entrada: ``{(lechuga, estado): (carpeta, fotos)}``.

    En lenguaje llano: cada carpeta se lee como en el pipeline (``_leer_entrada``: nombres
    válidos y ordenados, vistas en el orden del YAML). Las tomas de todas se juntan en el orden de
    la ingesta (por lechuga y estado). Con ``lechugas``, solo las de esas lechugas. Una toma que
    está en dos carpetas es un error: no se sabría qué fotos valen.

    Errores: ``FileNotFoundError`` (falta una carpeta) y ``ValueError`` (nombres, toma repetida).
    """
    tomas: Tomas = {}
    for carpeta in entradas:
        for toma, fotos in _leer_entrada(Path(carpeta), reglas, None).items():
            if lechugas is not None and toma[0] not in lechugas:
                continue
            if toma in tomas:
                raise ValueError(
                    f"La toma {toma[0]} estado {toma[1]} está en dos carpetas de entrada: "
                    f"{tomas[toma][0].name} y {Path(carpeta).name}"
                )
            tomas[toma] = (Path(carpeta), fotos)
    orden = _orden_toma(reglas)
    return {toma: tomas[toma] for toma in sorted(tomas, key=orden)}


def comprobar_tomas_prueba(entradas: Sequence[Path], reglas: Reglas, metadata: Path,
                           lechugas: Collection[str], fuente: str = "propio") -> dict:  # fmt: skip
    """Comprobación previa: las tomas de ``lechugas`` están completas en entradas y metadata.

    En lenguaje llano, para las lechugas de la CV: cada lechuga tiene alguna toma en las
    entradas; cada foto de las entradas tiene su fila en ``metadata.csv`` (si no, no hay
    referencia con la que medir); y cada fila de ``metadata.csv`` de esas lechugas (fuente
    ``fuente``) tiene su foto en las entradas (si no, se mediría con menos fotos que exp005). Las
    tomas con alguna vista menos (LB-001 estado 4, sin cenital) valen: se apuntan.

    Devuelve ``{tomas, fotos, por_lechuga, tomas_incompletas}``. Error (``ValueError``) con todo
    lo que falta; ``FileNotFoundError`` si falta una carpeta o ``metadata.csv``.
    """
    tomas = leer_tomas(entradas, reglas, set(lechugas))
    tabla = leer_metadata(metadata)
    if tabla is None:
        raise FileNotFoundError(f"No existe la referencia {Path(metadata).name}")
    filas = tabla[(tabla["fuente"] == fuente) & tabla["lechuga_id"].isin(set(lechugas))]
    en_metadata = set(filas["image_id"])
    fotos = [f for _, lista in tomas.values() for f in lista]
    en_entradas = {f.image_id for f in fotos}
    errores = []
    sin_tomas = sorted(set(lechugas) - {toma[0] for toma in tomas})
    if sin_tomas:
        errores.append(f"lechugas sin ninguna toma en las entradas: {', '.join(sin_tomas)}")
    sin_referencia = sorted(en_entradas - en_metadata)
    if sin_referencia:
        errores.append(f"{len(sin_referencia)} foto(s) sin fila en metadata.csv: "
                       f"{', '.join(sin_referencia)}")  # fmt: skip
    sin_foto = sorted(en_metadata - en_entradas)
    if sin_foto:
        errores.append(f"{len(sin_foto)} foto(s) de metadata.csv que no están en las entradas: "
                       f"{', '.join(sin_foto)}")  # fmt: skip
    if errores:
        raise ValueError("Comprobación previa de las tomas de prueba:\n  - "
                         + "\n  - ".join(errores))  # fmt: skip
    letras = list(reglas.vistas)
    incompletas = []
    for (lechuga, estado), (_, lista) in tomas.items():
        faltan = [letra for letra in letras if letra not in {f.letra for f in lista}]
        if faltan:
            incompletas.append({"lechuga": lechuga, "estado": estado, "faltan": faltan})
    por_lechuga: dict[str, int] = {}
    for lechuga, _ in tomas:
        por_lechuga[lechuga] = por_lechuga.get(lechuga, 0) + 1
    return {"tomas": len(tomas), "fotos": len(fotos), "por_lechuga": por_lechuga,
            "tomas_incompletas": incompletas}  # fmt: skip


def config_para_pliegue(config: ConfigPipeline, pesos: str, dispositivo: str) -> ConfigPipeline:
    """La config del pipeline para predecir un pliegue: la de exp005 con otros pesos.

    En lenguaje llano: detector, umbral, recorte, JPEG, reglas y tabla no cambian. Cambian los
    pesos del clasificador (``pesos``, relativa a la raíz: el ``ultimo.pt`` del pliegue), el
    dispositivo (el del entrenamiento) y la medición (1 pasada sin calentamiento: aquí no se mide
    latencia). La fuga no se mira contra ``recortes.csv`` de v1 (``fuga_recortes=None``): en la
    CV se mira contra el train de cada pliegue (``cv.comprobar_sin_fuga``).
    """
    return dataclasses.replace(config, clasificador_pesos=pesos, dispositivo=dispositivo,
                               repeticiones=1, calentamiento=0, fuga_recortes=None)  # fmt: skip


def predecir_pliegue(tomas: Tomas, detector: Modelo, clasificador: Modelo,
                     config: ConfigPipeline, reglas: Reglas, tabla: Mapping,
                     referencia: Mapping[str, dict] | None, *, pliegue: int) -> dict:  # fmt: skip
    """Pasa cada toma de prueba por ``procesar_toma`` (el pipeline de la v2-03, sin cambios).

    Devuelve ``{filas_foto, filas_toma, avisos, tomas_incompletas}``; cada fila lleva además
    ``pliegue``. Los mosaicos se calculan (``procesar_toma`` lo hace siempre) pero no se guardan.
    """
    filas_foto, filas_toma, avisos, incompletas = [], [], [], []
    for numero, ((lechuga, estado), (carpeta, fotos)) in enumerate(tomas.items(), start=1):
        print(f"  pliegue {pliegue}, toma {numero}/{len(tomas)}: {lechuga} estado {estado}",
              flush=True)  # fmt: skip
        resultado = procesar_toma(fotos, carpeta, detector, clasificador, config, reglas, tabla,
                                  referencia)  # fmt: skip
        filas_foto += [{"pliegue": pliegue, **fila} for fila in resultado.filas_foto]
        filas_toma.append({"pliegue": pliegue, **resultado.fila})
        avisos += resultado.avisos
        if resultado.faltan:
            incompletas.append({"lechuga": lechuga, "estado": estado, "faltan": resultado.faltan})
    return {"filas_foto": filas_foto, "filas_toma": filas_toma, "avisos": avisos,
            "tomas_incompletas": incompletas}  # fmt: skip


def escribir_predicciones(carpeta: Path, resultado: Mapping) -> None:
    """Escribe ``predicciones_foto.csv`` y ``predicciones_toma.csv`` del pliegue."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    escribir_csv(carpeta / "predicciones_foto.csv", COLUMNAS_FOTO_CV, resultado["filas_foto"])
    escribir_csv(carpeta / "predicciones_toma.csv", COLUMNAS_TOMA_CV, resultado["filas_toma"])
