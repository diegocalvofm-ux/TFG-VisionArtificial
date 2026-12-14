"""Modelo final de la etapa 2 (v4-01): un entrenamiento con TODAS las lechugas propias en train.

Uso (desde la raíz del repositorio; en Colab, con ``--copiar-a`` a Drive):
    python -m src.train.etapa2 --config configs/train/etapa2_effb0_final_v3.yaml \
        --exp-id <id> --final [--copiar-a DIR] [--smoke]

Qué es, en lenguaje llano: la validación cruzada (exp013) solo sirve para MEDIR; el modelo que
se queda el sistema se entrena una vez más con las 14 lechugas. Aquí se hace exactamente lo de
un pliegue de exp013 (``cv_ejecutar._hacer_pliegue``), pero sin lechugas de prueba:

1. Se lee ``recortes.csv`` (las propias están en la partición ``cv``) y se pasa por
   ``cv.tabla_pliegue`` con la lista de prueba VACÍA: todas las propias van a train y las
   públicas (yssp, phs) conservan su partición.
2. ``preparar_desde_tabla(cv=True)``: sobremuestreo y pesos de clase con ese train.
3. ``entrenar_en_carpeta`` con la selección y la valid de la sección ``modelo_final`` del YAML
   (para exp016: el último punto y valid solo para vigilar, como cada pliegue de exp013).
4. Se congela el resultado: ``modelo_final.json`` (sha256 de los pesos, commit, config, dataset y
   lechugas e image_id de train) y ``train_recortes.csv`` (cada recorte de train).
5. Con ``--copiar-a``, la carpeta entera se copia (por ejemplo a Drive) y se comprueba el sha256
   de cada archivo copiado.

No se predice ninguna lechuga ni se calcula ninguna métrica del sistema: no queda ninguna fuera.
Las métricas de valid y test (yssp/phs) de ``resumen.json`` son solo informativas.
"""

import csv
import shutil
import time
from pathlib import Path

import pandas as pd

from src.experimentos.privacidad import mostrar
from src.train.entrenar import _ID_EJECUCION
from src.train.etapa2 import cv
from src.train.etapa2.config import ConfigEtapa2
from src.train.etapa2.datos import NOMBRE_CSV, leer_recortes
from src.train.etapa2.entrenar import (
    RAIZ,
    _comando_registro,
    _escribir_json,
    entorno_etapa2,
    entrenar_en_carpeta,
    preparar_desde_tabla,
)

MODELO_FINAL_JSON = "modelo_final.json"
TRAIN_CSV = "train_recortes.csv"
PESOS_FINALES = {"ultimo": "pesos/ultimo.pt", "mejor_valid": "pesos/mejor.pt"}


def datos_finales(config: ConfigEtapa2, tabla: pd.DataFrame, sin_etiquetas: list[str], *,
                  smoke: bool) -> dict:  # fmt: skip
    """Los datos de entrenamiento del modelo final: los de un pliegue sin lechugas de prueba.

    En lenguaje llano: ``cv.tabla_pliegue`` con la prueba vacía pasa todas las fotos propias a
    train (y comprueba que están en ``cv``) y luego ``preparar_desde_tabla`` hace lo mismo que en
    cada pliegue de exp013: smoke, sobremuestreo y pesos de clase solo con train.
    """
    entrenamiento, _ = cv.tabla_pliegue(tabla, [], config.fuente_propia)
    return preparar_desde_tabla(config, entrenamiento, sin_etiquetas, smoke, cv=True)


def _comprobar(config: ConfigEtapa2, exp_id: str, local: Path, copia: Path | None) -> None:
    """Las paradas previas: todo lo que puede fallar sin entrenar, antes de crear nada."""
    if config.modelo_final is None:
        raise ValueError("El YAML no tiene la sección 'modelo_final': hace falta para --final "
                         "(ver configs/train/etapa2_effb0_final_v3.yaml)")  # fmt: skip
    if config.validacion_cruzada is not None:
        raise ValueError("Con --final el YAML no debe tener 'validacion_cruzada': el modelo "
                         "final no tiene lechugas de prueba")  # fmt: skip
    if config.reparto_propio is not None:
        raise ValueError("datos.reparto_propio debe ser null con --final: todas las lechugas "
                         "propias van a train")  # fmt: skip
    if not _ID_EJECUCION.fullmatch(exp_id or ""):
        raise ValueError(f"exp-id no válido: {exp_id!r} (solo letras, números, '-', '_' y '.', "
                         "sin espacios ni barras, y sin empezar por un punto)")  # fmt: skip
    for carpeta in (local, copia):
        if carpeta is not None and carpeta.exists() and any(carpeta.iterdir()):
            raise ValueError(f"La ejecución '{exp_id}' ya existe en {carpeta.parent.name}/: un "
                             "modelo final no se pisa, usa otro --exp-id")  # fmt: skip


def escribir_train_csv(ruta: Path, train: pd.DataFrame) -> None:
    """Una fila por recorte de train (sin repetir el sobremuestreo), de todas las fuentes.

    ``image_id`` es el nombre de la foto original sin extensión, como en la comprobación de fuga.
    """
    with ruta.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.writer(archivo, lineterminator="\n")
        escritor.writerow(["recorte_id", "fuente", "lechuga_id", "image_id"])
        for fila in train.itertuples(index=False):
            escritor.writerow([fila.recorte_id, fila.fuente, fila.lechuga_id,
                               Path(fila.imagen_origen).stem])  # fmt: skip


def describir_modelo(config: ConfigEtapa2, carpeta: Path, train: pd.DataFrame, resumen: dict,
                     env: dict, *, exp_id: str, smoke: bool, raiz: Path,
                     ruta_config: Path | None) -> dict:  # fmt: skip
    """El contenido de ``modelo_final.json``: lo que hace falta para saber qué modelo es este.

    En lenguaje llano: el sha256 del archivo de pesos final (si alguien lo cambia, ya no
    coincide), el commit del código y si tenía cambios sin commitear, la config (la ruta del
    YAML, su sha256, el de ``config_usada.yaml`` y la huella canónica que usa la CV), el sha256 de
    ``recortes.csv`` (el mismo que en exp013 si el dataset es el mismo) y qué lechugas e image_id
    propios se usaron en train. Las rutas son relativas a la raíz.
    """
    seleccion = config.modelo_final.seleccion
    pesos = carpeta / PESOS_FINALES[seleccion]
    propias = train[train["fuente"] == config.fuente_propia]
    lechugas = sorted(set(propias["lechuga_id"]))
    image_ids = sorted({Path(nombre).stem for nombre in propias["imagen_origen"]})
    origen = None
    if ruta_config is not None:
        ruta_config = Path(ruta_config).resolve()
        origen = {"archivo": mostrar(ruta_config, raiz), "sha256": cv.huella_archivo(ruta_config)}
    avisos = []
    if smoke:
        avisos.append("smoke: prueba rápida con pocos recortes y 1 época; NO es el modelo final")
    if env.get("dirty"):
        avisos.append("dirty: el código tenía cambios sin commitear; el modelo no se reproduce "
                      "solo con el commit")  # fmt: skip
    if env.get("commit") is None:
        avisos.append("sin commit: no se pudo leer el commit con git")
    return {
        "exp_id": exp_id,
        "smoke": smoke,
        "pesos": {"archivo": PESOS_FINALES[seleccion], "sha256": cv.huella_archivo(pesos),
                  "bytes": pesos.stat().st_size},  # fmt: skip
        "punto_final": resumen.get("punto_final") or resumen.get("mejor"),
        "commit": env.get("commit"),
        "dirty": env.get("dirty"),
        "config": {
            **(origen or {"archivo": None, "sha256": None}),
            "config_usada_sha256": cv.huella_archivo(carpeta / "config_usada.yaml"),
            "huella": cv.huella_config(config.a_diccionario()),
        },
        "dataset": {"carpeta": config.dataset,
                    "recortes_sha256": cv.huella_archivo(raiz / config.dataset / NOMBRE_CSV)},
        "train": {
            "lechugas_propias": lechugas,
            "n_lechugas_propias": len(lechugas),
            "image_ids_propios": image_ids,
            "n_image_ids_propios": len(image_ids),
            "recortes_por_fuente": {str(f): int(n) for f, n in
                                    train["fuente"].value_counts(sort=False).items()},
            "lista": TRAIN_CSV,
        },  # fmt: skip
        "avisos": avisos,
    }


def copiar_ejecucion(origen: Path, destino: Path) -> None:
    """Copia la carpeta de la ejecución a ``destino`` y comprueba el sha256 de cada archivo.

    Si una copia no coincide con su original (Drive se desconecta a medias), error: la copia no
    vale como modelo congelado y hay que repetirla.
    """
    originales = cv.huellas_carpeta(origen)
    for relativa in originales:
        (destino / relativa).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origen / relativa, destino / relativa)
    copiados = cv.huellas_carpeta(destino)
    if copiados != originales:
        distintos = sorted(set(originales.items()) ^ set(copiados.items()))
        raise OSError(f"la copia del modelo final no coincide con el original: {distintos[:5]}")


def ejecutar_final(
    config: ConfigEtapa2,
    exp_id: str,
    *,
    ruta_config: Path | None = None,
    copiar_a: Path | None = None,
    smoke: bool = False,
    raiz: Path = RAIZ,
    crear_extractor=None,
    entorno=None,
    reloj=time.perf_counter,
    memoria_gpu=None,
) -> dict:
    """Entrena el modelo final en ``runs/<exp_id>/`` y lo congela (ver el docstring del módulo).

    ``ruta_config`` es el YAML del que sale ``config`` (para guardar su ruta y su sha256);
    ``crear_extractor``, ``entorno``, ``reloj`` y ``memoria_gpu`` se pueden sustituir al probar.
    Devuelve ``{"resumen": ..., "modelo_final": ...}``.

    Errores (``ValueError``) antes de entrenar: falta ``modelo_final``, sobra
    ``validacion_cruzada``, ``reparto_propio`` no es null, exp-id no válido o la ejecución ya
    existe (en ``runs/`` o en ``copiar_a``).
    """
    local = raiz / config.salida / exp_id
    copia = None if copiar_a is None else Path(copiar_a) / exp_id
    _comprobar(config, exp_id, local, copia)
    entorno = entorno or (lambda: entorno_etapa2(raiz))

    tabla, sin_etiquetas = leer_recortes(raiz / config.dataset, admitir_cv=True)
    datos = datos_finales(config, tabla, sin_etiquetas, smoke=smoke)
    env = entorno()
    opciones = config.modelo_final
    resumen = entrenar_en_carpeta(
        config, datos, local, exp_id, smoke=smoke, raiz=raiz, env=env,
        seleccion=opciones.seleccion, valid_por_epoca=opciones.valid_informativa,
        crear_extractor=crear_extractor, reloj=reloj, memoria_gpu=memoria_gpu,
    )  # fmt: skip

    train = datos["tablas"]["train"]
    escribir_train_csv(local / TRAIN_CSV, train)
    modelo = describir_modelo(config, local, train, resumen, env, exp_id=exp_id, smoke=smoke,
                              raiz=raiz, ruta_config=ruta_config)  # fmt: skip
    _escribir_json(local / MODELO_FINAL_JSON, modelo)
    if copia is not None:
        copiar_ejecucion(local, copia)
    _imprimir(modelo, resumen, local, copia, raiz)
    return {"resumen": resumen, "modelo_final": modelo}


def _imprimir(modelo: dict, resumen: dict, local: Path, copia: Path | None, raiz: Path) -> None:
    tiempo = resumen["tiempo_entrenamiento_s"]
    print(f"Modelo final guardado en {mostrar(local, raiz)} ({tiempo} s)")
    if copia is not None:
        print(f"Copiado (sha256 comprobado) en {mostrar(copia, raiz)}")
    print(f"Pesos: {modelo['pesos']['archivo']} (época {modelo['punto_final']['epoca']}), "
          f"sha256 {modelo['pesos']['sha256']}")  # fmt: skip
    train = modelo["train"]
    print(f"Train: {train['n_lechugas_propias']} lechugas propias "
          f"({', '.join(train['lechugas_propias'])}), {train['n_image_ids_propios']} fotos "
          f"propias; recortes por fuente {train['recortes_por_fuente']}")  # fmt: skip
    print(f"recortes.csv sha256 {modelo['dataset']['recortes_sha256']}")
    for aviso in [*resumen["avisos"], *modelo["avisos"]]:
        print(f"AVISO: {aviso}")
    print(resumen["linea_registro"])
    if modelo["smoke"]:
        print("Ejecución smoke: es solo una prueba rápida, no se registra como experimento.")
    else:
        print(_comando_registro(resumen["registro"]))
