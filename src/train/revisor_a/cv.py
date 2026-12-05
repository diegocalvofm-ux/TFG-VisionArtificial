"""Validación cruzada por lechuga del revisor A: la misma de la v2-04, con otro clasificador.

Uso (desde la raíz del repositorio; antes, ``python -m src.train.revisor_a.extraer``):
    python -m src.train.revisor_a.cv --config configs/train/revisor_a.yaml --exp-id <id> \
        [--extractor dinov2_s14|siglip2_b16] [--smoke]

Qué hace, en lenguaje llano, en este orden (los pasos y las salidas son los de
``src/train/etapa2/cv_ejecutar.py``, y se reutilizan sus funciones):

1. Lee ``recortes.csv``, la variedad de cada lechuga (``metadata.csv``), el YAML del pipeline
   (detector de exp002, umbral, recorte y JPEG 95, como en exp005 y exp008) y la caché de vectores
   del extractor elegido (error si no existe o si su huella no es la de ``recortes.csv``).
2. Estado en ``runs/<exp-id>/``: ``folds.json`` (el de ``validacion_cruzada.folds_de``, el de
   exp008, o repartido con la semilla) y ``huellas.json``. La huella de la config incluye la del
   archivo de vectores: si la caché se rehace, no se mezcla con pliegues ya hechos.
3. Comprobación previa de las tomas de prueba (sin cargar modelos).
4. Para cada pliegue sin ``HECHO.json``:

   - su tabla (las lechugas de prueba fuera del train) y la comprobación de fuga;
   - ajusta el clasificador de cada grupo con los vectores de la caché de su train
     (``clasificador.py``: x5 a las propias, pesos de clase de la v2-04, estandarización);
   - mide ``daño_bio`` en yssp/phs test con esos vectores (como el ``test`` de la v2-04);
   - predice sus lechugas de prueba con el pipeline de la v2-03 SIN cambios
     (``predecir_pliegue`` → ``procesar_toma``): las fotos sin procesar pasan por RF-DETR, el
     recorte y el JPEG 95 en memoria, y el "clasificador" es extractor congelado + los
     clasificadores del pliegue. Es la misma entrada que exp008;
   - compara el vector en vivo de cada foto de prueba con el de su recorte en la caché
     (coseno): si el pipeline recorta igual que el dataset, sale cerca de 1;
   - escribe predicciones, ``resumen.json`` (con los tiempos), ``entorno.json`` y el marcador.

5. Junta los pliegues con ``juntar`` de la v2-04: ``resumen_cv.json``, ``tabla_cv.md`` y las
   predicciones unidas, en el mismo formato, más la clave ``revisor_a`` (extractor, tiempo de
   extracción, tiempos por pliegue, coseno y clasificador).
"""

import argparse
import json
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.config import load_config
from src.data.propio import validar_reglas
from src.data.publicos import leer_metadata
from src.eval.salidas import escribir_csv
from src.experimentos.privacidad import mostrar, sanear
from src.pipeline.config_lechuga import cargar_config_pipeline
from src.pipeline.lechuga import FABRICAS, Modelo, leer_referencia
from src.pipeline.prueba_cv import (
    comprobar_tomas_prueba,
    config_para_pliegue,
    escribir_predicciones,
    leer_tomas,
    predecir_pliegue,
)
from src.train.entorno import versiones_paquetes
from src.train.entrenar import _ID_EJECUCION
from src.train.etapa2 import cv
from src.train.etapa2.cv_ejecutar import juntar, lechugas_con_rot, variedades_de
from src.train.etapa2.datos import codificar, leer_recortes
from src.train.etapa2.entrenar import entorno_etapa2, resolver_dispositivo
from src.train.etapa2.metricas import evaluar_conjunto, separar_matrices
from src.train.revisor_a.cache import Cache, leer_cache, nombre_cache
from src.train.revisor_a.clasificador import ajustar_pliegue, predecir_grupos, predecir_indices
from src.train.revisor_a.config import ConfigRevisorA, cargar_config_revisor_a
from src.train.revisor_a.extraer import ExtractorCargado, crear_extractor_timm, vectores_de_imagenes
from src.utils.env import _sin_datos_personales

RAIZ = Path(__file__).resolve().parents[3]
CONFIG_POR_DEFECTO = RAIZ / "configs" / "train" / "revisor_a.yaml"
ARCHIVO_COSENO = "coseno_cache.csv"


def _escribir_json(ruta: Path, datos) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")


def _leer_json(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8"))


def entorno_revisor_a(raiz: Path = RAIZ) -> dict:
    """El entorno de la etapa 2 (versiones, GPU, commit, timm) más la versión de scikit-learn."""
    env = entorno_etapa2(raiz)
    env["scikit_learn"] = _sin_datos_personales(versiones_paquetes(("scikit-learn",))
                                                ["scikit-learn"])  # fmt: skip
    return env


class ClasificadorEnVivo:
    """El "clasificador" que recibe ``procesar_toma``: extractor congelado + clasificadores.

    En lenguaje llano: recibe los recortes BGR del pipeline, los convierte en vectores con el
    extractor (mismo preprocesado que la caché) y los clasifica con los modelos del pliegue. Guarda
    cada vector, en el orden en que llegan, para compararlo después con la caché.
    """

    def __init__(self, extractor: ExtractorCargado, modelos: Mapping):
        self.extractor, self.modelos = extractor, modelos
        self.vectores: list[np.ndarray] = []

    def __call__(self, recortes: Sequence[np.ndarray]) -> list[dict]:
        vectores = vectores_de_imagenes(self.extractor, list(recortes))
        self.vectores.extend(vectores)
        return predecir_grupos(self.modelos, vectores)


def _coseno(a: np.ndarray, b: np.ndarray) -> float | None:
    normas = float(np.linalg.norm(a) * np.linalg.norm(b))
    return None if normas == 0 else float(np.dot(a, b) / normas)


def coseno_con_cache(filas_foto: Sequence[Mapping], vivos: Sequence[np.ndarray], cache: Cache,
                     mapa: Mapping[str, str], *, pliegue: int
                     ) -> tuple[list[dict], dict]:  # fmt: skip
    """Coseno entre el vector en vivo de cada foto de prueba y el de su recorte en la caché.

    En lenguaje llano: ``procesar_toma`` llama al clasificador una vez por foto (1 repetición, sin
    calentamiento) y en el orden de ``filas_foto``, así que el vector k-ésimo es el de la fila
    k-ésima. ``mapa`` dice qué recorte del dataset salió de cada foto (``image_id`` = nombre de
    ``imagen_origen`` sin extensión). Una foto sin recorte en la caché se apunta sin coseno.

    Devuelve ``(filas para coseno_cache.csv, resumen)`` con ``n``, ``sin_cache``, ``minimo``,
    ``mediana`` y ``media``. Error (``RuntimeError``) si no hay un vector por foto.
    """
    if len(vivos) != len(filas_foto):
        raise RuntimeError(f"hay {len(vivos)} vectores en vivo y {len(filas_foto)} fotos: el "
                           "clasificador no se llamó una vez por foto")  # fmt: skip
    con_recorte = [i for i, f in enumerate(filas_foto) if f["image_id"] in mapa]
    guardados = cache.filas([mapa[filas_foto[i]["image_id"]] for i in con_recorte])
    valores = dict(zip(con_recorte, (_coseno(np.asarray(vivos[i]), g)
                                     for i, g in zip(con_recorte, guardados, strict=True)),
                       strict=True))  # fmt: skip
    filas = [{"pliegue": pliegue, "image_id": f["image_id"], "recorte_id": mapa.get(f["image_id"]),
              "coseno": valores.get(i)} for i, f in enumerate(filas_foto)]  # fmt: skip
    medidos = [v for v in valores.values() if v is not None]
    resumen = {
        "n": len(medidos),
        "sin_cache": len(filas_foto) - len(con_recorte),
        "minimo": min(medidos) if medidos else None,
        "mediana": statistics.median(medidos) if medidos else None,
        "media": statistics.fmean(medidos) if medidos else None,
    }
    return filas, resumen


def _folds_dados(config: ConfigRevisorA, raiz: Path) -> dict | None:
    ruta = config.validacion_cruzada.folds_de
    if ruta is None:
        return None
    if not (raiz / ruta).is_file():
        raise FileNotFoundError(
            f"No existe {ruta} (validacion_cruzada.folds_de): copia allí el folds.json de exp008 "
            "o pon null para repartir con la semilla"
        )
    return _leer_json(raiz / ruta)


def ejecutar_cv_revisor_a(
    config: ConfigRevisorA,
    exp_id: str,
    *,
    extractor: str | None = None,
    smoke: bool = False,
    raiz: Path = RAIZ,
    crear_extractor=crear_extractor_timm,
    fabricas=None,
    entorno=None,
    reloj=time.perf_counter,
) -> dict:
    """Ejecuta (o reanuda) la CV por lechuga del revisor A. Devuelve el resumen de la CV.

    ``extractor`` es la clave del YAML (``None`` = ``extractor``). ``crear_extractor``,
    ``fabricas`` (``detector``), ``entorno`` y ``reloj`` se pueden sustituir al probar.

    Errores: ``ValueError`` (exp-id, la ejecución anterior no coincide, fuga, caché de otro
    dataset...) y ``FileNotFoundError`` (falta la caché, ``folds_de`` o los datos).
    """
    opciones = config.validacion_cruzada
    if not _ID_EJECUCION.fullmatch(exp_id or ""):
        raise ValueError(f"exp-id no válido: {exp_id!r} (solo letras, números, '-', '_' y '.', "
                         "sin espacios ni barras, y sin empezar por un punto)")  # fmt: skip
    elegido = config.elegir_extractor(extractor)
    estado = raiz / config.salida / exp_id
    if estado.is_dir() and any(estado.iterdir()) and not (estado / cv.PLIEGUES_JSON).is_file():
        raise ValueError(f"La ejecución '{exp_id}' ya existe en {config.salida}/ y no es una "
                         "validación cruzada: usa otro --exp-id")  # fmt: skip
    entorno = entorno or (lambda: entorno_revisor_a(raiz))
    fabricas = {**FABRICAS, **(fabricas or {})}

    # 1. Datos, caché y pipeline (sin cargar modelos).
    dataset = raiz / config.dataset
    recortes = dataset / "recortes.csv"
    tabla, _ = leer_recortes(dataset, admitir_cv=True)
    nombre = nombre_cache(elegido.timm, elegido.lado, smoke=smoke)
    carpeta_cache = raiz / config.carpeta_caracteristicas
    cache = leer_cache(carpeta_cache, nombre, recortes)
    avisos = []
    if smoke:  # la caché smoke solo tiene parte de las públicas: se entrena con esas
        con_vector = cache.contiene(list(tabla["recorte_id"]))
        tabla = tabla[con_vector].reset_index(drop=True)
        avisos.append(f"smoke: solo los {len(tabla)} recortes de la caché {nombre}")
    ruta_metadata = raiz / opciones.metadata
    metadata = leer_metadata(ruta_metadata)
    if metadata is None:
        raise FileNotFoundError(f"No existe {opciones.metadata}")
    fuente = config.fuente_propia
    variedades = variedades_de(tabla, metadata, fuente)
    pipeline = cargar_config_pipeline(raiz / opciones.pipeline)
    reglas = validar_reglas(load_config(raiz / pipeline.reglas_nombre))
    tabla_salida = load_config(raiz / pipeline.tabla_salida)
    entradas = [raiz / carpeta for carpeta in opciones.entradas]
    dispositivo = resolver_dispositivo(config.dispositivo)
    dados = _folds_dados(config, raiz)

    # 2. Estado: folds.json y huellas (se leen al reanudar).
    con_rot = lechugas_con_rot(metadata, fuente, variedades)
    usada = {
        **config.a_diccionario(),
        "extractor_usado": elegido.nombre,
        "smoke": smoke,
        "huella_caracteristicas": cv.huella_archivo(carpeta_cache / f"{nombre}.npy"),
    }
    folds = cv.preparar_estado(estado, config=usada, k=opciones.k, semilla=config.semilla,
                               variedades=variedades, recortes=recortes, con_rot=con_rot,
                               folds_dados=dados)  # fmt: skip
    huellas = cv.leer_huellas(estado)
    if dados is not None:
        propio = cv.crear_folds(variedades, opciones.k, config.semilla, con_rot)
        if [p["prueba"] for p in propio["pliegues"]] != [p["prueba"] for p in dados["pliegues"]]:
            avisos.append(f"el reparto de {opciones.folds_de} no es el que daría la semilla "
                          f"{config.semilla}: se usa el de {opciones.folds_de}")  # fmt: skip
    if not (estado / "config_usada.yaml").is_file():
        guardada = {**config.a_diccionario(), "ejecucion": {
            "exp_id": exp_id, "extractor": elegido.nombre, "smoke": smoke}}  # fmt: skip
        (estado / "config_usada.yaml").write_text(
            yaml.safe_dump(guardada, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # 3. Comprobación previa de las tomas de prueba.
    previa = comprobar_tomas_prueba(entradas, reglas, ruta_metadata, sorted(variedades), fuente)
    print(f"Comprobación previa: {previa['tomas']} tomas y {previa['fotos']} fotos de prueba "
          f"({len(previa['tomas_incompletas'])} tomas incompletas)", flush=True)  # fmt: skip

    # 4. Pliegues.
    propias = tabla[tabla["fuente"] == fuente]
    mapa = {Path(o).stem: r for o, r in zip(propias["imagen_origen"], propias["recorte_id"],
                                            strict=True)}  # fmt: skip
    pliegues = folds["pliegues"][: opciones.smoke_pliegues] if smoke else folds["pliegues"]
    modelos_cargados: dict = {}
    for pliegue in pliegues:
        numero = pliegue["pliegue"]
        carpeta = estado / f"pliegue_{numero}"
        if cv.pliegue_hecho(carpeta):
            print(f"Pliegue {numero}/{len(folds['pliegues'])}: ya hecho, se salta", flush=True)
            continue
        print(f"Pliegue {numero}/{len(folds['pliegues'])}: prueba {', '.join(pliegue['prueba'])}",
              flush=True)  # fmt: skip
        if carpeta.exists():  # un intento a medias: se aparta, no se borra
            cv.apartar(carpeta)
        if not modelos_cargados:  # una sola vez por proceso
            modelos_cargados["env"] = entorno()
            modelos_cargados["detector"] = fabricas["detector"](config_para_pliegue(
                pipeline, pipeline.clasificador_pesos, dispositivo), raiz)  # fmt: skip
            cargado = crear_extractor(elegido, dispositivo)
            if cargado.lado != elegido.lado:
                raise ValueError(f"el extractor cargado usa {cargado.lado} px y la caché es de "
                                 f"{elegido.lado}")  # fmt: skip
            modelos_cargados["extractor"] = cargado
        _hacer_pliegue(config, pliegue, carpeta, tabla, cache, mapa, entradas, reglas,
                       tabla_salida, pipeline, ruta_metadata, modelos_cargados, smoke=smoke,
                       dispositivo=dispositivo, reloj=reloj)  # fmt: skip
        cv.copiar_pliegue(carpeta, carpeta, pliegue=numero, huellas=huellas)
        print(f"Pliegue {numero} hecho en {mostrar(carpeta, raiz)}", flush=True)

    # 5. Unión y métricas, con lo propio del revisor A.
    hechos = [p["pliegue"] for p in pliegues
              if cv.pliegue_hecho(estado / f"pliegue_{p['pliegue']}")]  # fmt: skip
    resumenes = {n: _leer_json(estado / f"pliegue_{n}" / "resumen.json") for n in hechos}
    extra = {"revisor_a": {
        "extractor": {"nombre": elegido.nombre, "timm": elegido.timm,
                      "licencia": elegido.licencia, "lado": elegido.lado,
                      "dim": cache.meta.get("dim")},
        "cache": {"archivo": nombre, "n": cache.meta.get("n"),
                  "tiempo_extraccion_s": cache.meta.get("tiempo_extraccion_s"),
                  "dispositivo": cache.meta.get("dispositivo")},
        "clasificador": config.a_diccionario()["clasificador"],
        "sobremuestreo_propio": config.sobremuestreo_propio,
        "folds_de": opciones.folds_de,
        "tiempos_por_pliegue": {str(n): r["tiempos"] for n, r in resumenes.items()},
        "coseno_cache_por_pliegue": {str(n): r["coseno_cache"] for n, r in resumenes.items()},
        "avisos": avisos,
    }}  # fmt: skip
    for aviso in avisos:
        print(f"AVISO: {aviso}")
    return juntar(estado, folds, metadata, previa, huellas, exp_id=exp_id, k=opciones.k,
                  smoke=smoke, n_pliegues=len(pliegues), smoke_tomas=opciones.smoke_tomas,
                  raiz=raiz, extra=extra)  # fmt: skip


def _hacer_pliegue(config: ConfigRevisorA, pliegue: Mapping, carpeta: Path, tabla: pd.DataFrame,
                   cache: Cache, mapa: Mapping[str, str], entradas, reglas, tabla_salida,
                   pipeline, ruta_metadata: Path, cargados: Mapping, *, smoke: bool,
                   dispositivo: str, reloj) -> None:  # fmt: skip
    """Un pliegue en ``carpeta``: datos, fuga, ajuste, test público, predicción y coseno."""
    opciones = config.validacion_cruzada
    numero, prueba = pliegue["pliegue"], pliegue["prueba"]
    fuente = config.fuente_propia
    entrenamiento, de_prueba = cv.tabla_pliegue(tabla, prueba, fuente)
    train = entrenamiento[entrenamiento["particion"] == "train"].reset_index(drop=True)
    test = entrenamiento[entrenamiento["particion"] == "test"].reset_index(drop=True)
    tomas = leer_tomas(entradas, reglas, set(prueba))
    if smoke:
        tomas = dict(list(tomas.items())[: opciones.smoke_tomas])
    fotos = [foto for _, lista in tomas.values() for foto in lista]
    fuga = cv.comprobar_sin_fuga(entrenamiento, fuente, [f.image_id for f in fotos], prueba)

    # Ajuste con los vectores de la caché del train del pliegue (y nada más).
    inicio = reloj()
    modelos, datos = ajustar_pliegue(cache.filas(list(train["recorte_id"])), train,
                                     config.clasificador, fuente=fuente,
                                     factor=config.sobremuestreo_propio)  # fmt: skip
    ajuste_s = reloj() - inicio

    # daño_bio (y lo que haya) en yssp/phs test, como el "test" de la v2-04.
    evaluacion, matrices = None, None
    if not test.empty:
        predicciones = predecir_indices(modelos, cache.filas(list(test["recorte_id"])))
        evaluacion, matrices = separar_matrices(evaluar_conjunto(
            codificar(test), predicciones, list(test["fuente"]), datos["clases_mayoritarias"]))

    # Lechugas de prueba: el pipeline de la v2-03 sin cambios, con este clasificador.
    clasificador = ClasificadorEnVivo(cargados["extractor"], modelos)
    config_pliegue = config_para_pliegue(pipeline, pipeline.clasificador_pesos, dispositivo)
    referencia = leer_referencia(ruta_metadata, fotos, reglas)
    inicio = reloj()
    resultado = predecir_pliegue(tomas, cargados["detector"], Modelo(clasificador, None),
                                 config_pliegue, reglas, tabla_salida, referencia,
                                 pliegue=numero)  # fmt: skip
    prediccion_s = reloj() - inicio
    filas_coseno, coseno = coseno_con_cache(resultado["filas_foto"], clasificador.vectores, cache,
                                            mapa, pliegue=numero)  # fmt: skip

    escribir_predicciones(carpeta, resultado)
    escribir_csv(carpeta / ARCHIVO_COSENO, ("pliegue", "image_id", "recorte_id", "coseno"),
                 filas_coseno)  # fmt: skip
    resumen = {
        "pliegue": numero,
        "smoke": smoke,
        "prueba": {"lechugas": list(prueba), "recortes_dataset": len(de_prueba),
                   "tomas": len(tomas), "fotos": len(fotos),
                   "tomas_incompletas": resultado["tomas_incompletas"]},
        "fuga": fuga,
        "datos": datos,
        "test": evaluacion,
        "tiempos": {"ajuste_s": round(ajuste_s, 3), "prediccion_s": round(prediccion_s, 3)},
        "coseno_cache": coseno,
        "avisos": [*datos["avisos"], *resultado["avisos"]],
    }  # fmt: skip
    _escribir_json(carpeta / "resumen.json", json.loads(json.dumps(resumen)))
    if matrices is not None:
        _escribir_json(carpeta / "matrices_confusion.json", {"test": matrices})
    _escribir_json(carpeta / "entorno.json", cargados["env"])


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.train.revisor_a.cv",
        description="Validación cruzada por lechuga (v2-04) del revisor A: extractor congelado "
        "+ clasificador simple por grupo. Guarda en runs/<exp-id>/.",
    )
    parser.add_argument("--config", type=Path, default=CONFIG_POR_DEFECTO,
                        help="YAML del revisor A")  # fmt: skip
    parser.add_argument("--exp-id", required=True, help="nombre de la carpeta runs/<exp-id>/")
    parser.add_argument("--extractor", default=None,
                        help="clave de 'extractores' (por defecto, 'extractor' del YAML)")
    parser.add_argument("--smoke", action="store_true",
                        help="caché .smoke, smoke_pliegues pliegues y smoke_tomas tomas de prueba")
    parser.add_argument("--raiz", type=Path, default=RAIZ,
                        help="raíz a la que son relativas las rutas")  # fmt: skip
    return parser


def main(argv: list[str] | None = None, **inyecciones) -> int:
    """Ejecuta la CV. Devuelve 0 si va bien y 1 si hay un error (con mensaje saneado).

    ``inyecciones`` (``crear_extractor``, ``fabricas``, ``entorno``, ``reloj``) se pasan a
    ``ejecutar_cv_revisor_a``: sirven para probarlo sin modelos de verdad.
    """
    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(errors="replace")
    args = crear_parser().parse_args(argv)
    try:
        config = cargar_config_revisor_a(args.config)
        ejecutar_cv_revisor_a(config, args.exp_id, extractor=args.extractor, smoke=args.smoke,
                              raiz=args.raiz, **inyecciones)  # fmt: skip
    except (ValueError, OSError, ImportError, RuntimeError, yaml.YAMLError) as error:
        print(f"ERROR: {sanear(str(error), args.raiz)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
