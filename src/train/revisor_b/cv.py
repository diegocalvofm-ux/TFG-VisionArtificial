"""Validación cruzada por lechuga del revisor B (PatchCore) y su combinación con exp008.

Uso (desde la raíz del repositorio):
    python -m src.train.revisor_b.cv --config configs/train/revisor_b.yaml --exp-id <id> \
        [--extractor wrn50|dinov2_s14] [--smoke]

Qué hace, en lenguaje llano, en este orden (los pasos y el estado son los de la v2-04 y el revisor
A, y se reutilizan sus funciones):

1. Lee ``recortes.csv``, la variedad de cada lechuga (``metadata.csv``), el YAML del pipeline
   (RF-DETR de exp002, recorte y JPEG 95, como exp008) y las predicciones de exp008.
2. Estado en ``runs/<exp-id>/``: ``folds.json`` (el de exp008) y ``huellas.json``. La huella de
   la config incluye la de ``predicciones_toma.csv`` de exp008.
3. Comprobaciones previas, sin cargar modelos: las tomas de prueba están en las entradas y en
   ``metadata.csv``, y exp008 tiene exactamente esas tomas, cada lechuga en su mismo pliegue.
4. Una vez por proceso: el extractor, RF-DETR y las características de parche de las fotos sanas
   (C, F y G) de ``recortes.csv``. Calcularlas una vez para todos los pliegues no es una fuga: el
   extractor es una función fija que no ve etiquetas; lo que depende de los datos (bancos y
   umbrales) se hace dentro de cada pliegue solo con su train.
5. Para cada pliegue sin ``HECHO.json``:

   - las sanas de su train (las lechugas de prueba fuera, comprobado dos veces);
   - por tipo de lechuga: el umbral dejando una lechuga fuera (``umbral.py``) y el banco final
     con todas sus sanas;
   - sus lechugas de prueba por el pipeline de la v2-03 SIN cambios (``predecir_pliegue`` →
     ``procesar_toma``): mismas fotos, mismo RF-DETR, mismo recorte y JPEG 95 que exp008. El
     "clasificador" que recibe es ``CapturaRecortes``: guarda cada recorte y devuelve una
     predicción neutra que no se usa;
   - puntúa las vistas C, F y G con el banco de su tipo; la toma es anómala si alguna supera el
     umbral;
   - escribe predicciones, umbrales, mapas de parche, recortes (para los mosaicos), resumen y el
     marcador.

6. Junta los pliegues (``juntar_pliegues`` de la v2-04), mide la detección (por toma primero) y
   combina con exp008: "anómala y ACCEPT → REVIEW". Escribe ``resumen_cv.json``,
   ``tabla_cv.md``, las predicciones unidas, ``umbrales.json`` y ``mapas/mosaico_calor.jpg``.
"""

import argparse
import json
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
from src.data.schema import GROUPS
from src.eval.salidas import escribir_csv
from src.experimentos.privacidad import mostrar, sanear
from src.pipeline.config_lechuga import cargar_config_pipeline
from src.pipeline.imagenes import guardar_imagen, leer_imagen
from src.pipeline.lechuga import FABRICAS, Modelo, leer_referencia
from src.pipeline.prueba_cv import (
    comprobar_tomas_prueba,
    config_para_pliegue,
    leer_tomas,
    predecir_pliegue,
)
from src.train.entrenar import _ID_EJECUCION
from src.train.etapa2 import cv
from src.train.etapa2.cv_ejecutar import lechugas_con_rot, variedades_de
from src.train.etapa2.cv_metricas import _sesion_por_toma, calcular_resumen_cv, juntar_pliegues
from src.train.etapa2.datos import leer_recortes
from src.train.etapa2.entrenar import entorno_etapa2, resolver_dispositivo
from src.train.revisor_a.cv import _folds_dados
from src.train.revisor_b.config import ConfigRevisorB, cargar_config_revisor_b
from src.train.revisor_b.datos import (
    GRUPOS_ASPECTO,
    VISTAS_NORMALES,
    combinar_salida,
    defectos_aspecto,
    estado_de,
    fotos_sanas,
)
from src.train.revisor_b.extractor import (
    ExtractorParches,
    caracteristicas_parche,
    crear_extractor_parches,
    recorte_cuadrado,
)
from src.train.revisor_b.mapas import (
    crear_mosaico,
    elegir_ejemplos,
    mapa_calor,
    rotulo_de,
    superponer,
)
from src.train.revisor_b.metricas import NOTA_FOTO, evaluar_deteccion, generar_tabla_md, techo_regla
from src.train.revisor_b.patchcore import construir_banco, puntuar
from src.train.revisor_b.umbral import umbral_dejando_una_fuera

RAIZ = Path(__file__).resolve().parents[3]
CONFIG_POR_DEFECTO = RAIZ / "configs" / "train" / "revisor_b.yaml"
METRICA_PRINCIPAL = "auroc_deteccion_toma"
ARCHIVO_FOTO, ARCHIVO_TOMA = "predicciones_foto.csv", "predicciones_toma.csv"
COLUMNAS_FOTO = ("pliegue", "image_id", "lechuga_id", "estado", "vista", "tipo", "puntuacion",
                 "umbral", "normalizada", "anomala", "defecto_ref", "defectos_ref")  # fmt: skip
COLUMNAS_TOMA = ("pliegue", "lechuga_id", "estado", "tipo", "vistas_puntuadas", "puntuacion",
                 "umbral", "normalizada", "vista_max", "anomala", "defecto_ref", "defectos_ref",
                 "defecto_solo_base")  # fmt: skip
# Lo que "predice" CapturaRecortes: la primera etiqueta de cada grupo. No se usa para nada; solo
# deja que procesar_toma termine su trabajo (combinar vistas, salida global, mosaico).
PREDICCION_NEUTRA = {g: {"etiqueta": e[0], "probabilidades": {e[0]: 1.0}}
                     for g, e in GROUPS.items()}  # fmt: skip
_DECIMALES = 6


def _escribir_json(ruta: Path, datos) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")


def _leer_json(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8"))


def _leer_csv(ruta: Path) -> pd.DataFrame:
    return pd.read_csv(ruta, dtype=str, keep_default_na=False, encoding="utf-8")


class CapturaRecortes:
    """El "clasificador" que recibe ``procesar_toma``: guarda los recortes, no clasifica.

    En lenguaje llano: así las fotos de prueba pasan por exactamente el mismo código que en
    exp008 (lectura con EXIF, RF-DETR, recorte, JPEG 95) sin copiarlo. ``procesar_toma`` lo llama
    una vez por foto (1 pasada, sin calentamiento) y en el orden de ``filas_foto``.
    """

    def __init__(self):
        self.recortes: list[np.ndarray] = []

    def __call__(self, recortes: Sequence[np.ndarray]) -> list[dict]:
        self.recortes.extend(recortes)
        return [PREDICCION_NEUTRA for _ in recortes]


def _defectos(fila: Mapping) -> list[str] | None:
    """Defectos de aspecto de la referencia de una fila del pipeline (columnas ``<grupo>_ref``)."""
    return defectos_aspecto({g: fila.get(f"{g}_ref") for g in GRUPOS_ASPECTO})


def _como_texto(defectos: list[str] | None) -> tuple[int | None, str]:
    return (None, "") if defectos is None else (int(bool(defectos)), ";".join(defectos))


def _caracteristicas_sanas(extractor: ExtractorParches, sanas: pd.DataFrame,
                           tamano_lote: int) -> dict[str, np.ndarray]:  # fmt: skip
    """``{recorte_id: (alto, ancho, dim)}`` de las sanas, leyendo sus recortes del dataset."""
    imagenes = [leer_imagen(ruta) for ruta in sanas["ruta"]]
    mapas = caracteristicas_parche(extractor, imagenes, tamano_lote)
    return dict(zip(sanas["recorte_id"], mapas, strict=True))


def comprobar_exp008(tomas_exp008: pd.DataFrame, tomas_prueba: Sequence[tuple[str, str]],
                     folds: Mapping) -> None:  # fmt: skip
    """exp008 tiene las mismas tomas que la entrada y cada lechuga en el mismo pliegue.

    Si no, la combinación mezclaría tomas que exp008 no predijo, o predichas por un modelo que
    vio la lechuga. Error (``ValueError``) que nombra lo que no casa.
    """
    suyas = set(zip(tomas_exp008["lechuga_id"], tomas_exp008["estado"], strict=True))
    nuestras = set(tomas_prueba)
    problemas = []
    if faltan := sorted(nuestras - suyas):
        problemas.append(f"tomas que exp008 no tiene: {', '.join(' '.join(t) for t in faltan)}")
    if sobran := sorted(suyas - nuestras):
        problemas.append(f"tomas de exp008 que no están en la entrada: "
                         f"{', '.join(' '.join(t) for t in sobran)}")  # fmt: skip
    pliegue_de = {x: str(p["pliegue"]) for p in folds["pliegues"] for x in p["prueba"]}
    otro = sorted({x for x, p in zip(tomas_exp008["lechuga_id"], tomas_exp008["pliegue"],
                                     strict=True) if pliegue_de.get(x) != str(p)})  # fmt: skip
    if otro:
        problemas.append(f"lechugas en otro pliegue que en folds.json: {', '.join(otro)}")
    if problemas:
        raise ValueError("Las predicciones de exp008 no casan con esta CV: " + "; ".join(problemas))


def ejecutar_cv_revisor_b(
    config: ConfigRevisorB,
    exp_id: str,
    *,
    extractor: str | None = None,
    smoke: bool = False,
    raiz: Path = RAIZ,
    crear_extractor=crear_extractor_parches,
    fabricas=None,
    entorno=None,
    reloj=time.perf_counter,
) -> dict:
    """Ejecuta (o reanuda) la CV del revisor B y la combina con exp008. Devuelve el resumen.

    ``crear_extractor``, ``fabricas`` (``detector``), ``entorno`` y ``reloj`` se pueden
    sustituir al probar. Errores: ``ValueError`` (exp-id, ejecución anterior distinta, fuga,
    exp008 que no casa, umbral imposible) y ``FileNotFoundError`` (faltan datos o exp008).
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
    entorno = entorno or (lambda: entorno_etapa2(raiz))
    fabricas = {**FABRICAS, **(fabricas or {})}

    # 1. Datos, pipeline y exp008 (sin cargar modelos).
    dataset = raiz / config.dataset
    recortes = dataset / "recortes.csv"
    tabla, _ = leer_recortes(dataset, admitir_cv=True)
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
    carpeta_exp008 = raiz / config.exp008_carpeta
    rutas_exp008 = {n: carpeta_exp008 / n for n in (ARCHIVO_FOTO, ARCHIVO_TOMA)}
    if faltan := [n for n, r in rutas_exp008.items() if not r.is_file()]:
        raise FileNotFoundError(f"Faltan {', '.join(faltan)} en {config.exp008_carpeta} "
                                "(exp008.carpeta)")  # fmt: skip
    tomas_exp008 = _leer_csv(rutas_exp008[ARCHIVO_TOMA])
    fotos_exp008 = _leer_csv(rutas_exp008[ARCHIVO_FOTO])

    # 2. Estado.
    usada = {**config.a_diccionario(), "extractor_usado": elegido.nombre, "smoke": smoke,
             "huella_exp008_tomas": cv.huella_archivo(rutas_exp008[ARCHIVO_TOMA])}  # fmt: skip
    folds = cv.preparar_estado(estado, config=usada, k=opciones.k, semilla=config.semilla,
                               variedades=variedades, recortes=recortes,
                               con_rot=lechugas_con_rot(metadata, fuente, variedades),
                               folds_dados=dados)  # fmt: skip
    huellas = cv.leer_huellas(estado)
    if not (estado / "config_usada.yaml").is_file():
        guardada = {**config.a_diccionario(), "ejecucion": {
            "exp_id": exp_id, "extractor": elegido.nombre, "smoke": smoke}}  # fmt: skip
        (estado / "config_usada.yaml").write_text(
            yaml.safe_dump(guardada, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # 3. Comprobaciones previas.
    previa = comprobar_tomas_prueba(entradas, reglas, ruta_metadata, sorted(variedades), fuente)
    comprobar_exp008(tomas_exp008, list(leer_tomas(entradas, reglas, set(variedades))), folds)
    print(f"Comprobación previa: {previa['tomas']} tomas y {previa['fotos']} fotos de prueba; "
          "exp008 tiene las mismas tomas", flush=True)  # fmt: skip

    # 4. y 5. Pliegues.
    pliegues = folds["pliegues"][: opciones.smoke_pliegues] if smoke else folds["pliegues"]
    sanas_todas = fotos_sanas(tabla, fuente)
    cargados: dict = {}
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
        if not cargados:  # una sola vez por proceso
            cargados["env"] = entorno()
            cargados["detector"] = fabricas["detector"](config_para_pliegue(
                pipeline, pipeline.clasificador_pesos, dispositivo), raiz)  # fmt: skip
            cargados["extractor"] = crear_extractor(elegido, dispositivo,
                                                    config.patchcore.vecindario)  # fmt: skip
            inicio = reloj()
            cargados["sanas"] = _caracteristicas_sanas(cargados["extractor"], sanas_todas,
                                                       config.batch_size)  # fmt: skip
            cargados["sanas_s"] = reloj() - inicio
            print(f"Características de {len(sanas_todas)} fotos sanas en "
                  f"{cargados['sanas_s']:.1f} s", flush=True)  # fmt: skip
        _hacer_pliegue(config, pliegue, carpeta, tabla, variedades, entradas, reglas,
                       tabla_salida, pipeline, ruta_metadata, cargados, smoke=smoke,
                       dispositivo=dispositivo, reloj=reloj)  # fmt: skip
        cv.copiar_pliegue(carpeta, carpeta, pliegue=numero, huellas=huellas)
        print(f"Pliegue {numero} hecho en {mostrar(carpeta, raiz)}", flush=True)

    # 6. Unión, métricas y combinación.
    return juntar_revisor_b(config, elegido, estado, folds, metadata, previa, huellas,
                            tomas_exp008, fotos_exp008, exp_id=exp_id, smoke=smoke,
                            n_pliegues=len(pliegues), raiz=raiz)  # fmt: skip


def _bancos_del_pliegue(config: ConfigRevisorB, sanas: pd.DataFrame, caracteristicas: Mapping,
                        variedades: Mapping[str, str], numero: int, reloj
                        ) -> tuple[dict, dict]:  # fmt: skip
    """Por tipo de lechuga: umbral dejando una fuera y banco final. ``(bancos, informacion)``."""
    bancos, info = {}, {}
    for tipo in sorted(set(variedades.values())):
        suyas = sanas[sanas["lechuga_id"].map(variedades) == tipo]
        contexto = f"pliegue {numero}, {tipo}"
        if suyas.empty:
            raise ValueError(f"{contexto}: no hay ninguna foto sana en train: no se puede "
                             "construir el banco")  # fmt: skip
        mapas = np.stack([caracteristicas[r] for r in suyas["recorte_id"]])
        lechugas = list(suyas["lechuga_id"])
        estados = [estado_de(o) for o in suyas["imagen_origen"]]
        inicio = reloj()
        umbral = umbral_dejando_una_fuera(mapas, lechugas, estados, config.patchcore,
                                          config.percentil, construir=construir_banco,
                                          contexto=contexto)  # fmt: skip
        medio = reloj()
        banco = construir_banco(mapas, lechugas, config.patchcore)
        bancos[tipo] = (banco, umbral["umbral"])
        info[tipo] = {
            **umbral,
            "fotos_sanas": len(suyas),
            "fotos_sanas_por_lechuga": {x: lechugas.count(x) for x in sorted(set(lechugas))},
            "banco": {"parches_antes": banco.n_original, "parches": len(banco.parches),
                      "dim": banco.dim, "lechugas": list(banco.lechugas)},
            "tiempos": {"umbral_s": round(medio - inicio, 3), "banco_s": round(reloj() - medio, 3)},
        }  # fmt: skip
    return bancos, info


def _hacer_pliegue(config: ConfigRevisorB, pliegue: Mapping, carpeta: Path, tabla: pd.DataFrame,
                   variedades: Mapping[str, str], entradas, reglas, tabla_salida, pipeline,
                   ruta_metadata: Path, cargados: Mapping, *, smoke: bool, dispositivo: str,
                   reloj) -> None:  # fmt: skip
    """Un pliegue en ``carpeta``: sanas del train, bancos y umbrales, prueba y salidas."""
    opciones = config.validacion_cruzada
    numero, prueba = pliegue["pliegue"], pliegue["prueba"]
    fuente = config.fuente_propia
    entrenamiento, _ = cv.tabla_pliegue(tabla, prueba, fuente)
    train = entrenamiento[(entrenamiento["fuente"] == fuente)
                          & (entrenamiento["particion"] == "train")]  # fmt: skip
    tomas = leer_tomas(entradas, reglas, set(prueba))
    if smoke:
        tomas = dict(list(tomas.items())[: opciones.smoke_tomas])
    fotos = [foto for _, lista in tomas.values() for foto in lista]
    fuga = cv.comprobar_sin_fuga(entrenamiento, fuente, [f.image_id for f in fotos], prueba)
    sanas = fotos_sanas(train, fuente)
    if colados := sorted(set(sanas["lechuga_id"]) & set(prueba)):  # no puede pasar
        raise ValueError(f"FUGA: lechugas de prueba entre las sanas del banco: {colados}")

    bancos, info = _bancos_del_pliegue(config, sanas, cargados["sanas"], variedades, numero, reloj)

    # Prueba: el pipeline de exp008 sin cambios, capturando los recortes.
    captura = CapturaRecortes()
    config_pliegue = config_para_pliegue(pipeline, pipeline.clasificador_pesos, dispositivo)
    referencia = leer_referencia(ruta_metadata, fotos, reglas)
    inicio = reloj()
    resultado = predecir_pliegue(tomas, cargados["detector"], Modelo(captura, None),
                                 config_pliegue, reglas, tabla_salida, referencia,
                                 pliegue=numero)  # fmt: skip
    prediccion_s = reloj() - inicio
    filas_pipeline = resultado["filas_foto"]
    if len(captura.recortes) != len(filas_pipeline):
        raise RuntimeError(f"hay {len(captura.recortes)} recortes y {len(filas_pipeline)} fotos: "
                           "el clasificador no se llamó una vez por foto")  # fmt: skip

    # Puntuación de las vistas C, F y G con el banco de su tipo.
    inicio = reloj()
    extractor = cargados["extractor"]
    filas_foto, mapas_guardar = [], {}
    (carpeta / "recortes").mkdir(parents=True, exist_ok=True)
    for i, fila in enumerate(filas_pipeline):
        if fila["vista"] not in VISTAS_NORMALES:
            continue
        tipo = variedades[fila["lechuga_id"]]
        banco, umbral = bancos[tipo]
        recorte = captura.recortes[i]
        mapas = caracteristicas_parche(extractor, [recorte], 1)
        puntuacion, por_parche = puntuar(banco, mapas, config.patchcore.lote)
        valor = float(puntuacion[0])
        defecto, defectos = _como_texto(_defectos(fila))
        filas_foto.append({
            "pliegue": numero, "image_id": fila["image_id"], "lechuga_id": fila["lechuga_id"],
            "estado": fila["estado"], "vista": fila["vista"], "tipo": tipo,
            "puntuacion": round(valor, _DECIMALES), "umbral": round(umbral, _DECIMALES),
            "normalizada": round(valor / umbral, _DECIMALES), "anomala": int(valor > umbral),
            "defecto_ref": defecto, "defectos_ref": defectos,
        })  # fmt: skip
        mapas_guardar[fila["image_id"]] = por_parche[0].astype(np.float32)
        guardar_imagen(carpeta / "recortes" / f"{fila['image_id']}.jpg",
                       recorte_cuadrado(extractor, recorte), calidad_jpeg=90)  # fmt: skip
    puntuacion_s = reloj() - inicio

    letras = {vista: letra for letra, vista in reglas.vistas.items()}
    filas_toma = [_fila_toma(t, filas_foto, numero, variedades, letras)
                  for t in resultado["filas_toma"]]
    escribir_csv(carpeta / ARCHIVO_FOTO, COLUMNAS_FOTO, filas_foto)
    escribir_csv(carpeta / ARCHIVO_TOMA, COLUMNAS_TOMA, filas_toma)
    np.savez_compressed(carpeta / "mapas.npz", **mapas_guardar)
    _escribir_json(carpeta / "umbrales.json", info)
    avisos = [a for u in info.values() for a in u["avisos"]] + resultado["avisos"]
    avisos += [f"toma {t['lechuga_id']} estado {t['estado']} sin vistas C, F ni G: no se puntúa"
               for t in filas_toma if t["vistas_puntuadas"] == ""]  # fmt: skip
    resumen = {
        "pliegue": numero,
        "smoke": smoke,
        "prueba": {"lechugas": list(prueba), "tomas": len(tomas), "fotos": len(fotos),
                   "fotos_puntuadas": len(filas_foto),
                   "tomas_incompletas": resultado["tomas_incompletas"]},
        "fuga": fuga,
        "sanas_train": {"lechugas": sorted(set(sanas["lechuga_id"])), "fotos": len(sanas)},
        "tiempos": {"caracteristicas_sanas_s": round(cargados["sanas_s"], 3),
                    "prediccion_pipeline_s": round(prediccion_s, 3),
                    "puntuacion_s": round(puntuacion_s, 3),
                    **{f"{t}_umbral_s": u["tiempos"]["umbral_s"] for t, u in info.items()},
                    **{f"{t}_banco_s": u["tiempos"]["banco_s"] for t, u in info.items()}},
        "avisos": avisos,
    }  # fmt: skip
    _escribir_json(carpeta / "resumen.json", json.loads(json.dumps(resumen)))
    _escribir_json(carpeta / "entorno.json", cargados["env"])


def _fila_toma(toma: Mapping, filas_foto: Sequence[Mapping], numero: int,
               variedades: Mapping[str, str], letras: Mapping[str, str]) -> dict:  # fmt: skip
    """Una toma: anómala si alguna de sus vistas C, F o G supera el umbral.

    ``normalizada`` y ``puntuacion`` son las de la vista con la normalizada más alta (todas las
    vistas de una toma usan el mismo banco y umbral). ``letras``: vista -> letra (C, F, G).
    ``defecto_solo_base``: la referencia de la
    toma tiene defecto pero ninguna de sus fotos C, F o G (estaba solo en la base).
    """
    suyas = [f for f in filas_foto
             if (f["lechuga_id"], f["estado"]) == (toma["lechuga_id"], toma["estado"])]  # fmt: skip
    defecto, defectos = _como_texto(_defectos(toma))
    fila = {"pliegue": numero, "lechuga_id": toma["lechuga_id"], "estado": toma["estado"],
            "tipo": variedades[toma["lechuga_id"]],
            "vistas_puntuadas": "".join(letras[f["vista"]] for f in suyas),
            "defecto_ref": defecto, "defectos_ref": defectos}  # fmt: skip
    if not suyas:
        return {**fila, "anomala": 0, "defecto_solo_base": None}
    mayor = max(suyas, key=lambda f: f["normalizada"])
    solo_base = None
    if defecto is not None and all(f["defecto_ref"] is not None for f in suyas):
        solo_base = int(defecto == 1 and not any(f["defecto_ref"] for f in suyas))
    return {**fila, "puntuacion": mayor["puntuacion"], "umbral": mayor["umbral"],
            "normalizada": mayor["normalizada"], "vista_max": mayor["vista"],
            "anomala": int(any(f["anomala"] for f in suyas)),
            "defecto_solo_base": solo_base}  # fmt: skip


def _combinacion(tomas: pd.DataFrame, tomas_exp008: pd.DataFrame, fotos_exp008: pd.DataFrame,
                 metadata: pd.DataFrame, folds: Mapping) -> tuple[dict, pd.DataFrame]:  # fmt: skip
    """exp008 sin combinar y combinada con la regla, en las mismas tablas que la v2-04.

    Devuelve ``(combinación para el resumen, tomas con salida_exp008 y salida_combinada)``.
    """
    claves = list(zip(tomas["lechuga_id"], tomas["estado"], strict=True))
    anomala = dict(zip(claves, tomas["anomala"].astype(int), strict=True))
    clave8 = list(zip(tomas_exp008["lechuga_id"], tomas_exp008["estado"], strict=True))
    sin = tomas_exp008[[c in anomala for c in clave8]].reset_index(drop=True)
    clave_sin = list(zip(sin["lechuga_id"], sin["estado"], strict=True))
    con = sin.copy()
    con["salida_global"] = [combinar_salida(s, bool(anomala[c]))
                            for s, c in zip(sin["salida_global"], clave_sin, strict=True)]
    fotos8 = fotos_exp008[[c in anomala for c in zip(fotos_exp008["lechuga_id"],
                                                     fotos_exp008["estado"], strict=True)]]
    partes = ("todas", "sesiones", "variedades")
    resumen_sin = calcular_resumen_cv(fotos8, sin, metadata, folds, {})
    resumen_con = calcular_resumen_cv(fotos8, con, metadata, folds, {})

    sesiones = _sesion_por_toma(fotos8, metadata)
    variedad = folds["variedad_por_lechuga"]
    unidas = pd.DataFrame({
        "lechuga_id": sin["lechuga_id"], "estado": sin["estado"],
        "salida_exp008": sin["salida_global"], "salida_combinada": con["salida_global"],
        "salida_global_ref": sin["salida_global_ref"],
        "sesion": [sesiones[c] for c in clave_sin],
        "variedad": sin["lechuga_id"].map(variedad),
    })  # fmt: skip
    techo = {"todas": techo_regla(unidas)}
    techo |= {s: techo_regla(unidas[unidas["sesion"] == s]) for s in sorted(set(unidas["sesion"]))}
    techo |= {v: techo_regla(unidas[unidas["variedad"] == v])
              for v in sorted(set(variedad.values()))}  # fmt: skip
    return {
        "exp008": {p: resumen_sin[p] for p in partes},
        "combinada": {p: resumen_con[p] for p in partes},
        "techo": techo,
    }, unidas


def _mosaico(config: ConfigRevisorB, estado: Path, fotos: pd.DataFrame) -> list[str]:
    """Escribe ``mapas/mosaico_calor.jpg`` con aciertos y errores; devuelve sus image_id."""
    ejemplos = elegir_ejemplos(fotos, config.fotos_mosaico)
    if ejemplos.empty:
        return []
    mapas: dict = {}  # pliegue -> mapas.npz abierto
    paneles = []
    for fila in ejemplos.to_dict("records"):
        carpeta = estado / f"pliegue_{fila['pliegue']}"
        if fila["pliegue"] not in mapas:
            mapas[fila["pliegue"]] = np.load(carpeta / "mapas.npz")
        recorte = leer_imagen(carpeta / "recortes" / f"{fila['image_id']}.jpg")
        calor = mapa_calor(mapas[fila["pliegue"]][fila["image_id"]], recorte.shape[0],
                           config.sigma)  # fmt: skip
        encima = superponer(recorte, calor, float(fila["umbral"]))
        paneles.append((np.hstack([recorte, encima]), rotulo_de(fila)))
    for archivo in mapas.values():
        archivo.close()
    (estado / "mapas").mkdir(parents=True, exist_ok=True)
    guardar_imagen(estado / "mapas" / "mosaico_calor.jpg", crear_mosaico(paneles, 3),
                   calidad_jpeg=90)  # fmt: skip
    return list(ejemplos["image_id"])


def juntar_revisor_b(config: ConfigRevisorB, elegido, estado: Path, folds: Mapping,
                     metadata: pd.DataFrame, previa: Mapping, huellas: Mapping,
                     tomas_exp008: pd.DataFrame, fotos_exp008: pd.DataFrame, *, exp_id: str,
                     smoke: bool, n_pliegues: int, raiz: Path) -> dict:  # fmt: skip
    """Paso 6: junta los pliegues hechos, mide, combina con exp008 y escribe las salidas."""
    hechos = [p["pliegue"] for p in folds["pliegues"]
              if cv.pliegue_hecho(estado / f"pliegue_{p['pliegue']}")]  # fmt: skip
    if len(hechos) < (n_pliegues if smoke else len(folds["pliegues"])):
        raise ValueError(f"Faltan pliegues por terminar: hechos {hechos} de "
                         f"{len(folds['pliegues'])}")  # fmt: skip
    fotos, tomas = juntar_pliegues(estado, folds, parcial=smoke)
    resumenes = {n: _leer_json(estado / f"pliegue_{n}" / "resumen.json") for n in hechos}
    umbrales = {str(n): _leer_json(estado / f"pliegue_{n}" / "umbrales.json") for n in hechos}

    puntuadas = tomas[tomas["normalizada"] != ""]
    deteccion_toma = evaluar_deteccion(puntuadas)
    deteccion_foto = {**evaluar_deteccion(fotos), "nota": NOTA_FOTO}
    combinacion, unidas = _combinacion(tomas, tomas_exp008, fotos_exp008, metadata, folds)
    tomas = tomas.merge(unidas[["lechuga_id", "estado", "salida_exp008", "salida_combinada",
                                "salida_global_ref", "sesion"]],
                        on=["lechuga_id", "estado"], how="left", validate="one_to_one")
    rot = [
        {"lechuga_id": t["lechuga_id"], "estado": t["estado"], "pliegue": int(t["pliegue"]),
         "normalizada_max": float(t["normalizada"]) if t["normalizada"] != "" else None,
         "anomala": bool(int(t["anomala"])), "salida_exp008": t["salida_exp008"],
         "salida_combinada": t["salida_combinada"], "salida_global_ref": t["salida_global_ref"]}
        for t in tomas.to_dict("records") if "ROT_DECAY" in t["defectos_ref"].split(";")
    ]  # fmt: skip
    mosaico = _mosaico(config, estado, fotos)

    avisos = list(folds.get("avisos", []))
    if smoke:
        avisos.append(f"smoke: solo {n_pliegues} pliegue(s) y "
                      f"{config.validacion_cruzada.smoke_tomas} toma(s) de prueba por pliegue; "
                      "las métricas no valen como resultado")  # fmt: skip
    for n in hechos:
        avisos += [f"pliegue {n}: {a}" for a in resumenes[n].get("avisos", [])]
    fugas = [resumenes[n]["fuga"] for n in hechos]
    valor = deteccion_toma["total"]["auroc"]
    resumen = {
        "exp_id": exp_id,
        "smoke": smoke,
        "k": folds["k"],
        "semilla": folds["semilla"],
        "pliegues_hechos": hechos,
        "comprobacion_previa": previa,
        "fuga": {"contra": "train del pliegue",
                 "fotos_en_train": sum(f["fotos_en_train"]["n"] for f in fugas),
                 "lechugas_en_train": sum(f["lechugas_en_train"]["n"] for f in fugas)},
        "extractor": {"nombre": elegido.nombre, "timm": elegido.timm,
                      "licencia": elegido.licencia, "capas": list(elegido.capas),
                      "lado": elegido.lado, "tipo": elegido.tipo,
                      "interpolacion": elegido.interpolacion},
        "patchcore": config.a_diccionario()["patchcore"],
        "umbral_percentil": config.percentil,
        "datos_normales": {"vistas": list(VISTAS_NORMALES),
                           "grupos_aspecto": list(GRUPOS_ASPECTO),
                           "sanas_train": {str(n): resumenes[n]["sanas_train"] for n in hechos}},
        "deteccion_toma": deteccion_toma,
        "tomas_defecto_solo_base": int((tomas["defecto_solo_base"] == "1").sum()),
        "rot_decay_tomas": rot,
        "deteccion_foto": deteccion_foto,
        "combinacion": {"exp008_carpeta": config.exp008_carpeta, **combinacion},
        "umbrales": umbrales,
        "tiempos_por_pliegue": {str(n): resumenes[n]["tiempos"] for n in hechos},
        "mosaico": {"archivo": "mapas/mosaico_calor.jpg" if mosaico else None, "fotos": mosaico},
        "avisos": avisos,
        "huellas": dict(huellas),
        "entorno_por_pliegue": {str(n): _leer_json(estado / f"pliegue_{n}" / "entorno.json")
                                for n in hechos},
        "registro": {"metrica_principal": METRICA_PRINCIPAL, "valor": valor},
    }  # fmt: skip
    resumen = json.loads(json.dumps(resumen))  # solo tipos de JSON: lo devuelto = lo guardado
    fotos.to_csv(estado / ARCHIVO_FOTO, index=False, encoding="utf-8", lineterminator="\n")
    tomas.to_csv(estado / ARCHIVO_TOMA, index=False, encoding="utf-8", lineterminator="\n")
    _escribir_json(estado / "umbrales.json", umbrales)
    _escribir_json(estado / "resumen_cv.json", resumen)
    (estado / "tabla_cv.md").write_text(generar_tabla_md(resumen), encoding="utf-8",
                                        newline="\n")  # fmt: skip

    print(f"Revisor B guardado en {mostrar(estado, raiz)}")
    total = deteccion_toma["total"]
    print(f"Detección por toma: AUROC {'n/a' if valor is None else f'{valor:.3f}'}; "
          f"sensibilidad {total['sensibilidad']}; especificidad {total['especificidad']}")
    for aviso in avisos:
        print(f"AVISO: {aviso}")
    return resumen


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.train.revisor_b.cv",
        description="Validación cruzada por lechuga del revisor B (PatchCore) y su combinación "
        "con exp008. Guarda en runs/<exp-id>/.",
    )
    parser.add_argument("--config", type=Path, default=CONFIG_POR_DEFECTO,
                        help="YAML del revisor B")  # fmt: skip
    parser.add_argument("--exp-id", required=True, help="nombre de la carpeta runs/<exp-id>/")
    parser.add_argument("--extractor", default=None,
                        help="clave de 'extractores' (por defecto, 'extractor' del YAML)")
    parser.add_argument("--smoke", action="store_true",
                        help="smoke_pliegues pliegues y smoke_tomas tomas de prueba")
    parser.add_argument("--raiz", type=Path, default=RAIZ,
                        help="raíz a la que son relativas las rutas")  # fmt: skip
    return parser


def main(argv: list[str] | None = None, **inyecciones) -> int:
    """Ejecuta la CV. Devuelve 0 si va bien y 1 si hay un error (con mensaje saneado).

    ``inyecciones`` (``crear_extractor``, ``fabricas``, ``entorno``, ``reloj``) se pasan a
    ``ejecutar_cv_revisor_b``: sirven para probarlo sin modelos de verdad.
    """
    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(errors="replace")
    args = crear_parser().parse_args(argv)
    try:
        config = cargar_config_revisor_b(args.config)
        ejecutar_cv_revisor_b(config, args.exp_id, extractor=args.extractor, smoke=args.smoke,
                              raiz=args.raiz, **inyecciones)  # fmt: skip
    except (ValueError, OSError, ImportError, RuntimeError, yaml.YAMLError) as error:
        print(f"ERROR: {sanear(str(error), args.raiz)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
