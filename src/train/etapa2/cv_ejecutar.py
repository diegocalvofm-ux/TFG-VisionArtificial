"""Validación cruzada por lechuga de la etapa 2: los K pliegues seguidos, con reanudación.

Uso (desde la raíz del repositorio; en Colab, con ``--copiar-a`` a Drive):
    python -m src.train.etapa2 --config configs/train/etapa2_effb0_cv.yaml --exp-id <id> \
        --cv-lechuga [K] [--copiar-a DIR] [--smoke]

Qué hace, en lenguaje llano, en este orden:

1. Lee ``recortes.csv`` del dataset v2 (las fotos propias en ``cv``), la variedad de cada lechuga
   (``metadata.csv``) y el YAML del pipeline (detector, recorte y JPEG de exp005).
2. Prepara el *estado*: la carpeta ``<copiar-a>/<exp-id>`` (o ``runs/<exp-id>`` sin
   ``--copiar-a``). Si es nueva, reparte las lechugas (o, con ``validacion_cruzada.folds_de``,
   usa ese reparto fijo tal cual) y escribe ``folds.json`` y ``huellas.json``; si ya existe,
   LEE ``folds.json`` y para si la config, ``folds.json`` o ``recortes.csv`` no son los de la
   ejecución anterior (``src/train/etapa2/cv.py``).
3. Comprobación previa, sin cargar modelos: todas las tomas de prueba están en las entradas y
   tienen referencia (``src/pipeline/prueba_cv.py``).
4. Para cada pliegue que no tenga su marcador ``HECHO.json`` en el estado:

   - la tabla del pliegue (sus lechugas de prueba fuera del train) y sus datos: sobremuestreo y
     pesos de clase solo con su train;
   - la fuga, contra el train del pliegue (error si la hay);
   - entrena las épocas del YAML y se queda con el ÚLTIMO punto (valid solo se vigila);
   - predice sus lechugas de prueba con el pipeline de la v2-03 y esos pesos;
   - lo copia al estado y escribe el marcador, lo último.

5. Con todos los pliegues hechos, junta las predicciones y escribe ``resumen_cv.json``,
   ``tabla_cv.md`` y las predicciones unidas (``src/train/etapa2/cv_metricas.py``).

Si se corta (Colab se desconecta), volver a lanzar lo mismo sigue por el primer pliegue sin
marcador: los hechos se saltan y uno a medias se repite (el intento anterior se renombra, no se
borra).
"""

import json
import time
from pathlib import Path

import pandas as pd
import yaml

from src.config import load_config
from src.data.propio import validar_reglas
from src.data.publicos import leer_metadata
from src.experimentos.privacidad import mostrar
from src.pipeline.config_lechuga import cargar_config_pipeline
from src.pipeline.lechuga import FABRICAS, leer_referencia
from src.pipeline.prueba_cv import (
    comprobar_tomas_prueba,
    config_para_pliegue,
    escribir_predicciones,
    leer_tomas,
    predecir_pliegue,
)
from src.train.entrenar import _ID_EJECUCION
from src.train.etapa2 import cv
from src.train.etapa2.config import ConfigEtapa2
from src.train.etapa2.cv_metricas import calcular_resumen_cv, generar_tabla_cv_md, juntar_pliegues
from src.train.etapa2.datos import leer_recortes
from src.train.etapa2.entrenar import (
    RAIZ,
    entorno_etapa2,
    entrenar_en_carpeta,
    preparar_desde_tabla,
    resolver_dispositivo,
)

METRICA_PRINCIPAL = "exactitud_equilibrada_salida_global_toma"


def _escribir_json(ruta: Path, datos) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")


def _leer_json(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8"))


def variedades_de(tabla: pd.DataFrame, metadata: pd.DataFrame, fuente: str) -> dict[str, str]:
    """La variedad de cada lechuga propia de ``recortes.csv``, según ``metadata.csv``.

    Error (``ValueError``) si a una lechuga le falta la variedad o tiene más de una.
    """
    if "variedad" not in metadata.columns:
        raise ValueError("metadata.csv no tiene la columna 'variedad'")
    lechugas = sorted(set(tabla.loc[tabla["fuente"] == fuente, "lechuga_id"]))
    if not lechugas:
        raise ValueError(f"recortes.csv no tiene recortes de la fuente '{fuente}'")
    filas = metadata[(metadata["fuente"] == fuente) & metadata["lechuga_id"].isin(lechugas)]
    variedades, errores = {}, []
    for lechuga in lechugas:
        valores = sorted(set(filas.loc[filas["lechuga_id"] == lechuga, "variedad"]) - {""})
        if len(valores) != 1:
            errores.append(f"{lechuga}: {valores or 'sin variedad'}")
        else:
            variedades[lechuga] = valores[0]
    if errores:
        raise ValueError("Variedad de las lechugas en metadata.csv: " + "; ".join(errores))
    return variedades


def lechugas_con_rot(metadata: pd.DataFrame, fuente: str, lechugas) -> list[str]:
    """Las lechugas con algún ``ROT_DECAY`` en ``daño_bio`` de la referencia (``metadata.csv``).

    En lenguaje llano: basta una foto de la lechuga (de cualquier estado) con ``ROT_DECAY``.
    Son las que el reparto separa en pliegues distintos (ahora LI-005 y LB-005).
    """
    filas = metadata[(metadata["fuente"] == fuente) & metadata["lechuga_id"].isin(set(lechugas))]
    return sorted(set(filas.loc[filas["daño_bio"] == "ROT_DECAY", "lechuga_id"]))


def datos_de_pliegue(config: ConfigEtapa2, tabla: pd.DataFrame, sin_etiquetas: list[str],
                     prueba: list[str], *, smoke: bool) -> dict:  # fmt: skip
    """Los datos de entrenamiento de un pliegue (como ``preparar_datos``) y sus recortes de prueba.

    En lenguaje llano: las lechugas de ``prueba`` salen del train (``cv.tabla_pliegue``) y, con
    lo que queda, se calculan el sobremuestreo y los pesos de clase: solo con el train de ESTE
    pliegue. Devuelve lo de ``preparar_desde_tabla`` más ``prueba`` (sus recortes propios).
    """
    entrenamiento, de_prueba = cv.tabla_pliegue(tabla, prueba, config.fuente_propia)
    datos = preparar_desde_tabla(config, entrenamiento, sin_etiquetas, smoke, cv=True)
    datos["prueba"] = de_prueba
    return datos


def ejecutar_cv(
    config: ConfigEtapa2,
    exp_id: str,
    *,
    k: int | None = None,
    copiar_a: Path | None = None,
    smoke: bool = False,
    raiz: Path = RAIZ,
    crear_extractor=None,
    entorno=None,
    reloj=time.perf_counter,
    memoria_gpu=None,
    fabricas=None,
) -> dict:
    """Ejecuta (o reanuda) la validación cruzada por lechuga. Devuelve el resumen de la CV.

    ``k`` (``None`` = ``validacion_cruzada.k`` del YAML) es el número de pliegues; ``copiar_a``
    la carpeta donde vive el estado (Drive en Colab). ``crear_extractor``, ``entorno``,
    ``reloj``, ``memoria_gpu`` y ``fabricas`` (``detector`` y ``clasificador``, como en
    ``src/pipeline/lechuga.py``) se pueden sustituir al probar.

    Errores (``ValueError``): falta la sección ``validacion_cruzada``, exp-id no válido, la
    ejecución anterior no coincide, la comprobación previa falla o hay fuga en un pliegue.
    """
    opciones = config.validacion_cruzada
    if opciones is None:
        raise ValueError("El YAML no tiene la sección 'validacion_cruzada': hace falta para "
                         "--cv-lechuga (ver configs/train/etapa2_effb0_cv.yaml)")  # fmt: skip
    if config.reparto_propio is not None:
        raise ValueError("datos.reparto_propio debe ser null con --cv-lechuga: el reparto por "
                         "lechuga lo hace la validación cruzada")  # fmt: skip
    if not _ID_EJECUCION.fullmatch(exp_id or ""):
        raise ValueError(f"exp-id no válido: {exp_id!r} (solo letras, números, '-', '_' y '.', "
                         "sin espacios ni barras, y sin empezar por un punto)")  # fmt: skip
    k = opciones.k if k is None else k
    local = raiz / config.salida / exp_id
    estado = local if copiar_a is None else Path(copiar_a) / exp_id
    if (estado == local and local.is_dir() and any(local.iterdir())
            and not (local / cv.PLIEGUES_JSON).is_file()):  # fmt: skip
        raise ValueError(f"La ejecución '{exp_id}' ya existe en {config.salida}/ y no es una "
                         "validación cruzada: usa otro --exp-id")  # fmt: skip
    entorno = entorno or (lambda: entorno_etapa2(raiz))
    fabricas = {**FABRICAS, **(fabricas or {})}

    # 1. Datos, variedades y pipeline (sin cargar modelos).
    dataset = raiz / config.dataset
    tabla, sin_etiquetas = leer_recortes(dataset, admitir_cv=True)
    ruta_metadata = raiz / opciones.metadata
    metadata = leer_metadata(ruta_metadata)
    if metadata is None:
        raise FileNotFoundError(f"No existe {opciones.metadata}")
    variedades = variedades_de(tabla, metadata, config.fuente_propia)
    pipeline = cargar_config_pipeline(raiz / opciones.pipeline)
    reglas = validar_reglas(load_config(raiz / pipeline.reglas_nombre))
    tabla_salida = load_config(raiz / pipeline.tabla_salida)
    entradas = [raiz / carpeta for carpeta in opciones.entradas]
    dispositivo = resolver_dispositivo(config.dispositivo)

    # 2. Estado: folds.json y huellas (se leen al reanudar). Con folds_de (v3-05) se usa ese
    # reparto fijo tal cual, después de comprobar que vale para este dataset y este K.
    con_rot = lechugas_con_rot(metadata, config.fuente_propia, variedades)
    dados = leer_folds_de(opciones.folds_de, raiz)
    usada = {**config.a_diccionario(), "smoke": smoke}
    folds = cv.preparar_estado(
        estado, config=usada, k=k, semilla=config.semilla, variedades=variedades,
        recortes=dataset / "recortes.csv", con_rot=con_rot, folds_dados=dados,
    )  # fmt: skip
    avisos_folds = []
    if dados is not None:
        propio = cv.crear_folds(variedades, k, config.semilla, con_rot)
        if [p["prueba"] for p in propio["pliegues"]] != [p["prueba"] for p in dados["pliegues"]]:
            avisos_folds.append(f"el reparto de {opciones.folds_de} no es el que daría la semilla "
                                f"{config.semilla}: se usa el de {opciones.folds_de}")  # fmt: skip
    huellas = cv.leer_huellas(estado)
    if not (estado / "config_usada.yaml").is_file():
        guardada = {**config.a_diccionario(), "ejecucion": {"exp_id": exp_id, "k": k,
                                                            "smoke": smoke}}  # fmt: skip
        (estado / "config_usada.yaml").write_text(
            yaml.safe_dump(guardada, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # 3. Comprobación previa de las tomas de prueba.
    previa = comprobar_tomas_prueba(entradas, reglas, ruta_metadata, sorted(variedades),
                                    config.fuente_propia)  # fmt: skip
    print(f"Comprobación previa: {previa['tomas']} tomas y {previa['fotos']} fotos de prueba "
          f"({len(previa['tomas_incompletas'])} tomas incompletas)", flush=True)  # fmt: skip

    # 4. Pliegues.
    pliegues = folds["pliegues"][: opciones.smoke_pliegues] if smoke else folds["pliegues"]
    detector, env = None, None
    for pliegue in pliegues:
        numero = pliegue["pliegue"]
        destino = estado / f"pliegue_{numero}"
        if cv.pliegue_hecho(destino):
            print(f"Pliegue {numero}/{len(folds['pliegues'])}: ya hecho, se salta", flush=True)
            continue
        print(f"Pliegue {numero}/{len(folds['pliegues'])}: prueba {', '.join(pliegue['prueba'])}",
              flush=True)  # fmt: skip
        env = env or entorno()
        if detector is None:  # una sola vez por proceso
            detector = fabricas["detector"](config_para_pliegue(
                pipeline, pipeline.clasificador_pesos, dispositivo), raiz)  # fmt: skip
        carpeta = local / f"pliegue_{numero}"
        if carpeta.exists():  # un intento a medias de esta misma sesión (o sin --copiar-a)
            cv.apartar(carpeta)
        _hacer_pliegue(config, pliegue, carpeta, tabla, sin_etiquetas, entradas, reglas,
                       tabla_salida, pipeline, ruta_metadata, detector, fabricas, env,
                       exp_id=exp_id, raiz=raiz, smoke=smoke, dispositivo=dispositivo,
                       crear_extractor=crear_extractor, reloj=reloj,
                       memoria_gpu=memoria_gpu)  # fmt: skip
        cv.copiar_pliegue(carpeta, destino, pliegue=numero, huellas=huellas)
        print(f"Pliegue {numero} hecho y copiado en {mostrar(destino, raiz)}", flush=True)

    # 5. Unión y métricas.
    extra = None if opciones.folds_de is None else {"folds_de": opciones.folds_de}
    return juntar(estado, folds, metadata, previa, huellas, exp_id=exp_id, k=k, smoke=smoke,
                  n_pliegues=len(pliegues), smoke_tomas=opciones.smoke_tomas,
                  raiz=raiz, extra=extra, mas_avisos=avisos_folds)  # fmt: skip


def leer_folds_de(ruta: str | None, raiz: Path) -> dict | None:
    """El ``folds.json`` fijo de ``validacion_cruzada.folds_de``; ``None`` si no se dio.

    Error (``FileNotFoundError``) si la ruta no existe: así se para antes de cargar modelos.
    """
    if ruta is None:
        return None
    if not (raiz / ruta).is_file():
        raise FileNotFoundError(f"No existe {ruta} (validacion_cruzada.folds_de)")
    return json.loads((raiz / ruta).read_text(encoding="utf-8"))


def _hacer_pliegue(config, pliegue, carpeta, tabla, sin_etiquetas, entradas, reglas, tabla_salida,
                   pipeline, ruta_metadata, detector, fabricas, env, *, exp_id, raiz, smoke,
                   dispositivo, crear_extractor, reloj, memoria_gpu) -> None:  # fmt: skip
    """Un pliegue en ``carpeta``: datos, fuga, entrenamiento (último punto) y predicciones."""
    opciones = config.validacion_cruzada
    numero = pliegue["pliegue"]
    datos = datos_de_pliegue(config, tabla, sin_etiquetas, pliegue["prueba"], smoke=smoke)
    tomas = leer_tomas(entradas, reglas, set(pliegue["prueba"]))
    if smoke:
        tomas = dict(list(tomas.items())[: opciones.smoke_tomas])
    fotos = [foto for _, lista in tomas.values() for foto in lista]
    fuga = cv.comprobar_sin_fuga(datos["tablas"]["train"], config.fuente_propia,
                                 [f.image_id for f in fotos], pliegue["prueba"])  # fmt: skip

    resumen = entrenar_en_carpeta(
        config, datos, carpeta, exp_id, smoke=smoke, raiz=raiz, env=env, seleccion="ultimo",
        valid_por_epoca=opciones.valid_informativa, crear_extractor=crear_extractor,
        reloj=reloj, memoria_gpu=memoria_gpu,
    )  # fmt: skip

    pesos = mostrar(carpeta / "pesos" / "ultimo.pt", raiz)
    config_pliegue = config_para_pliegue(pipeline, pesos, dispositivo)
    clasificador = fabricas["clasificador"](config_pliegue, raiz)
    referencia = leer_referencia(ruta_metadata, fotos, reglas)
    resultado = predecir_pliegue(tomas, detector, clasificador, config_pliegue, reglas,
                                 tabla_salida, referencia, pliegue=numero)  # fmt: skip
    escribir_predicciones(carpeta, resultado)
    resumen.update(
        pliegue=numero,
        prueba={"lechugas": pliegue["prueba"], "tomas": len(tomas), "fotos": len(fotos),
                "tomas_incompletas": resultado["tomas_incompletas"]},
        fuga=fuga,
        pesos_prediccion=pesos,
    )  # fmt: skip
    resumen["avisos"] += resultado["avisos"]
    _escribir_json(carpeta / "resumen.json", resumen)


def juntar(estado: Path, folds: dict, metadata: pd.DataFrame, previa: dict, huellas: dict, *,
           exp_id: str, k: int, smoke: bool, n_pliegues: int, smoke_tomas: int,
           raiz: Path, extra: dict | None = None,
           mas_avisos: list[str] | tuple[str, ...] = ()) -> dict:  # fmt: skip
    """Paso 5: junta los pliegues hechos y escribe el resumen de la CV en el estado.

    ``extra`` son claves que se añaden a ``resumen_cv.json`` (el revisor A guarda ahí su
    extractor, sus tiempos y el coseno con la caché). Lo demás es igual para cualquier modelo.
    """
    hechos = [p["pliegue"] for p in folds["pliegues"]
              if cv.pliegue_hecho(estado / f"pliegue_{p['pliegue']}")]  # fmt: skip
    if len(hechos) < (n_pliegues if smoke else len(folds["pliegues"])):
        raise ValueError(f"Faltan pliegues por terminar: hechos {hechos} de "
                         f"{len(folds['pliegues'])}")  # fmt: skip
    fotos, tomas = juntar_pliegues(estado, folds, parcial=smoke)
    resumenes = {n: _leer_json(estado / f"pliegue_{n}" / "resumen.json") for n in hechos}
    resumen = calcular_resumen_cv(fotos, tomas, metadata, folds, resumenes)

    avisos = [*folds.get("avisos", []), *mas_avisos]
    if smoke:
        avisos.append(f"smoke: solo {n_pliegues} pliegue(s) y {smoke_tomas} toma(s) de prueba "
                      "por pliegue; las métricas no valen como resultado")  # fmt: skip
    for n in hechos:
        avisos += [f"pliegue {n}: {a}" for a in resumenes[n].get("avisos", [])]
    fugas = [resumenes[n]["fuga"] for n in hechos]
    entornos = {str(n): _leer_json(estado / f"pliegue_{n}" / "entorno.json") for n in hechos}
    valor = resumen["todas"]["salida_global_toma"]["exactitud_equilibrada"]
    resumen = {
        "exp_id": exp_id,
        "smoke": smoke,
        "k": k,
        "semilla": folds["semilla"],
        "pliegues_hechos": hechos,
        "comprobacion_previa": previa,
        "fuga": {"contra": "train del pliegue",
                 "fotos_en_train": sum(f["fotos_en_train"]["n"] for f in fugas),
                 "lechugas_en_train": sum(f["lechugas_en_train"]["n"] for f in fugas)},
        **resumen,
        "avisos": avisos,
        "huellas": huellas,
        "entorno_por_pliegue": entornos,
        "registro": {"metrica_principal": METRICA_PRINCIPAL, "valor": valor},
        **(extra or {}),
    }  # fmt: skip
    resumen = json.loads(json.dumps(resumen))  # solo tipos de JSON: lo devuelto = lo guardado
    fotos.to_csv(estado / "predicciones_foto.csv", index=False, encoding="utf-8",
                 lineterminator="\n")  # fmt: skip
    tomas.to_csv(estado / "predicciones_toma.csv", index=False, encoding="utf-8",
                 lineterminator="\n")  # fmt: skip
    _escribir_json(estado / "resumen_cv.json", resumen)
    (estado / "tabla_cv.md").write_text(generar_tabla_cv_md(resumen), encoding="utf-8",
                                        newline="\n")  # fmt: skip

    print(f"Validación cruzada guardada en {mostrar(estado, raiz)}")
    print(f"Salida global por toma (todas las lechugas): exactitud equilibrada "
          f"{'n/a' if valor is None else f'{valor:.4f}'}; rebajan "
          f"{resumen['todas']['gravedad']['rebajan']} de {resumen['todas']['gravedad']['n']}")
    for aviso in avisos:
        print(f"AVISO: {aviso}")
    return resumen
