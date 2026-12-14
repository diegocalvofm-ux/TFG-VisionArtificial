"""Validación cruzada por lechuga: reparto en pliegues, tabla de cada pliegue y reanudación.

Qué es, en lenguaje llano: con solo 10 lechugas propias, una partición fija deja muy pocas para
medir. En la validación cruzada (CV) las lechugas se reparten en K grupos (*pliegues*); en cada
pliegue, un grupo queda fuera (*prueba*) y el modelo se entrena con el resto (más yssp/phs train).
Así cada lechuga se predice una vez, con un modelo que nunca la vio.

Este módulo es lógica pura (sin torch): se prueba sin modelos ni fotos. Contiene:

- el reparto de las lechugas (``repartir_lechugas``, ``crear_folds``), con semilla fija y
  mezclando las variedades;
- la tabla de un pliegue (``tabla_pliegue``) y la comprobación de fuga contra su train;
- el estado de una ejecución para poder reanudarla: ``folds.json`` (el reparto, que se escribe al
  empezar y al reanudar se LEE, no se recalcula), ``huellas.json`` (sha256 de la config, de
  ``folds.json`` y de ``recortes.csv``: si algo cambia entre sesiones, se para) y el marcador
  ``HECHO.json`` de cada pliegue, que se escribe lo último, tras copiar todo lo demás.
"""

import hashlib
import json
import random
import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import pandas as pd

from src.data.dataset_etapa2 import PARTICION_CV

PLIEGUES_JSON = "folds.json"
HUELLAS_JSON = "huellas.json"
MARCADOR = "HECHO.json"
_DESCARTADO = ".descartado-"


# --- Reparto --------------------------------------------------------------------------------


def repartir_lechugas(variedades: Mapping[str, str], k: int, semilla: int,
                      con_rot: Iterable[str] = ()) -> list[list[str]]:  # fmt: skip
    """Reparte las lechugas en ``k`` pliegues mezclando variedades; con la semilla, siempre igual.

    En lenguaje llano: dentro de cada variedad (en orden alfabético, y las lechugas también), se
    barajan las lechugas con ``random.Random(semilla)`` y se van dando una a una a los pliegues,
    como quien reparte cartas. Cada variedad sigue repartiendo donde lo dejó la anterior, para que
    los pliegues queden del mismo tamaño (como mucho uno de diferencia). Con 5 iceberg, 5 batavia
    y K=5, cada pliegue tiene exactamente 1 iceberg y 1 batavia. Cada pliegue sale ordenado.

    Estratificación por ``ROT_DECAY`` (``con_rot``: las lechugas con algún ``ROT_DECAY`` en la
    referencia): son pocas, y si dos cayeran en el mismo pliegue habría pliegues sin ninguna
    podredumbre que predecir. Dentro de cada variedad se sabe ya a qué pliegues va (los
    "huecos" del reparto); las lechugas con ROT_DECAY se colocan primero, cada una en el hueco
    cuyo pliegue tenga menos ROT_DECAY hasta ese momento (si empatan, decide la semilla), y las
    demás ocupan los huecos libres en su orden barajado. Así se mantiene el equilibrio por
    variedad y, mientras haya pliegues suficientes, no comparten pliegue. Sin ``con_rot``, el
    reparto es exactamente el de antes.

    Error (``ValueError``): K menor que 2 o mayor que el número de lechugas.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 2 or k > len(variedades):
        raise ValueError(f"K debe ser un entero entre 2 y el número de lechugas "
                         f"({len(variedades)}); llegó {k!r}")  # fmt: skip
    con_rot = set(con_rot)
    generador = random.Random(semilla)
    pliegues: list[list[str]] = [[] for _ in range(k)]
    rot_en = [0] * k  # lechugas con ROT_DECAY ya puestas en cada pliegue
    siguiente = 0
    for variedad in sorted(set(variedades.values())):
        lechugas = sorted(lechuga for lechuga, v in variedades.items() if v == variedad)
        generador.shuffle(lechugas)
        huecos = [(siguiente + i) % k for i in range(len(lechugas))]
        siguiente += len(lechugas)
        libres = list(range(len(huecos)))
        for lechuga in (x for x in lechugas if x in con_rot):
            menos = min(rot_en[huecos[i]] for i in libres)
            hueco = generador.choice([i for i in libres if rot_en[huecos[i]] == menos])
            libres.remove(hueco)
            pliegues[huecos[hueco]].append(lechuga)
            rot_en[huecos[hueco]] += 1
        for lechuga, hueco in zip((x for x in lechugas if x not in con_rot), libres, strict=True):
            pliegues[huecos[hueco]].append(lechuga)
    return [sorted(pliegue) for pliegue in pliegues]


def crear_folds(variedades: Mapping[str, str], k: int, semilla: int,
                con_rot: Iterable[str] = ()) -> dict:  # fmt: skip
    """El contenido de ``folds.json``: semilla, K, variedades y, por pliegue, prueba y train.

    ``lechugas_rot_decay`` son las lechugas de la CV con algún ``ROT_DECAY`` en la referencia
    (las de ``con_rot`` que están en ``variedades``). ``avisos`` dice qué pliegues no tienen
    alguna variedad y si alguno tiene más de una lechuga con ``ROT_DECAY`` (pasa si hay más que
    pliegues). Con 10 lechugas, K=5 y 2 con ``ROT_DECAY``, no hay avisos.
    """
    rot = sorted(set(con_rot) & set(variedades))
    pliegues = repartir_lechugas(variedades, k, semilla, rot)
    todas = sorted(variedades)
    tipos = sorted(set(variedades.values()))
    avisos = []
    for numero, prueba in enumerate(pliegues, start=1):
        faltan = [v for v in tipos if v not in {variedades[lechuga] for lechuga in prueba}]
        if faltan:
            avisos.append(f"el pliegue {numero} no tiene ninguna lechuga de la variedad "
                          f"{', '.join(faltan)}")  # fmt: skip
    juntas = [(n, sorted(set(p) & set(rot))) for n, p in enumerate(pliegues, start=1)
              if len(set(p) & set(rot)) > 1]  # fmt: skip
    if juntas:
        detalle = "; ".join(f"pliegue {n}: {', '.join(r)}" for n, r in juntas)
        avisos.append(f"no se pueden separar las {len(rot)} lechugas con ROT_DECAY en {k} "
                      f"pliegues: comparten pliegue ({detalle})")  # fmt: skip
    return {
        "semilla": semilla,
        "k": k,
        "variedad_por_lechuga": {lechuga: variedades[lechuga] for lechuga in todas},
        "lechugas_rot_decay": rot,
        "pliegues": [
            {"pliegue": numero, "prueba": prueba, "train": [x for x in todas if x not in prueba]}
            for numero, prueba in enumerate(pliegues, start=1)
        ],
        "avisos": avisos,
    }


def validar_folds(folds: Mapping) -> None:
    """Comprueba un ``folds.json``: cada lechuga en la prueba de un solo pliegue y train = resto.

    Error (``ValueError``) que nombra la lechuga repetida, la que falta o el pliegue mal formado.
    """
    try:
        todas = set(folds["variedad_por_lechuga"])
        pliegues = folds["pliegues"]
        if len(pliegues) != folds["k"]:
            raise ValueError(f"{PLIEGUES_JSON}: dice K={folds['k']} y tiene {len(pliegues)} "
                             "pliegues")  # fmt: skip
    except (KeyError, TypeError) as error:
        raise ValueError(f"{PLIEGUES_JSON} no tiene la forma esperada ({error})") from error
    vistas: dict[str, int] = {}
    for pliegue in pliegues:
        for lechuga in pliegue["prueba"]:
            if lechuga in vistas:
                raise ValueError(
                    f"{PLIEGUES_JSON}: la lechuga {lechuga} está repetida, en dos pliegues "
                    f"({vistas[lechuga]} y {pliegue['pliegue']})"
                )
            vistas[lechuga] = pliegue["pliegue"]
    faltan = sorted(todas - set(vistas))
    if faltan:
        raise ValueError(f"{PLIEGUES_JSON}: lechugas que no están en la prueba de ningún pliegue "
                         f"(falta): {', '.join(faltan)}")  # fmt: skip
    for pliegue in pliegues:
        if sorted(pliegue["train"]) != sorted(todas - set(pliegue["prueba"])):
            raise ValueError(f"{PLIEGUES_JSON}: el train del pliegue {pliegue['pliegue']} no son "
                             "las lechugas que no están en su prueba")  # fmt: skip


# --- Tabla de un pliegue y fuga ---------------------------------------------------------------


def tabla_pliegue(tabla: pd.DataFrame, prueba: Sequence[str], fuente: str
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Separa ``recortes.csv`` para un pliegue: (tabla para entrenar, recortes propios de prueba).

    En lenguaje llano: las fotos propias (``fuente``, todas en la partición ``cv``) de las
    lechugas de ``prueba`` salen de la tabla de entrenamiento; las demás propias pasan a
    ``train``; las públicas (yssp, phs) conservan su partición. La tabla de entrada no se
    modifica. Al final se comprueba que ninguna lechuga de prueba ha quedado en train.

    Errores (``ValueError``): hay propias que no están en ``cv`` (no es el dataset v2) o una
    lechuga de prueba no tiene ningún recorte.
    """
    propias = tabla["fuente"] == fuente
    otras = sorted(set(tabla.loc[propias, "particion"]) - {PARTICION_CV})
    if otras:
        raise ValueError(f"las fotos propias deben estar en la partición '{PARTICION_CV}' "
                         f"(dataset etapa2_v2); hay en: {', '.join(otras)}")  # fmt: skip
    sin_recortes = sorted(set(prueba) - set(tabla.loc[propias, "lechuga_id"]))
    if sin_recortes:
        raise ValueError(f"lechugas de prueba sin ningún recorte en recortes.csv: "
                         f"{', '.join(sin_recortes)}")  # fmt: skip
    de_prueba = propias & tabla["lechuga_id"].isin(prueba)
    entrenamiento = tabla[~de_prueba].copy()
    entrenamiento.loc[entrenamiento["fuente"] == fuente, "particion"] = "train"
    entrenamiento = entrenamiento.reset_index(drop=True)
    en_train = set(entrenamiento.loc[entrenamiento["fuente"] == fuente, "lechuga_id"])
    colados = sorted(en_train & set(prueba))
    if colados:  # no puede pasar; si pasa, es un error de este código
        raise ValueError(f"lechugas de prueba en train: {', '.join(colados)}")
    return entrenamiento, tabla[de_prueba].reset_index(drop=True)


def comprobar_sin_fuga(train: pd.DataFrame, fuente: str, fotos_prueba: Iterable[str],
                       lechugas_prueba: Iterable[str]) -> dict:  # fmt: skip
    """Fotos y lechugas de la prueba que están en el train del pliegue; si hay alguna, error.

    En lenguaje llano: es la comprobación de fuga del pipeline (v2-03), pero contra el train de
    ESTE pliegue (en la CV no vale mirar ``etapa2_v1``): por foto (``image_id`` = nombre de
    ``imagen_origen`` sin extensión) y por lechuga. Devuelve
    ``{"contra", "fotos_en_train": {"n", "ids"}, "lechugas_en_train": {"n", "ids"}}`` y lanza
    ``ValueError`` (con los ids) si algún ``n`` no es 0: un pliegue con fuga no mide nada.
    """
    propias = train[(train["fuente"] == fuente) & (train["particion"] == "train")]
    ids_train = {Path(nombre).stem for nombre in propias["imagen_origen"]}
    fotos = sorted(set(fotos_prueba) & ids_train)
    lechugas = sorted(set(lechugas_prueba) & set(propias["lechuga_id"]))
    resultado = {
        "contra": "train del pliegue",
        "fotos_en_train": {"n": len(fotos), "ids": fotos},
        "lechugas_en_train": {"n": len(lechugas), "ids": lechugas},
    }
    if fotos or lechugas:
        raise ValueError(f"FUGA en el pliegue: fotos de prueba en su train: {fotos or 'ninguna'}; "
                         f"lechugas de prueba en su train: {lechugas or 'ninguna'}")  # fmt: skip
    return resultado


# --- Huellas y estado ----------------------------------------------------------------------


def huella_archivo(ruta: str | Path) -> str:
    """sha256 del contenido de un archivo (se lee por trozos: vale para pesos grandes)."""
    resumen = hashlib.sha256()
    with Path(ruta).open("rb") as archivo:
        for trozo in iter(lambda: archivo.read(1 << 20), b""):
            resumen.update(trozo)
    return resumen.hexdigest()


def huella_config(config: Mapping) -> str:
    """sha256 de la configuración en forma canónica (JSON con las claves ordenadas).

    Así un cambio de comentarios o del orden de las claves del YAML no cuenta; un valor distinto,
    sí.
    """
    texto = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def _escribir_json(ruta: Path, datos) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")


def _leer_json(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8"))


def comprobar_folds_dados(folds: Mapping, variedades: Mapping[str, str], k: int) -> None:
    """Comprueba que un reparto ya hecho (el ``folds.json`` de otra ejecución) vale para esta.

    En lenguaje llano: tiene que ser un ``folds.json`` bien formado (``validar_folds``), con el
    mismo K y exactamente las mismas lechugas con la misma variedad que el dataset de ahora. Si
    no, los pliegues no serían los mismos y la comparación con aquella ejecución no valdría.

    Error (``ValueError``) que nombra las lechugas que sobran, faltan o cambian de variedad.
    """
    validar_folds(folds)
    if folds["k"] != k:
        raise ValueError(f"El {PLIEGUES_JSON} dado tiene K={folds['k']} y se pide K={k}")
    dadas = dict(folds["variedad_por_lechuga"])
    faltan = sorted(set(variedades) - set(dadas))
    sobran = sorted(set(dadas) - set(variedades))
    cambian = sorted(x for x in set(dadas) & set(variedades) if dadas[x] != variedades[x])
    problemas = []
    if faltan:
        problemas.append(f"lechugas del dataset que no están en él: {', '.join(faltan)}")
    if sobran:
        problemas.append(f"lechugas que no están en el dataset: {', '.join(sobran)}")
    if cambian:
        problemas.append(f"lechugas con otra variedad: {', '.join(cambian)}")
    if problemas:
        raise ValueError(f"El {PLIEGUES_JSON} dado no corresponde a este dataset: "
                         + "; ".join(problemas))  # fmt: skip


def preparar_estado(estado: Path, *, config: Mapping, k: int, semilla: int,
                    variedades: Mapping[str, str], recortes: Path, con_rot: Iterable[str] = (),
                    folds_dados: Mapping | None = None) -> dict:  # fmt: skip
    """Empieza una CV (escribe ``folds.json`` y ``huellas.json``) o comprueba la anterior.

    En lenguaje llano:

    - Si ``estado`` no tiene ``folds.json``: reparte las lechugas (separando las de ``con_rot``,
      ver ``repartir_lechugas``), escribe ``folds.json`` y
      después ``huellas.json`` con el sha256 de la config (con K), de ``folds.json`` y de
      ``recortes.csv``.
    - Con ``folds_dados`` (el ``folds.json`` de otra ejecución, p. ej. exp008) no se reparte: se
      comprueba con ``comprobar_folds_dados`` y se usa ESE reparto tal cual. Así dos métodos se
      comparan con exactamente los mismos pliegues.
    - Si ya lo tiene (reanudar): lo LEE (no reparte de nuevo), comprueba que K es el mismo y que
      las tres huellas coinciden con las guardadas. Si algo cambió (otra config, un
      ``folds.json`` tocado a mano, otro dataset), los pliegues hechos no serían comparables con
      los que faltan: se para con un error que dice cuál. Con ``folds_dados``, además, el
      guardado tiene que ser igual al dado.

    Devuelve el contenido de ``folds.json``.
    """
    ruta_folds, ruta_huellas = estado / PLIEGUES_JSON, estado / HUELLAS_JSON
    actuales = {"config": huella_config({**config, "k": k}), "recortes": huella_archivo(recortes)}
    dados = None if folds_dados is None else json.loads(json.dumps(folds_dados))  # copia JSON
    if dados is not None:
        comprobar_folds_dados(dados, variedades, k)
    if not ruta_folds.is_file():
        folds = dados if dados is not None else crear_folds(variedades, k, semilla, con_rot)
        _escribir_json(ruta_folds, folds)
        _escribir_json(ruta_huellas, {**actuales, "folds": huella_archivo(ruta_folds)})
        return folds

    folds = _leer_json(ruta_folds)
    validar_folds(folds)
    if dados is not None and folds != dados:
        raise ValueError(f"{PLIEGUES_JSON} de la ejecución anterior no es el reparto dado "
                         "(folds_de): usa el mismo o un --exp-id nuevo")  # fmt: skip
    if folds["k"] != k:
        raise ValueError(f"{PLIEGUES_JSON} de la ejecución anterior tiene K={folds['k']} y ahora "
                         f"se pide K={k}: usa el mismo K u otro --exp-id")  # fmt: skip
    if not ruta_huellas.is_file():
        raise ValueError(f"Falta {HUELLAS_JSON} junto a {PLIEGUES_JSON}: no se puede comprobar "
                         "que la ejecución anterior sea la misma")  # fmt: skip
    guardadas = _leer_json(ruta_huellas)
    actuales["folds"] = huella_archivo(ruta_folds)
    nombres = {"config": "la config (YAML)", "folds": PLIEGUES_JSON, "recortes": "recortes.csv"}
    distintas = [nombres[c] for c in ("config", "folds", "recortes")
                 if guardadas.get(c) != actuales[c]]  # fmt: skip
    if distintas:
        raise ValueError(f"No coincide con la ejecución anterior: {', '.join(distintas)} "
                         "(hash distinto). Usa la misma config y el mismo dataset, o un "
                         "--exp-id nuevo")  # fmt: skip
    return folds


def leer_huellas(estado: Path) -> dict:
    return _leer_json(estado / HUELLAS_JSON)


# --- Pliegues hechos y copia ---------------------------------------------------------------


def _archivos(carpeta: Path) -> dict[str, str]:
    """``{ruta relativa (con /): sha256}`` de cada archivo de la carpeta, sin el marcador."""
    return {
        ruta.relative_to(carpeta).as_posix(): huella_archivo(ruta)
        for ruta in sorted(carpeta.rglob("*"))
        if ruta.is_file() and ruta.name != MARCADOR
    }


# Nombre público: lo usa también la copia del modelo final (src/train/etapa2/final.py).
huellas_carpeta = _archivos


def pliegue_hecho(carpeta: Path) -> bool:
    """True solo si el marcador existe, se lee y cada archivo que lista tiene su mismo sha256.

    En lenguaje llano: un pliegue a medias (cortado al entrenar o al copiar, o con un archivo
    tocado después) no cuenta como hecho y se repite.
    """
    ruta = Path(carpeta) / MARCADOR
    if not ruta.is_file():
        return False
    try:
        archivos = _leer_json(ruta)["archivos"]
    except (ValueError, KeyError, TypeError):
        return False
    for relativa, huella in archivos.items():
        archivo = Path(carpeta) / relativa
        if not archivo.is_file() or huella_archivo(archivo) != huella:
            return False
    return True


def apartar(carpeta: Path) -> Path:
    """Renombra ``carpeta`` a ``<nombre>.descartado-N`` (el primer N libre) y devuelve la nueva.

    Se usa con los intentos a medias: no se borra nada, pero ya no se mezclan con la copia nueva.
    """
    numero = 1
    while (destino := carpeta.with_name(f"{carpeta.name}{_DESCARTADO}{numero}")).exists():
        numero += 1
    carpeta.rename(destino)
    return destino


def copiar_pliegue(origen: Path, destino: Path, *, pliegue: int, huellas: Mapping) -> None:
    """Copia un pliegue terminado a ``destino`` y escribe su marcador, lo último.

    En lenguaje llano, en este orden:

    1. Si ``destino`` existe (un intento anterior a medias), se aparta con ``apartar``.
    2. Se copian todos los archivos (pesos, CSV, JSON) uno a uno.
    3. Se comprueba que cada copia tiene el mismo sha256 que el original.
    4. Solo entonces se escribe ``HECHO.json`` con el pliegue, el sha256 de cada archivo y las
       huellas de la ejecución. Si algo falla antes (Drive se desconecta), no hay marcador y el
       pliegue se repetirá.

    Si ``origen`` y ``destino`` son la misma carpeta (sin ``--copiar-a``), solo se escribe el
    marcador.
    """
    origen, destino = Path(origen), Path(destino)
    originales = _archivos(origen)  # sin el marcador: si hubiera uno viejo, se sobrescribe
    if origen.resolve() != destino.resolve():
        if destino.exists():
            apartar(destino)
        for relativa in originales:
            (destino / relativa).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origen / relativa, destino / relativa)
        copiados = _archivos(destino)
        if copiados != originales:
            distintos = sorted(set(originales.items()) ^ set(copiados.items()))
            raise OSError(f"la copia del pliegue {pliegue} no coincide con el original: "
                          f"{distintos[:5]}")  # fmt: skip
    _escribir_json(destino / MARCADOR, {"pliegue": pliegue, "archivos": originales,
                                        "huellas": dict(huellas)})  # fmt: skip
