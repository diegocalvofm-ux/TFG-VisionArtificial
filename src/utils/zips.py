"""Comprimir una carpeta para Drive y extraer un ZIP en Colab, siempre con rutas '/'.

Uso (desde la raíz del repositorio; en PowerShell, el ZIP se deja FUERA del repositorio):
    python -m src.utils.zips comprimir --carpeta data/processed/etapa2_v3 `
        --salida ..\\etapa2_v3.zip --nombre-raiz etapa2_v3
    python -m src.utils.zips comprimir --carpeta data/raw/propio --salida ..\\propio_crudas_v3.zip `
        --solo piloto/piloto_jpg tanda1 tanda2
    python -m src.utils.zips extraer --zip <zip> --destino <carpeta> [--quitar-carpeta etapa2_v3] `
        [--exigir recortes.csv imagenes/]

Por qué existe, en lenguaje llano: un ZIP hecho en Windows (por ejemplo con ``Compress-Archive``
de PowerShell 5.1) puede guardar los nombres con ``\\``. En Linux (Colab) ``zipfile.extractall``
no lo entiende como separador y crea archivos que se llaman literalmente ``imagenes\\a.jpg`` en
vez de la carpeta ``imagenes/``. Aquí:

- ``comprimir_carpeta`` escribe el ZIP con ``zipfile`` y nombres con ``/``, en orden fijo.
- ``extraer_zip`` cambia ``\\`` por ``/`` en cada nombre antes de extraer y se niega a escribir
  fuera de la carpeta de destino (nombres con ``..``, absolutos o con letra de unidad).

Solo usa la biblioteca estándar: en Colab se puede llamar antes de instalar nada.
"""

import argparse
import re
import shutil
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path

from src.experimentos.privacidad import sanear

RAIZ = Path(__file__).resolve().parents[2]

# Formatos que ya van comprimidos: se guardan tal cual (comprimirlos otra vez solo cuesta tiempo).
SIN_COMPRIMIR = {".jpg", ".jpeg", ".png", ".heic", ".zip"}
_UNIDAD = re.compile(r"^[A-Za-z]:")


def nombre_seguro(nombre: str) -> str:
    """El nombre de una entrada del ZIP con ``/`` y sin nada que salga de la carpeta de destino.

    En lenguaje llano: cambia ``\\`` por ``/``, quita los ``./`` y las barras repetidas y
    conserva la ``/`` final de las carpetas. Error (``ValueError``) si el nombre queda vacío,
    empieza por ``/``, lleva letra de unidad (``C:``) o tiene algún ``..``.
    """
    texto = nombre.replace("\\", "/")
    if texto.startswith("/") or _UNIDAD.match(texto):
        raise ValueError(f"Nombre de entrada absoluto en el ZIP: {nombre!r}")
    partes = [p for p in texto.split("/") if p not in ("", ".")]
    if not partes:
        raise ValueError(f"Nombre de entrada vacío en el ZIP: {nombre!r}")
    if ".." in partes:
        raise ValueError(f"Nombre de entrada con '..' en el ZIP: {nombre!r}")
    return "/".join(partes) + ("/" if texto.endswith("/") else "")


def _dentro(ruta: Path, carpeta: Path) -> bool:
    return Path(ruta).resolve().is_relative_to(Path(carpeta).resolve())


def _archivos(carpeta: Path, solo: Sequence[str] | None, saltar_guion_bajo: bool) -> list[str]:
    """Los archivos que van al ZIP, como rutas relativas a ``carpeta`` con ``/``, ordenados."""
    raices = [carpeta]
    if solo:
        raices = []
        for sub in solo:
            raiz = carpeta / nombre_seguro(sub).rstrip("/")
            if not raiz.is_dir():
                raise FileNotFoundError(f"No existe la subcarpeta {sub} dentro de la carpeta")
            raices.append(raiz)
    relativas = set()
    for raiz in raices:
        for ruta in raiz.rglob("*"):
            if not ruta.is_file():
                continue
            relativa = ruta.relative_to(carpeta)
            # Como la ingesta: las subcarpetas _xxx (revisiones, planes) no son datos.
            if saltar_guion_bajo and any(p.startswith("_") for p in relativa.parts[:-1]):
                continue
            relativas.add(relativa.as_posix())
    return sorted(relativas)


def comprimir_carpeta(carpeta: str | Path, salida: str | Path, *, nombre_raiz: str | None = None,
                      solo: Sequence[str] | None = None, sobrescribir: bool = False,
                      saltar_guion_bajo: bool = True,
                      repo: str | Path | None = None) -> int:  # fmt: skip
    """Escribe ``salida`` con los archivos de ``carpeta`` y devuelve cuántos son.

    En lenguaje llano:
    - cada entrada se llama ``<nombre_raiz>/<ruta relativa>`` (o solo la ruta relativa si no hay
      ``nombre_raiz``), siempre con ``/`` y en orden alfabético;
    - ``solo``: si se da, solo entran esas subcarpetas (p. ej. ``tanda1``);
    - se saltan las subcarpetas que empiezan por ``_`` (salvo ``saltar_guion_bajo=False``);
    - los JPG/PNG se guardan sin comprimir y el resto con deflate;
    - se escribe primero en un ``.parcial`` y se renombra al final: si se corta, no queda un ZIP
      a medias con el nombre bueno.

    Errores: ``FileNotFoundError`` si falta la carpeta o una subcarpeta de ``solo``;
    ``ValueError`` si ``salida`` cae dentro del repositorio (los datos nunca van al repositorio)
    o un nombre no es seguro; ``FileExistsError`` si ``salida`` ya existe y no se pide
    ``sobrescribir``.
    """
    carpeta, salida = Path(carpeta), Path(salida)
    repo = RAIZ if repo is None else Path(repo)
    if not carpeta.is_dir():
        raise FileNotFoundError(f"No existe la carpeta {carpeta}")
    if _dentro(salida, repo):
        raise ValueError("El ZIP debe ir fuera del repositorio (los datos no se suben a git): "
                         "usa por ejemplo --salida ..\\<nombre>.zip")  # fmt: skip
    if salida.exists() and not sobrescribir:
        raise FileExistsError(f"Ya existe {salida.name}: bórralo o usa --sobrescribir")
    prefijo = "" if nombre_raiz is None else nombre_seguro(nombre_raiz).rstrip("/") + "/"
    relativas = _archivos(carpeta, solo, saltar_guion_bajo)

    salida.parent.mkdir(parents=True, exist_ok=True)
    parcial = salida.with_name(salida.name + ".parcial")
    with zipfile.ZipFile(parcial, "w") as zf:
        for relativa in relativas:
            ruta = carpeta / relativa
            tipo = (zipfile.ZIP_STORED if ruta.suffix.lower() in SIN_COMPRIMIR
                    else zipfile.ZIP_DEFLATED)  # fmt: skip
            zf.write(ruta, prefijo + relativa, compress_type=tipo)
    parcial.replace(salida)
    return len(relativas)


def extraer_zip(ruta_zip: str | Path, destino: str | Path, *, quitar_carpeta: str | None = None,
                exigir: Sequence[str] = ()) -> int:  # fmt: skip
    """Extrae ``ruta_zip`` en ``destino`` con los nombres normalizados. Devuelve cuántos archivos.

    En lenguaje llano: primero lee y comprueba TODOS los nombres (``nombre_seguro``); si alguno es
    peligroso o dos coinciden tras normalizar, para sin escribir nada. Con ``quitar_carpeta``
    (p. ej. ``etapa2_v3``): si todas las entradas empiezan por ``etapa2_v3/``, se quita ese
    principio (así vale un ZIP de la carpeta entera o de su contenido); si solo algunas, es un
    error. Con ``exigir`` (p. ej. ``recortes.csv`` o ``tanda2/``, con ``/`` final si es una
    carpeta): si falta alguno tras normalizar, para SIN escribir nada. Las entradas de carpeta se
    ignoran: las carpetas se crean al escribir cada archivo.
    """
    destino = Path(destino)
    with zipfile.ZipFile(ruta_zip) as zf:
        miembros = [(info, nombre_seguro(info.filename)) for info in zf.infolist()]
        miembros = [(info, nombre) for info, nombre in miembros if not nombre.endswith("/")]
        if quitar_carpeta:
            prefijo = nombre_seguro(quitar_carpeta).rstrip("/") + "/"
            empiezan = [nombre.startswith(prefijo) for _, nombre in miembros]
            if all(empiezan):
                miembros = [(info, nombre[len(prefijo):]) for info, nombre in miembros]
            elif any(empiezan):
                raise ValueError(f"Unas entradas del ZIP empiezan por {prefijo} y otras no: "
                                 "comprime solo esa carpeta")  # fmt: skip
        vistos: set[str] = set()
        for _, nombre in miembros:
            if nombre in vistos:
                raise ValueError(f"Dos entradas del ZIP se llaman {nombre} tras normalizar")
            vistos.add(nombre)
        faltan = [e for e in exigir if not _esta(nombre_seguro(e), vistos)]
        if faltan:
            raise ValueError(f"Al ZIP le falta {', '.join(faltan)} (tras quitar "
                             f"{quitar_carpeta or 'nada'} del principio)")  # fmt: skip

        destino.mkdir(parents=True, exist_ok=True)
        for info, nombre in miembros:
            ruta = destino / nombre
            if not _dentro(ruta, destino):  # segunda barrera, por si acaso
                raise ValueError(f"La entrada {nombre} saldría de la carpeta de destino")
            ruta.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as origen, ruta.open("wb") as copia:
                shutil.copyfileobj(origen, copia)
    return len(miembros)


def _esta(nombre: str, archivos: set[str]) -> bool:
    """Si ``nombre`` es uno de los archivos o, acabado en ``/``, una carpeta con alguno dentro."""
    if nombre.endswith("/"):
        return any(a.startswith(nombre) for a in archivos)
    return nombre in archivos


# --- CLI ------------------------------------------------------------------------------------


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.utils.zips",
        description="Comprimir una carpeta y extraer un ZIP con rutas '/' (Windows y Colab).",
    )
    ordenes = parser.add_subparsers(dest="orden", required=True)
    comprimir = ordenes.add_parser("comprimir", help="escribe un ZIP fuera del repositorio")
    comprimir.add_argument("--carpeta", type=Path, required=True)
    comprimir.add_argument("--salida", type=Path, required=True)
    comprimir.add_argument("--nombre-raiz", default=None,
                           help="carpeta raíz dentro del ZIP (p. ej. etapa2_v3)")  # fmt: skip
    comprimir.add_argument("--solo", nargs="+", default=None,
                           help="solo estas subcarpetas de --carpeta")  # fmt: skip
    comprimir.add_argument("--sobrescribir", action="store_true")
    comprimir.add_argument("--incluir-guion-bajo", action="store_true",
                           help="incluir también las subcarpetas _xxx")  # fmt: skip
    extraer = ordenes.add_parser("extraer", help="extrae un ZIP normalizando '\\' a '/'")
    extraer.add_argument("--zip", type=Path, required=True)
    extraer.add_argument("--destino", type=Path, required=True)
    extraer.add_argument("--quitar-carpeta", default=None,
                         help="carpeta raíz que se quita si el ZIP la trae")  # fmt: skip
    extraer.add_argument("--exigir", nargs="+", default=(),
                         help="archivos o carpetas/ que debe traer (si no, no extrae)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ejecuta la orden. Devuelve 0 si va bien y 1 si hay un error (con mensaje saneado)."""
    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(errors="replace")
    args = crear_parser().parse_args(argv)
    try:
        if args.orden == "comprimir":
            n = comprimir_carpeta(args.carpeta, args.salida, nombre_raiz=args.nombre_raiz,
                                  solo=args.solo, sobrescribir=args.sobrescribir,
                                  saltar_guion_bajo=not args.incluir_guion_bajo,
                                  repo=RAIZ)  # fmt: skip
            print(f"{n} archivos en {sanear(str(args.salida), RAIZ)}")
        else:
            n = extraer_zip(args.zip, args.destino, quitar_carpeta=args.quitar_carpeta,
                            exigir=args.exigir)  # fmt: skip
            print(f"{n} archivos extraídos en {sanear(str(args.destino), RAIZ)}")
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        print(f"ERROR: {sanear(str(error), RAIZ)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
