"""Reparto fijo de las lechugas propias en pliegues, guardado como ``folds.json``.

Uso (desde la raíz del repositorio, en PowerShell):
    python -m src.train.etapa2.folds --dataset data/processed/etapa2_v3 --k 7 --semilla 42 `
        --salida configs/folds/etapa2_v3_k7.json [--comprobar]

Qué hace, en lenguaje llano: lee las lechugas propias de ``recortes.csv`` del dataset, su
variedad y cuáles tienen algún ``ROT_DECAY`` (``metadata.csv``), y las reparte con
``crear_folds`` (``src/train/etapa2/cv.py``), el mismo reparto que hace ``--cv-lechuga`` al
empezar una CV: misma semilla, mezclando variedades y separando las lechugas con podredumbre.
La diferencia es que aquí el reparto se guarda ANTES de entrenar, en un archivo del repositorio
(solo lleva lechuga_id y variedad), para que todos los experimentos usen los mismos pliegues
(``folds_de``).

Es más estricto que la CV: si el reparto tiene avisos (un pliegue sin alguna variedad o con dos
lechugas con ``ROT_DECAY``), es un error y no se escribe nada. Tampoco sobrescribe un archivo
que ya tiene otro reparto. Con ``--comprobar`` solo muestra el reparto.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.data.publicos import leer_metadata
from src.train.etapa2.cv import crear_folds
from src.train.etapa2.cv_ejecutar import lechugas_con_rot, variedades_de
from src.train.etapa2.datos import leer_recortes

RAIZ = Path(__file__).resolve().parents[3]


def folds_del_dataset(recortes: pd.DataFrame, metadata: pd.DataFrame, fuente: str, *, k: int,
                      semilla: int) -> dict:  # fmt: skip
    """El contenido de ``folds.json`` para las lechugas propias de ``recortes``.

    En lenguaje llano: las variedades y las lechugas con ``ROT_DECAY`` salen de ``metadata.csv``
    (``variedades_de`` y ``lechugas_con_rot``, las mismas funciones que usa la CV) y el reparto
    de ``crear_folds``. Error (``ValueError``) si ``crear_folds`` da algún aviso.
    """
    variedades = variedades_de(recortes, metadata, fuente)
    resultado = crear_folds(variedades, k, semilla, lechugas_con_rot(metadata, fuente, variedades))
    if resultado["avisos"]:
        raise ValueError("El reparto no cumple las condiciones: " + "; ".join(resultado["avisos"]))
    return resultado


def escribir_folds(ruta: Path, folds: dict) -> bool:
    """Escribe ``folds`` en ``ruta`` (JSON utf-8). Devuelve True si lo ha escrito.

    Si el archivo ya existe con el mismo reparto, no lo toca (devuelve False). Si tiene otro
    reparto, lanza ``ValueError``: cambiar los pliegues de un dataset rompe la comparación con
    los experimentos que ya los usaron, así que hay que borrarlo a mano o usar otro nombre.
    """
    ruta = Path(ruta)
    if ruta.is_file():
        if json.loads(ruta.read_text(encoding="utf-8")) == folds:
            return False
        raise ValueError(f"{ruta.name} ya existe con un reparto distinto: no se sobrescribe")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(folds, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return True


def formatear(folds: dict) -> str:
    """Texto legible del reparto para la consola."""
    lineas = [f"Reparto en {folds['k']} pliegues (semilla {folds['semilla']}); con ROT_DECAY: "
              f"{', '.join(folds['lechugas_rot_decay']) or '-'}"]  # fmt: skip
    for pliegue in folds["pliegues"]:
        lineas.append(f"  pliegue {pliegue['pliegue']}: {', '.join(pliegue['prueba'])}")
    return "\n".join(lineas)


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.train.etapa2.folds",
        description="Reparte las lechugas propias de un dataset de la etapa 2 en K pliegues.",
    )
    parser.add_argument("--dataset", required=True, help="p. ej. data/processed/etapa2_v3")
    parser.add_argument("--metadata", default="data/metadata.csv")
    parser.add_argument("--fuente", default="propio", help="fuente de las fotos propias")
    parser.add_argument("--k", required=True, type=int, help="número de pliegues")
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--salida", required=True, help="p. ej. configs/folds/etapa2_v3_k7.json")
    parser.add_argument("--raiz", type=Path, default=RAIZ, help="raíz de las rutas relativas")
    parser.add_argument("--comprobar", action="store_true", help="muestra el reparto sin escribir")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Calcula el reparto y lo escribe. Devuelve 0 si va bien y 1 si hay un error."""
    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(errors="replace")
    argumentos = crear_parser().parse_args(argv)
    raiz = argumentos.raiz
    try:
        recortes, _ = leer_recortes(raiz / argumentos.dataset, admitir_cv=True)
        metadata = leer_metadata(raiz / argumentos.metadata)
        if metadata is None:
            raise FileNotFoundError(f"No existe {argumentos.metadata}")
        folds = folds_del_dataset(recortes, metadata, argumentos.fuente, k=argumentos.k,
                                  semilla=argumentos.semilla)  # fmt: skip
        print(formatear(folds))
        if argumentos.comprobar:
            print("(--comprobar: no se ha escrito nada)")
        elif escribir_folds(raiz / argumentos.salida, folds):
            print(f"Escrito {argumentos.salida}")
        else:
            print(f"{argumentos.salida} ya tenía este mismo reparto: no se ha tocado")
    except (ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
