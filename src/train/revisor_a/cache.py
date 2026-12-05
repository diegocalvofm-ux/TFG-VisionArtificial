"""La caché de vectores del revisor A: un vector por recorte, guardado una sola vez.

Qué es, en lenguaje llano: el extractor congelado convierte cada recorte en un vector (384 números
con DINOv2 ViT-S, 768 con SigLIP 2 B). Como el extractor no cambia, el vector de un recorte es
siempre el mismo: se calcula una vez (``extraer.py``) y se guarda aquí. Por cada extractor y
resolución hay tres archivos en ``extraccion.carpeta``:

- ``<modelo>_<lado>px.npy``: la matriz (recortes, dimensión) en float32;
- ``<modelo>_<lado>px.csv``: ``posicion,recorte_id``, el recorte de cada fila de la matriz;
- ``<modelo>_<lado>px.json``: cómo se hizo (modelo, licencia, lado, normalización, versiones,
  tiempo...) y la **huella sha256 de recortes.csv**. Si el dataset cambia, la huella ya no
  coincide y leer la caché da error: nunca se usan vectores de otro dataset.

La huella va en el JSON y no repetida en cada fila del CSV. Sin torch.
"""

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.experimentos.privacidad import contiene_ruta_absoluta, contiene_usuario
from src.train.etapa2.cv import huella_archivo

_ORDEN = "Crea la caché con `python -m src.train.revisor_a.extraer --config <yaml>`"


def nombre_cache(modelo_timm: str, lado: int, *, smoke: bool) -> str:
    """El nombre común de los tres archivos: ``<modelo>_<lado>px`` (``.smoke`` en el smoke).

    El lado va en el nombre para que dos resoluciones del mismo modelo nunca se mezclen.
    """
    return f"{modelo_timm}_{lado}px" + (".smoke" if smoke else "")


@dataclass(frozen=True)
class Cache:
    """Una caché ya leída y comprobada."""

    vectores: np.ndarray  # (recortes, dimensión), float32
    recorte_ids: list[str]  # el recorte de cada fila
    meta: dict

    def contiene(self, ids: Sequence[str]) -> list[bool]:
        """Para cada id, si tiene vector en la caché."""
        presentes = set(self.recorte_ids)
        return [i in presentes for i in ids]

    def filas(self, ids: Sequence[str]) -> np.ndarray:
        """Los vectores de ``ids``, en ese orden (un id repetido da su fila repetida).

        Error (``ValueError``) que lista los ids sin vector: con ellos faltaría un recorte.
        """
        posicion = {r: i for i, r in enumerate(self.recorte_ids)}
        faltan = [i for i in ids if i not in posicion]
        if faltan:
            mas = " ..." if len(faltan) > 10 else ""
            raise ValueError(f"{len(faltan)} recortes no tienen vector en la caché: "
                             f"{', '.join(faltan[:10])}{mas}. {_ORDEN}")  # fmt: skip
        return self.vectores[[posicion[i] for i in ids]]


def _sin_datos_personales(meta: Mapping) -> None:
    texto = json.dumps(meta, ensure_ascii=False)
    if contiene_ruta_absoluta(texto) or contiene_usuario(texto):
        raise ValueError("los metadatos de la caché no pueden llevar rutas absolutas ni el "
                         "usuario del sistema (el repositorio es público)")  # fmt: skip


def _reemplazar(temporal: Path, destino: Path) -> None:
    os.replace(temporal, destino)


def escribir_cache(carpeta: Path, nombre: str, vectores: np.ndarray, recorte_ids: Sequence[str],
                   recortes: Path, meta: Mapping) -> Path:  # fmt: skip
    """Guarda la caché ``nombre`` en ``carpeta`` y devuelve la ruta del ``.json``.

    En lenguaje llano: comprueba que hay un id por fila y sin repetir, y que ``meta`` no lleva
    rutas absolutas; añade a ``meta`` la huella de ``recortes`` y el tamaño de la matriz; escribe
    cada archivo con un nombre temporal y lo renombra al final. El ``.json`` va el último: si
    algo se corta antes, no hay ``.json`` y la caché no se puede leer (no queda una a medias que
    parezca buena).

    Error (``ValueError``) si las longitudes no casan, hay ids repetidos o ``meta`` tiene rutas.
    """
    vectores = np.asarray(vectores, dtype=np.float32)
    ids = [str(i) for i in recorte_ids]
    if vectores.ndim != 2 or len(vectores) != len(ids):
        raise ValueError(f"la matriz tiene {vectores.shape[0] if vectores.ndim else 0} filas y "
                         f"hay {len(ids)} recorte_id: deben coincidir")  # fmt: skip
    repetidos = sorted({i for i in ids if ids.count(i) > 1})
    if repetidos:
        raise ValueError(f"recorte_id repetidos: {', '.join(repetidos)}")
    completa = {**meta, "huella_recortes": huella_archivo(recortes), "n": len(ids),
                "dim": int(vectores.shape[1])}  # fmt: skip
    _sin_datos_personales(completa)

    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    base = carpeta / nombre
    temporal = carpeta / f"{nombre}.npy.tmp"
    with temporal.open("wb") as archivo:
        np.save(archivo, vectores)
    _reemplazar(temporal, base.with_name(f"{nombre}.npy"))
    temporal = carpeta / f"{nombre}.csv.tmp"
    lineas = ["posicion,recorte_id", *(f"{i},{r}" for i, r in enumerate(ids))]
    temporal.write_text("\n".join(lineas) + "\n", encoding="utf-8", newline="\n")
    _reemplazar(temporal, base.with_name(f"{nombre}.csv"))
    temporal = carpeta / f"{nombre}.json.tmp"
    temporal.write_text(json.dumps(completa, ensure_ascii=False, indent=1), encoding="utf-8")
    destino = base.with_name(f"{nombre}.json")
    _reemplazar(temporal, destino)
    return destino


def leer_cache(carpeta: Path, nombre: str, recortes: Path) -> Cache:
    """Lee la caché ``nombre`` y comprueba que corresponde al ``recortes`` de ahora.

    En lenguaje llano: si falta algún archivo, error que dice cómo crearla. Si la huella sha256
    de ``recortes`` no es la guardada (el dataset cambió desde la extracción), error: los vectores
    serían de otros recortes. También da error si la matriz y la lista de ids no tienen las mismas
    filas, si hay ids repetidos o si la dimensión no es la del ``.json``.
    """
    carpeta = Path(carpeta)
    rutas = {ext: carpeta / f"{nombre}.{ext}" for ext in ("json", "npy", "csv")}
    faltan = [r.name for r in rutas.values() if not r.is_file()]
    if faltan:
        raise FileNotFoundError(f"Falta la caché de vectores ({', '.join(faltan)} en "
                                f"{carpeta.name}/). {_ORDEN}")  # fmt: skip
    meta = json.loads(rutas["json"].read_text(encoding="utf-8"))
    actual = huella_archivo(recortes)
    if meta.get("huella_recortes") != actual:
        raise ValueError(f"La huella de recortes.csv no coincide con la de la caché {nombre} "
                         "(el dataset cambió después de extraer): vuelve a extraer")  # fmt: skip
    vectores = np.load(rutas["npy"], allow_pickle=False)
    lineas = rutas["csv"].read_text(encoding="utf-8").splitlines()
    if not lineas or lineas[0] != "posicion,recorte_id":
        raise ValueError(f"{rutas['csv'].name} no tiene la cabecera posicion,recorte_id")
    ids = []
    for esperada, linea in enumerate(lineas[1:]):
        posicion, _, recorte = linea.partition(",")
        if posicion != str(esperada) or not recorte:
            raise ValueError(f"{rutas['csv'].name}: la fila {esperada + 1} no es '{esperada},<id>'")
        ids.append(recorte)
    if vectores.ndim != 2 or len(vectores) != len(ids) or len(ids) != meta.get("n"):
        raise ValueError(f"La caché {nombre} está incompleta: la matriz tiene "
                         f"{vectores.shape[0] if vectores.ndim else 0} filas, el CSV {len(ids)} y "
                         f"el JSON dice {meta.get('n')}")  # fmt: skip
    if vectores.shape[1] != meta.get("dim"):
        raise ValueError(f"La caché {nombre}: dimensión {vectores.shape[1]} y el JSON dice "
                         f"{meta.get('dim')}")  # fmt: skip
    if len(set(ids)) != len(ids):
        raise ValueError(f"La caché {nombre} tiene recorte_id repetidos")
    return Cache(vectores.astype(np.float32, copy=False), ids, meta)
