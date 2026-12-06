"""Qué es "sano" para el revisor B, qué defectos tiene una referencia y cómo se combina con exp008.

Sin torch. Las etiquetas salen de ``src/data/schema.py`` (la primera de cada grupo es la de "sin
defecto").
"""

from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from src.data.schema import GLOBAL_LEVELS, GROUPS, NO_VISIBLE, is_blank

# Los grupos de ASPECTO: lo que un detector de anomalías puede ver en la superficie de la lechuga.
# corte y recorte no cuentan (una batavia "tal como viene" tiene ROOT_REMAINS y es normal).
GRUPOS_ASPECTO = ("hojas_ext", "color", "daño_fisico", "daño_bio")
# La etiqueta "sin defecto" de cada uno de los seis grupos (la primera en schema.py). Aquí solo se
# usan las de aspecto; corte y recorte las usa el análisis OK / defecto (src/eval/ok_defecto.py).
ETIQUETA_OK = {grupo: etiquetas[0] for grupo, etiquetas in GROUPS.items()}
# Vistas con las que se construye el banco y se puntúa (C, F y G). La base (B) se ve muy distinta
# (tallo, corte) y no entra.
VISTAS_NORMALES = ("cenital", "lateral_a", "lateral_b")
# Nombres de los defectos en el desglose: ROT_DECAY aparte del resto de daño_bio.
DEFECTOS = ("ROT_DECAY", "color", "hojas_ext", "daño_fisico", "daño_bio_otro")

ACEPTAR, REVISAR = GLOBAL_LEVELS[0], GLOBAL_LEVELS[1]


def defectos_aspecto(referencia: Mapping[str, str | None]) -> list[str] | None:
    """Los defectos de aspecto de una referencia (vacía = sana); ``None`` si no hay referencia.

    En lenguaje llano: un grupo de aspecto en su etiqueta OK o en NO_VISIBLE no es defecto (si no
    se ve, para este fin cuenta como sano). En ``daño_bio``, ROT_DECAY se nombra aparte
    (``ROT_DECAY``) y cualquier otro como ``daño_bio_otro``. El orden es el de ``GRUPOS_ASPECTO``.
    """
    if any(is_blank(referencia.get(grupo)) for grupo in GRUPOS_ASPECTO):
        return None
    defectos = []
    for grupo in GRUPOS_ASPECTO:
        etiqueta = referencia[grupo]
        if etiqueta in (ETIQUETA_OK[grupo], NO_VISIBLE):
            continue
        if grupo == "daño_bio":
            defectos.append("ROT_DECAY" if etiqueta == "ROT_DECAY" else "daño_bio_otro")
        else:
            defectos.append(grupo)
    return defectos


def fotos_sanas(tabla: pd.DataFrame, fuente: str) -> pd.DataFrame:
    """Las filas de ``recortes.csv`` que forman lo "normal": propias, vista C/F/G y sanas.

    Sana = los cuatro grupos de aspecto en OK o NO_VISIBLE. La tabla que se pasa debe ser ya la
    del train del pliegue (así lo hace ``cv.py``); aquí no se mira el pliegue.
    """
    propias = tabla[(tabla["fuente"] == fuente) & tabla["vista"].isin(VISTAS_NORMALES)]
    sanas = [defectos_aspecto(fila) == [] for fila in propias.to_dict("records")]
    return propias[sanas].reset_index(drop=True)


def estado_de(imagen_origen: str) -> str:
    """El estado de una foto propia a partir de su nombre ``<lechuga>_<estado>_<vista>.jpg``."""
    partes = Path(imagen_origen).stem.split("_")
    if len(partes) != 3 or not all(partes):
        raise ValueError(f"el nombre {imagen_origen!r} no es <lechuga>_<estado>_<vista>")
    return partes[1]


def combinar_salida(salida: str, anomala: bool) -> str:
    """La regla del revisor B: si la toma es anómala y la salida era ACCEPT, pasa a REVIEW.

    Cualquier otro caso se queda igual: el revisor B nunca baja la gravedad (ni sube a
    NON-CONFORMING: solo pide que alguien la mire). Error si ``salida`` no es un nivel válido.
    """
    if salida not in GLOBAL_LEVELS:
        raise ValueError(f"salida global no válida: {salida!r} (válidas: "
                         f"{', '.join(GLOBAL_LEVELS)})")  # fmt: skip
    return REVISAR if anomala and salida == ACEPTAR else salida
