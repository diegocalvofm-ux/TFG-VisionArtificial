"""Métricas del pipeline por lechuga: por grupo (por foto y por toma) y de la salida global.

Se comparan las etiquetas predichas con las de referencia de ``metadata.csv``. Solo cuentan las
filas cuya referencia es visible: si en la referencia el grupo es ``NO_VISIBLE`` (o está vacío),
no hay nada con qué comparar. En cambio, si el pipeline dice ``NO_VISIBLE`` donde la referencia
ve una etiqueta, es un error: por eso ``NO_VISIBLE`` es una columna más de la matriz.

Reutiliza ``matriz_confusion`` y ``exactitud_equilibrada`` de la etapa 2 (sin torch).
"""

from collections.abc import Mapping, Sequence

import numpy as np

from src.data.schema import GLOBAL_LEVELS, GROUPS, NO_VISIBLE, is_blank
from src.train.etapa2.metricas import exactitud_equilibrada, matriz_confusion


def _matriz(referencia: Sequence[str], prediccion: Sequence[str], clases: Sequence[str]) -> dict:
    """Matriz de confusión (fila = real, columna = predicha), ``n``, exactitud y soporte."""
    indice = {clase: i for i, clase in enumerate(clases)}
    for valor in (*referencia, *prediccion):
        if valor not in indice:
            raise ValueError(f"Etiqueta {valor!r} no válida (válidas: {', '.join(clases)})")
    matriz = matriz_confusion(
        np.array([indice[v] for v in referencia], dtype=int),
        np.array([indice[v] for v in prediccion], dtype=int),
        len(clases),
    )
    return {
        "n": len(referencia),
        "exactitud_equilibrada": exactitud_equilibrada(matriz),
        "matriz": matriz.tolist(),
        "etiquetas": list(clases),
        "soporte": {c: int(n) for c, n in zip(clases, matriz.sum(axis=1), strict=True)},
    }


def metricas_grupo(
    referencia: Sequence[str], prediccion: Sequence[str], etiquetas: Sequence[str]
) -> dict:
    """Métricas de un grupo con las filas cuya referencia es visible.

    En lenguaje llano: se descartan las filas con referencia ``NO_VISIBLE`` o vacía; con las demás
    se cuenta la matriz de confusión con las etiquetas del grupo y ``NO_VISIBLE`` como última
    clase (la fila de ``NO_VISIBLE`` queda siempre a cero y no entra en la exactitud equilibrada).
    Devuelve ``n`` (filas que cuentan), ``exactitud_equilibrada`` (media del acierto de cada clase
    presente; ``None`` si ``n`` es 0), ``matriz``, ``etiquetas`` (el orden de la matriz) y
    ``soporte`` (filas reales de cada etiqueta del grupo, sin ``NO_VISIBLE``).

    Error: ``ValueError`` si las listas no tienen la misma longitud o hay una etiqueta que no es
    del grupo.
    """
    if len(referencia) != len(prediccion):
        raise ValueError(
            f"Referencia y predicción con distinta longitud ({len(referencia)} y {len(prediccion)})"
        )
    pares = [(r, p) for r, p in zip(referencia, prediccion, strict=True)
             if not is_blank(r) and r != NO_VISIBLE]  # fmt: skip
    resultado = _matriz([r for r, _ in pares], [p for _, p in pares], [*etiquetas, NO_VISIBLE])
    del resultado["soporte"][NO_VISIBLE]
    return resultado


def metricas_grupos(
    referencias: Sequence[Mapping[str, str]], predicciones: Sequence[Mapping[str, str]]
) -> dict[str, dict]:
    """``metricas_grupo`` de los seis grupos; cada fila es ``{grupo: etiqueta}``."""
    return {
        grupo: metricas_grupo(
            [r[grupo] for r in referencias], [p[grupo] for p in predicciones], etiquetas
        )
        for grupo, etiquetas in GROUPS.items()
    }


def metricas_global(referencia: Sequence[str], prediccion: Sequence[str]) -> dict:
    """Matriz 3x3 de la salida global (ACCEPT, REVIEW, NON-CONFORMING) y su exactitud equilibrada.

    Mismas claves que ``metricas_grupo``. Error: ``ValueError`` si hay un valor que no es un nivel.
    """
    if len(referencia) != len(prediccion):
        raise ValueError(
            f"Referencia y predicción con distinta longitud ({len(referencia)} y {len(prediccion)})"
        )
    return _matriz(list(referencia), list(prediccion), GLOBAL_LEVELS)
