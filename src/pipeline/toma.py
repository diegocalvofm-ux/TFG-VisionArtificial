"""De las fotos de una toma a una sola etiqueta por grupo.

Una *toma* es el conjunto de fotos de una lechuga en un estado (hasta cuatro vistas: cenital C,
laterales F y G y base B). El clasificador de la etapa 2 da una etiqueta por grupo en cada foto,
pero no todas las vistas ven todos los grupos (el corte solo se ve desde la base). Aquí:

1. ``etiquetas_visibles``: en cada foto, los grupos que esa vista no ve pasan a ``NO_VISIBLE``
   (matriz de visibilidad del YAML de la ingesta, ``visibilidad``).
2. ``combinar_toma``: en cada grupo se queda la etiqueta MÁS GRAVE entre las vistas que lo ven.

Este módulo no carga modelos ni lee archivos: es lógica determinista y se prueba sin datos.
"""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

from src.data.schema import GLOBAL_LEVELS, GROUPS, NO_VISIBLE
from src.evaluation.aggregate import PENDIENTE, _nivel_en_tabla

_REVIEW = GLOBAL_LEVELS.index("REVIEW")


class Eleccion(NamedTuple):
    """La etiqueta que se queda un grupo en la toma, su probabilidad y la vista de la que sale.

    ``probabilidad`` es ``None`` si no se dieron probabilidades (la referencia) y ``letra`` es
    ``None`` si ninguna vista de la toma ve el grupo (la etiqueta es entonces ``NO_VISIBLE``).
    """

    etiqueta: str
    probabilidad: float | None
    letra: str | None


def etiquetas_visibles(
    prediccion: Mapping[str, Mapping], letra: str, visibilidad: Mapping[str, frozenset[str]]
) -> dict[str, str]:
    """Etiqueta de cada grupo en una foto, con ``NO_VISIBLE`` en los que su vista no ve.

    En lenguaje llano: ``prediccion`` es lo que devuelve ``predecir`` para una imagen
    (``{grupo: {"etiqueta": ..., "probabilidades": ...}}``) y el modelo siempre da una etiqueta
    para los seis grupos, también para los que no se pueden ver desde esa vista. Si la letra de la
    vista (C, F, G o B) no está en ``visibilidad[grupo]``, ese grupo pasa a ``NO_VISIBLE``.
    Devuelve ``{grupo: etiqueta}`` en el orden de ``GROUPS``.

    Error: ``ValueError`` si falta algún grupo en la predicción o en la matriz.
    """
    faltan = [g for g in GROUPS if g not in prediccion or g not in visibilidad]
    if faltan:
        raise ValueError(f"Faltan grupos en la predicción o en la visibilidad: {', '.join(faltan)}")
    return {
        grupo: prediccion[grupo]["etiqueta"] if letra in visibilidad[grupo] else NO_VISIBLE
        for grupo in GROUPS
    }


def rango(grupo: str, etiqueta: str, tabla: Mapping[str, Mapping[str, str]]) -> tuple[int, int]:
    """Gravedad de una etiqueta como ``(nivel, subrango)``; mayor = más grave.

    En lenguaje llano: ``nivel`` es la posición del nivel de la tabla de salida global en
    ACCEPT (0), REVIEW (1) y NON-CONFORMING (2); una etiqueta PENDIENTE cuenta como REVIEW, igual
    que en ``aggregate``. ``subrango`` desempata dentro del mismo nivel: 2 para las ``_MAJOR``, 1
    para cualquier otro defecto (las ``_LIGHT``, WILTING, TORN_LEAF...) y 0 para la etiqueta sin
    defecto del grupo (la primera de ``GROUPS``).

    PROVISIONAL: el subrango es el criterio "MAJOR > LIGHT > OK" acordado para esta versión.

    Error: ``ValueError`` si la tabla no tiene nivel (o tiene uno inválido) para la etiqueta.
    """
    nivel = _nivel_en_tabla(grupo, etiqueta, tabla)
    posicion = _REVIEW if nivel == PENDIENTE else GLOBAL_LEVELS.index(nivel)
    if etiqueta == GROUPS[grupo][0]:
        subrango = 0
    elif etiqueta.endswith("_MAJOR"):
        subrango = 2
    else:
        subrango = 1
    return posicion, subrango


def combinar_toma(
    etiquetas_por_vista: Mapping[str, Mapping[str, str]],
    orden_vistas: Sequence[str],
    tabla: Mapping[str, Mapping[str, str]],
    probabilidades: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Eleccion]:
    """Una etiqueta por grupo para toda la toma: la más grave entre las vistas que lo ven.

    En lenguaje llano, para cada grupo:

    1. Se miran solo las vistas en que el grupo es visible (las que no lo ven ya traen
       ``NO_VISIBLE``, ver ``etiquetas_visibles``).
    2. Gana la etiqueta de mayor ``rango``: primero el nivel (NON-CONFORMING > REVIEW > ACCEPT,
       con PENDIENTE como REVIEW) y, a igual nivel, MAJOR > otro defecto > OK.
    3. Si aún empatan, gana la de mayor probabilidad del modelo en su foto y, después, la vista
       que va antes en ``orden_vistas`` (C, F, G, B). Sin ``probabilidades`` (la referencia),
       decide directamente el orden de las vistas.
    4. Si ninguna vista de la toma ve el grupo (p. ej. falta la base y el grupo es ``corte``),
       queda ``NO_VISIBLE``; ``aggregate`` lo contará como REVIEW.

    ``etiquetas_por_vista`` es ``{letra: {grupo: etiqueta}}`` (puede faltar alguna vista: se
    admiten tomas incompletas) y ``probabilidades`` es ``{letra: {grupo: probabilidad de su
    etiqueta}}``. Devuelve ``{grupo: Eleccion}`` en el orden de ``GROUPS``.

    PROVISIONAL (decisión del autor, pendiente del tutor): la regla de "la más grave" y el
    desempate por probabilidad y orden de vistas.

    Errores (``ValueError``): toma sin ninguna vista, letra que no está en ``orden_vistas``,
    o etiqueta sin nivel en la tabla.
    """
    if not etiquetas_por_vista:
        raise ValueError("La toma no tiene ninguna vista")
    raras = [letra for letra in etiquetas_por_vista if letra not in orden_vistas]
    if raras:
        raise ValueError(
            f"Vistas que no están en el orden ({', '.join(orden_vistas)}): {', '.join(raras)}"
        )
    probabilidades = probabilidades or {}
    letras = sorted(etiquetas_por_vista, key=list(orden_vistas).index)

    combinada: dict[str, Eleccion] = {}
    for grupo in GROUPS:
        mejor, clave_mejor = Eleccion(NO_VISIBLE, None, None), None
        for posicion, letra in enumerate(letras):
            etiqueta = etiquetas_por_vista[letra][grupo]
            if etiqueta == NO_VISIBLE:
                continue
            probabilidad = probabilidades.get(letra, {}).get(grupo)
            # Mayor clave = gana. La posición va negada: a igualdad, gana la vista que va antes.
            clave = (*rango(grupo, etiqueta, tabla),
                     -1.0 if probabilidad is None else probabilidad, -posicion)  # fmt: skip
            if clave_mejor is None or clave > clave_mejor:
                mejor, clave_mejor = Eleccion(etiqueta, probabilidad, letra), clave
        combinada[grupo] = mejor
    return combinada
