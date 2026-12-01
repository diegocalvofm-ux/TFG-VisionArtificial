"""Imagen de resumen de una toma: las cuatro vistas con su caja, las seis etiquetas y la salida.

Arriba, una rejilla 2x2 con las vistas en el orden del YAML (C, F, G, B): cada foto encajada sin
deformar en su celda, con la caja de RF-DETR en rojo y su confianza; si no hubo detección, un
rótulo "SIN DETECCION"; si falta la foto, la celda queda en gris con "SIN FOTO". Debajo, un panel
con la etiqueta de cada grupo en la toma (su probabilidad y de qué vista sale) y una banda con la
salida global en el color de su nivel (verde, ámbar o rojo, los de ``src/pipeline/draw.py``).

Es solo para revisar a ojo: no se usa para medir nada.
"""

import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from src.data.schema import GLOBAL_LEVELS, GROUPS, NO_VISIBLE
from src.eval.salidas import dibujar_cajas
from src.pipeline.draw import COLORES, texto_ascii
from src.pipeline.toma import Eleccion
from src.pipeline.types import Detection

COLOR_FONDO = (60, 60, 60)  # gris de las celdas vacías y del fondo alrededor de cada foto
_COLOR_TEXTO = (255, 255, 255)
_COLOR_ROTULO = (0, 0, 255)
_FUENTE = cv2.FONT_HERSHEY_SIMPLEX
_REFERENCIA_PX = 1600  # con este ancho, la letra tiene tamaño 1


@dataclass(frozen=True)
class VistaMosaico:
    """Una foto de la toma: la imagen (BGR, ya girada por EXIF), su caja y la confianza.

    ``caja`` va en esquinas ``(x1, y1, x2, y2)`` de la imagen original; ``None`` = sin detección
    (se usó la imagen entera).
    """

    imagen: np.ndarray
    caja: tuple[int, int, int, int] | None
    confianza: float | None


def a_ascii(texto: str) -> str:
    """Texto que OpenCV puede pintar: sin tildes (``daño`` -> ``dano``) y ``?`` en lo demás.

    En lenguaje llano: la descomposición NFKD separa cada letra de su tilde (ñ = n + ~), se
    quitan las tildes y lo que siga sin ser ASCII (¿, €...) lo cambia ``texto_ascii`` por ``?``.
    """
    sin_tildes = "".join(
        c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c)
    )
    return texto_ascii(sin_tildes)


def _escribir(lienzo, texto, origen, escala, color, grosor=1) -> None:
    cv2.putText(lienzo, a_ascii(texto), origen, _FUENTE, escala, color, grosor, cv2.LINE_AA)


def _celda(vista: VistaMosaico | None, letra: str, nombre: str, lado: int, escala: float):
    """Una celda cuadrada de ``lado`` px con la foto encajada (o vacía) y sus rótulos."""
    celda = np.full((lado, lado, 3), COLOR_FONDO, dtype=np.uint8)
    alto_linea = cv2.getTextSize("X", _FUENTE, escala, 1)[0][1] + max(4, round(8 * escala))
    if vista is not None:
        alto, ancho = vista.imagen.shape[:2]
        factor = lado / max(alto, ancho)
        nuevo = (max(1, round(ancho * factor)), max(1, round(alto * factor)))
        interpolacion = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
        foto = cv2.resize(vista.imagen, nuevo, interpolation=interpolacion)
        if vista.caja is not None:
            caja = tuple(round(v * factor) for v in vista.caja)
            confianza = 0.0 if vista.confianza is None else vista.confianza
            foto = dibujar_cajas(foto, [], [Detection(box=caja, score=confianza)])
        arriba, izquierda = (lado - nuevo[1]) // 2, (lado - nuevo[0]) // 2
        celda[arriba : arriba + nuevo[1], izquierda : izquierda + nuevo[0]] = foto
        if vista.caja is None:
            _escribir(celda, "SIN DETECCION", (6, 2 * alto_linea), escala, _COLOR_ROTULO, 2)
    else:
        tamano = cv2.getTextSize("SIN FOTO", _FUENTE, escala * 1.5, 2)[0]
        _escribir(celda, "SIN FOTO", ((lado - tamano[0]) // 2, (lado + tamano[1]) // 2),
                  escala * 1.5, _COLOR_TEXTO, 2)  # fmt: skip
    _escribir(celda, f"{letra} {nombre}", (6, alto_linea), escala, _COLOR_TEXTO, 2)
    return celda


def _linea_grupo(grupo: str, eleccion: Eleccion, provisionales: Sequence[str]) -> str:
    if eleccion.etiqueta == NO_VISIBLE:
        return f"{grupo}: {NO_VISIBLE}"
    marca = " *" if eleccion.etiqueta in provisionales else ""
    probabilidad = "" if eleccion.probabilidad is None else f"p={eleccion.probabilidad:.2f}, "
    return f"{grupo}: {eleccion.etiqueta}{marca} ({probabilidad}vista {eleccion.letra})"


def crear_mosaico(
    vistas: Mapping[str, VistaMosaico],
    orden: Sequence[tuple[str, str]],
    grupos: Mapping[str, Eleccion],
    nivel: str,
    provisionales: Sequence[str],
    titulo: str,
    lado_px: int,
) -> np.ndarray:
    """Devuelve la imagen de resumen de una toma (BGR, ``lado_px`` de ancho).

    En lenguaje llano: ``vistas`` es ``{letra: VistaMosaico}`` (pueden faltar letras), ``orden``
    las cuatro ``(letra, nombre de la vista)`` en el orden de la rejilla, ``grupos`` la etiqueta
    de cada grupo en la toma (``combinar_toma``), ``nivel`` la salida global y ``provisionales``
    las etiquetas PENDIENTE (se marcan con ``*``). El tamaño de letra crece con ``lado_px``.

    Error: ``ValueError`` si ``nivel`` no es uno de ``GLOBAL_LEVELS``.
    """
    if nivel not in GLOBAL_LEVELS:
        raise ValueError(f"Nivel {nivel!r} no válido (válidos: {', '.join(GLOBAL_LEVELS)})")
    escala = lado_px / _REFERENCIA_PX
    celda = lado_px // 2
    rejilla = np.full((2 * celda, lado_px, 3), COLOR_FONDO, dtype=np.uint8)
    for posicion, (letra, nombre) in enumerate(orden[:4]):
        fila, columna = divmod(posicion, 2)
        rejilla[fila * celda : (fila + 1) * celda, columna * celda : (columna + 1) * celda] = (
            _celda(vistas.get(letra), letra, nombre, celda, escala)
        )

    letra_panel = escala * 1.1
    alto_texto = cv2.getTextSize("X", _FUENTE, letra_panel, 1)[0][1]
    interlinea = alto_texto + max(6, round(16 * escala))
    lineas = [titulo, *(_linea_grupo(g, grupos[g], provisionales) for g in GROUPS)]
    if any(grupos[g].etiqueta in provisionales for g in GROUPS):
        lineas.append("* nivel PENDIENTE (provisional): cuenta como REVIEW")
    margen = max(6, round(16 * escala))
    panel = np.zeros((2 * margen + interlinea * len(lineas), lado_px, 3), dtype=np.uint8)
    for i, linea in enumerate(lineas):
        _escribir(panel, linea, (margen, margen + alto_texto + i * interlinea), letra_panel,
                  _COLOR_TEXTO, 2 if i == 0 else 1)  # fmt: skip

    letra_banda = escala * 2
    tamano = cv2.getTextSize(nivel, _FUENTE, letra_banda, 3)[0]
    banda = np.full((tamano[1] + 4 * margen, lado_px, 3), COLORES[GLOBAL_LEVELS.index(nivel)],
                    dtype=np.uint8)  # fmt: skip
    _escribir(banda, nivel, ((lado_px - tamano[0]) // 2, (banda.shape[0] + tamano[1]) // 2),
              letra_banda, _COLOR_TEXTO, 3)  # fmt: skip
    return np.vstack([rejilla, panel, banda])
