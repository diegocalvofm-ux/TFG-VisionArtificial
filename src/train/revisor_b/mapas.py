"""Mapas de calor del revisor B y el mosaico de ejemplos para la memoria.

Qué hace, en lenguaje llano: la puntuación de cada parche (28 x 28 con WideResNet) se reescala al
tamaño del recorte y se suaviza con un filtro gaussiano (σ = 4 píxeles, como el artículo; solo
para que se vea bien: la decisión usa las puntuaciones sin suavizar). Se pinta encima del recorte
con una escala de color fija respecto al umbral: azul = muy por debajo, el umbral en el centro
(verde-amarillo) y rojo = 1,5 veces el umbral o más.

El mosaico junta unas 12 fotos de prueba: aciertos (verdaderos positivos y negativos) y errores
(falsos positivos y negativos), las más claras de cada caso.
"""

import cv2
import numpy as np
import pandas as pd

ORDEN_CASOS = ("VP", "FN", "FP", "VN")
_TEXTO_CASO = {"VP": "VP defecto marcado", "FN": "FN defecto sin marcar",
               "FP": "FP sana marcada", "VN": "VN sana sin marcar"}  # fmt: skip


def mapa_calor(mapa_parche: np.ndarray, lado: int, sigma: float) -> np.ndarray:
    """La rejilla de puntuaciones reescalada (bilineal) a ``lado`` x ``lado`` y suavizada."""
    calor = cv2.resize(np.asarray(mapa_parche, dtype=np.float32), (lado, lado),
                       interpolation=cv2.INTER_LINEAR)  # fmt: skip
    if sigma > 0:
        calor = cv2.GaussianBlur(calor, (0, 0), sigmaX=float(sigma))
    return calor


def superponer(recorte_bgr: np.ndarray, calor: np.ndarray, umbral: float) -> np.ndarray:
    """El recorte con el mapa encima, mitad y mitad.

    Escala fija respecto al umbral: 0,5·umbral o menos → azul; 1,5·umbral o más → rojo.
    """
    relativo = np.clip(calor / umbral - 0.5, 0.0, 1.0)
    color = cv2.applyColorMap((relativo * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(recorte_bgr, 0.5, color, 0.5, 0)


def caso(defecto: int, anomala: int) -> str:
    """VP, FN, FP o VN según la referencia (defecto) y la decisión (anómala)."""
    return {(1, 1): "VP", (1, 0): "FN", (0, 1): "FP", (0, 0): "VN"}[(int(defecto), int(anomala))]


def elegir_ejemplos(fotos: pd.DataFrame, n: int) -> pd.DataFrame:
    """Unas ``n`` fotos repartidas entre VP, FN, FP y VN, las más claras de cada caso.

    En lenguaje llano: de cada caso, primero las de puntuación normalizada más extrema (VP y FP:
    las más altas; FN y VN: las más bajas). Se reparte por turnos (una de cada caso, otra de
    cada caso...) hasta llegar a ``n``: si un caso tiene pocas, las demás ocupan su sitio.
    ``fotos`` lleva ``defecto_ref``, ``anomala`` y ``normalizada``; las sin referencia no entran.
    """
    con_ref = fotos[pd.to_numeric(fotos["defecto_ref"], errors="coerce").notna()].copy()
    con_ref["caso"] = [caso(d, a) for d, a in zip(con_ref["defecto_ref"].astype(float).astype(int),
                                                  con_ref["anomala"].astype(float).astype(int),
                                                  strict=True)]  # fmt: skip
    con_ref["normalizada"] = con_ref["normalizada"].astype(float)
    colas = {c: con_ref[con_ref["caso"] == c].sort_values("normalizada",
                                                          ascending=c in ("FN", "VN"))
             for c in ORDEN_CASOS}  # fmt: skip
    elegidas, posicion = [], 0
    while len(elegidas) < n and any(posicion < len(t) for t in colas.values()):
        for c in ORDEN_CASOS:
            if posicion < len(colas[c]) and len(elegidas) < n:
                elegidas.append(colas[c].iloc[posicion])
        posicion += 1
    return pd.DataFrame(elegidas).reset_index(drop=True)


def _rotulo(imagen: np.ndarray, lineas: list[str]) -> np.ndarray:
    """Añade debajo de la imagen una franja negra con las líneas de texto (ASCII)."""
    alto_linea = 18
    franja = np.zeros((alto_linea * len(lineas) + 6, imagen.shape[1], 3), dtype=np.uint8)
    for i, linea in enumerate(lineas):
        cv2.putText(franja, linea, (4, alto_linea * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)  # fmt: skip
    return np.vstack([imagen, franja])


def crear_mosaico(paneles: list[tuple[np.ndarray, list[str]]], columnas: int = 4) -> np.ndarray:
    """Une los paneles (imagen BGR y líneas de rótulo) en una cuadrícula de ``columnas``."""
    if not paneles:
        raise ValueError("no hay fotos para el mosaico")
    rotulados = [_rotulo(imagen, lineas) for imagen, lineas in paneles]
    alto = max(p.shape[0] for p in rotulados)
    ancho = max(p.shape[1] for p in rotulados)
    filas = []
    for inicio in range(0, len(rotulados), columnas):
        fila = [cv2.copyMakeBorder(p, 0, alto - p.shape[0], 0, ancho - p.shape[1],
                                   cv2.BORDER_CONSTANT, value=(0, 0, 0))
                for p in rotulados[inicio : inicio + columnas]]  # fmt: skip
        fila += [np.zeros((alto, ancho, 3), dtype=np.uint8)] * (columnas - len(fila))
        filas.append(np.hstack([cv2.copyMakeBorder(p, 2, 2, 2, 2, cv2.BORDER_CONSTANT,
                                                   value=(255, 255, 255)) for p in fila]))
    return np.vstack(filas)


def rotulo_de(fila) -> list[str]:
    """Las líneas de texto de un panel: foto, caso, puntuación frente al umbral y defectos."""
    defectos = str(fila["defectos_ref"] or "sana").replace("daño", "dano")  # cv2 solo pinta ASCII
    return [
        f"{fila['image_id']} ({fila['tipo']}, pliegue {fila['pliegue']})",
        f"{_TEXTO_CASO[fila['caso']]}",
        f"puntuacion/umbral = {float(fila['normalizada']):.2f}",
        f"ref: {defectos}",
    ]
