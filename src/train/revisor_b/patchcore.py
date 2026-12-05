"""El núcleo de PatchCore (Roth et al., CVPR 2022): banco de memoria, coreset y puntuación.

Qué es, en lenguaje llano: el extractor congelado convierte cada foto en una rejilla de
*parches* (28 x 28 con WideResNet a 224 px), cada uno descrito por un vector. PatchCore guarda en
un *banco de memoria* los vectores de los parches de las fotos normales (sanas). Para juzgar una
foto nueva, cada uno de sus parches se compara con el parche más parecido del banco: si hasta el
más parecido está lejos, ese trozo de lechuga no se parece a nada sano visto antes. La puntuación
de la foto es la del parche más raro (el máximo).

Como el banco tendría decenas de miles de vectores, se reduce con un *coreset*: un subconjunto
pequeño (10 %) elegido para que cubra todo el conjunto (ningún parche queda lejos de un elegido).

Este módulo es solo numpy: se prueba sin torch ni pesos. La agregación local 3 x 3 y la unión de
capas se hacen antes, en ``extractor.py``.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OpcionesPatchCore:
    """Parámetros de PatchCore (sección ``patchcore`` del YAML y la semilla)."""

    vecindario: int  # agregación local p x p (se aplica en extractor.py)
    proporcion: float  # fracción de parches que queda en el banco
    dim_proyeccion: int | None  # dimensión de la proyección aleatoria del coreset (None = sin)
    semilla: int
    lote: int  # parches de consulta por lote al buscar el vecino más cercano


@dataclass(frozen=True)
class BancoMemoria:
    """Un banco de memoria: los parches elegidos y de dónde salen."""

    parches: np.ndarray  # (m, dim) float32
    n_original: int  # parches antes del coreset
    lechugas: tuple[str, ...]  # lechugas cuyas fotos forman el banco (ordenadas)
    fotos: int

    @property
    def dim(self) -> int:
        return int(self.parches.shape[1])


def _cuadrados(a: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", a, a)


def coreset_kcenter(puntos: np.ndarray, proporcion: float, dim_proyeccion: int | None,
                    semilla: int) -> np.ndarray:  # fmt: skip
    """Índices de un coreset k-center voraz con ``round(n * proporcion)`` puntos (al menos 1).

    En lenguaje llano (algoritmo 1 del artículo):

    1. Para ir más rápido, los vectores se proyectan a ``dim_proyeccion`` dimensiones con una
       matriz aleatoria gaussiana (con la semilla). Una proyección así conserva aproximadamente
       las distancias (lema de Johnson-Lindenstrauss), que es lo único que usa el algoritmo.
    2. Se empieza por un punto elegido con la semilla.
    3. Se repite: el siguiente punto es el que está MÁS LEJOS de todos los ya elegidos (su
       distancia al elegido más cercano es la mayor). Así se van tapando los huecos: al final,
       cualquier punto del conjunto está cerca de algún elegido.

    Se guarda para cada punto su distancia al elegido más cercano y se actualiza con cada nuevo
    elegido (n operaciones por paso). Devuelve los índices en el orden en que se eligieron.
    """
    puntos = np.asarray(puntos, dtype=np.float32)
    n = len(puntos)
    k = min(n, max(1, round(n * proporcion)))
    if k == n:
        return np.arange(n)
    generador = np.random.default_rng(semilla)
    if dim_proyeccion is not None and dim_proyeccion < puntos.shape[1]:
        matriz = generador.standard_normal((puntos.shape[1], dim_proyeccion)).astype(np.float32)
        puntos = puntos @ (matriz / math.sqrt(dim_proyeccion))
    normas = _cuadrados(puntos)
    elegidos = np.empty(k, dtype=np.int64)
    minimas = np.full(n, np.inf, dtype=np.float64)
    actual = int(generador.integers(n))
    for paso in range(k):
        elegidos[paso] = actual
        # ‖x − c‖² = ‖x‖² + ‖c‖² − 2·x·c, para todos los x a la vez.
        distancias = normas + normas[actual] - 2.0 * (puntos @ puntos[actual])
        np.minimum(minimas, distancias, out=minimas)
        minimas[actual] = -1.0  # un elegido nunca se vuelve a elegir
        actual = int(np.argmax(minimas))
    return elegidos


def distancias_vecino(consulta: np.ndarray, banco: np.ndarray, lote: int = 4096) -> np.ndarray:
    """Distancia euclídea de cada fila de ``consulta`` a la fila más cercana de ``banco``.

    En lenguaje llano: para no crear una matriz enorme de distancias, las consultas van por
    lotes de ``lote`` filas. Las distancias al cuadrado se calculan con
    ‖a − b‖² = ‖a‖² + ‖b‖² − 2·a·b (un producto de matrices); por redondeo pueden salir
    ligeramente negativas, así que se recortan a 0 antes de la raíz.
    """
    consulta = np.asarray(consulta, dtype=np.float32)
    banco = np.asarray(banco, dtype=np.float32)
    normas_banco = _cuadrados(banco)
    salida = np.empty(len(consulta), dtype=np.float32)
    for inicio in range(0, len(consulta), lote):
        trozo = consulta[inicio : inicio + lote]
        cuadrados = _cuadrados(trozo)[:, None] + normas_banco[None, :] - 2.0 * (trozo @ banco.T)
        salida[inicio : inicio + lote] = np.sqrt(np.maximum(cuadrados.min(axis=1), 0.0))
    return salida


def construir_banco(mapas: np.ndarray, lechugas: Sequence[str],
                    opciones: OpcionesPatchCore) -> BancoMemoria:  # fmt: skip
    """El banco de memoria de unas fotos sanas: todos sus parches, reducidos con el coreset.

    ``mapas`` es (fotos, alto, ancho, dim): las características de parche de cada foto.
    ``lechugas`` son las lechugas de esas fotos (para dejar constancia; no se usan al calcular).
    Error (``ValueError``) si no hay ninguna foto.
    """
    mapas = np.asarray(mapas, dtype=np.float32)
    if mapas.ndim != 4 or len(mapas) == 0:
        raise ValueError("no se puede construir un banco de memoria sin ninguna foto")
    parches = mapas.reshape(-1, mapas.shape[-1])
    elegidos = coreset_kcenter(parches, opciones.proporcion, opciones.dim_proyeccion,
                               opciones.semilla)  # fmt: skip
    return BancoMemoria(np.ascontiguousarray(parches[elegidos]), len(parches),
                        tuple(sorted(set(lechugas))), len(mapas))  # fmt: skip


def puntuar(banco: BancoMemoria, mapas: np.ndarray, lote: int = 4096
            ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Puntuación de cada foto y de cada uno de sus parches frente al banco.

    En lenguaje llano: la puntuación de un parche es su distancia al parche más cercano del banco
    (cuanto más alta, más raro); la de la foto, el máximo de sus parches. Devuelve
    ``(puntuaciones de foto (n,), mapas de parche (n, alto, ancho))``.
    """
    mapas = np.asarray(mapas, dtype=np.float32)
    n, alto, ancho, dim = mapas.shape
    if dim != banco.dim:
        raise ValueError(f"los parches tienen dimensión {dim} y el banco {banco.dim}")
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros((0, alto, ancho), dtype=np.float32)
    parches = distancias_vecino(mapas.reshape(-1, dim), banco.parches, lote)
    por_parche = parches.reshape(n, alto, ancho)
    return por_parche.reshape(n, -1).max(axis=1), por_parche
