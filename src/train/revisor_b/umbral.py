"""El umbral de anomalía de un banco, sin usar ninguna foto de prueba.

Qué hace, en lenguaje llano: PatchCore da una puntuación, no un sí o un no. Para decidir a partir
de qué puntuación una foto es "anómala" hace falta saber cuánto puntúa una foto sana que el banco
NO ha visto. Si se puntuasen las sanas del propio banco, saldrían casi 0 (cada parche se encuentra
a sí mismo). Por eso, dentro del train de cada pliegue y tipo de lechuga:

1. se deja fuera una lechuga cada vez;
2. se construye el banco con las sanas de las demás;
3. se puntúan las sanas de la que quedó fuera (una lechuga nueva y sana, como lo será una de
   prueba);
4. con todas esas puntuaciones, el umbral es su percentil ``percentil`` (95 por defecto: el 5 %
   de las sanas no vistas superaría el umbral).

Las lechugas de prueba del pliegue no entran en ningún paso: este módulo solo recibe las sanas del
train (``cv.py`` lo comprueba).

Si en un tipo solo hay una lechuga sana, no se puede dejar fuera una lechuga y que quede banco. En
ese caso se avisa y se deja fuera una *toma* (un estado) cada vez dentro de esa lechuga: es lo más
parecido a una lechuga nueva que hay. Si además solo tiene una toma, se para con un error: no hay
forma honesta de fijar el umbral.
"""

from collections.abc import Callable, Sequence

import numpy as np

from src.train.revisor_b.patchcore import BancoMemoria, OpcionesPatchCore, construir_banco, puntuar


def umbral_dejando_una_fuera(mapas: np.ndarray, lechugas: Sequence[str], estados: Sequence[str],
                             opciones: OpcionesPatchCore, percentil: float, *,
                             construir: Callable[..., BancoMemoria] = construir_banco,
                             contexto: str = "") -> dict:  # fmt: skip
    """Umbral = percentil de las puntuaciones de las sanas dejando una lechuga fuera cada vez.

    ``mapas`` (fotos, alto, ancho, dim) son las sanas del train de un pliegue y tipo; ``lechugas``
    y ``estados``, los de cada foto. ``construir`` se puede sustituir al probar. ``contexto`` (p.
    ej. "pliegue 2, batavia") va en los avisos y errores.

    Devuelve ``{umbral, percentil, modo ("lechuga" o "toma"), lechugas, n_puntuaciones,
    puntuaciones: {lo que se dejó fuera: [puntuaciones]}, avisos}``.
    Errores (``ValueError``): longitudes que no casan, ninguna foto, o una sola lechuga con una
    sola toma.
    """
    mapas = np.asarray(mapas, dtype=np.float32)
    lechugas, estados = list(lechugas), list(estados)
    if not len(mapas) == len(lechugas) == len(estados):
        raise ValueError(f"hay {len(mapas)} fotos, {len(lechugas)} lechugas y {len(estados)} "
                         "estados: deben coincidir (una lechuga y un estado por foto)")  # fmt: skip
    unicas = sorted(set(lechugas))
    if not unicas:
        raise ValueError(f"{contexto}: no hay ninguna foto sana en train: no se puede construir el "
                         "banco ni fijar el umbral")  # fmt: skip
    avisos = []
    lechugas_np, estados_np = np.array(lechugas), np.array(estados)
    if len(unicas) >= 2:
        modo = "lechuga"
        grupos = [(lechuga, lechugas_np == lechuga) for lechuga in unicas]
    else:
        tomas = sorted(set(estados))
        if len(tomas) < 2:
            raise ValueError(f"{contexto}: una sola lechuga sana y una sola toma en train: no se "
                             "puede puntuar ninguna foto sana que el banco no haya visto, así que "
                             "no hay umbral")  # fmt: skip
        modo = "toma"
        avisos.append(f"{contexto}: una sola lechuga sana en train ({unicas[0]}); el umbral se "
                      "fija dejando fuera una toma cada vez dentro de ella (más optimista que "
                      "dejar fuera una lechuga)")  # fmt: skip
        grupos = [(f"{unicas[0]} estado {estado}", estados_np == estado) for estado in tomas]

    puntuaciones: dict[str, list[float]] = {}
    for nombre, fuera in grupos:
        banco = construir(mapas[~fuera], list(lechugas_np[~fuera]), opciones)
        valores, _ = puntuar(banco, mapas[fuera], opciones.lote)
        puntuaciones[nombre] = [float(v) for v in valores]
    todas = [v for lista in puntuaciones.values() for v in lista]
    return {
        "umbral": float(np.percentile(todas, percentil)),
        "percentil": percentil,
        "modo": modo,
        "lechugas": unicas,
        "n_puntuaciones": len(todas),
        "puntuaciones": puntuaciones,
        "avisos": avisos,
    }
