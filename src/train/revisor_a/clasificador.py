"""El clasificador del revisor A: uno por grupo, encima de los vectores del extractor congelado.

Qué hace, en lenguaje llano, dentro de UN pliegue (solo con su train):

1. **Sobremuestreo**, como en la v2-04: cada recorte propio entra 5 veces (``indices_por_epoca``,
   el mismo código). En la regresión logística, repetir una fila 5 veces es lo mismo que darle
   peso 5 en la pérdida; el ``StandardScaler`` también la cuenta 5 veces (igual que con pesos de
   muestra); y en el kNN, que no admite pesos de muestra, la repetición le da 5 votos. Un solo
   mecanismo, el de exp008, vale para los dos clasificadores.
2. **Pesos de clase**, como en la v2-04: con la misma función (``pesos_por_clase``, ``inv_raiz``
   por defecto) y contados DESPUÉS del sobremuestreo (en la v2-04 se cuentan sobre
   ``objetivos["train"][indices]``, para no compensar dos veces la fuente propia). Se pasan a la
   logística como ``class_weight`` en un diccionario. ``balanced`` (el de scikit-learn) es una
   opción del YAML; el kNN no usa pesos de clase.
3. Para cada grupo, **solo las filas visibles** (NO_VISIBLE fuera: no es una clase, es la falta de
   etiqueta), **estandarización** ajustada con esas filas y el clasificador (logística o kNN con
   distancia coseno).

Una clase sin ejemplos en el train del pliegue no se puede aprender: su probabilidad es 0 y se
avisa con el mismo texto que en la v2-04. Con una sola clase presente, el "clasificador" la dice
siempre (y se avisa).

La salida de ``predecir_grupos`` tiene el formato de ``src.train.etapa2.modelo.predecir``: así el
pipeline de la v2-03 (``procesar_toma``) lo usa sin cambios.
"""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from src.data.schema import GROUPS
from src.train.etapa2.datos import codificar, indices_por_epoca
from src.train.etapa2.metricas import clases_mayoritarias
from src.train.etapa2.perdida import pesos_por_clase
from src.train.revisor_a.config import OpcionesClasificador


def pesos_de_clase(cuentas: Sequence[int], modo: str) -> list[float]:
    """Peso de cada clase de un grupo a partir de cuántas muestras tiene (ya sobremuestreadas).

    En lenguaje llano: ``ninguno``, ``inv_raiz`` e ``inverso`` son exactamente los de la v2-04
    (``pesos_por_clase``: 1, 1/√n o 1/n, reescalados para que el peso medio por muestra sea 1).
    ``balanced`` es la fórmula de scikit-learn, total / (clases presentes × n de la clase), que
    resulta ser ``inverso`` con ese mismo reescalado. Una clase sin muestras pesa 0.
    """
    cuentas = [int(n) for n in cuentas]
    if modo != "balanced":
        return pesos_por_clase(cuentas, modo)
    presentes = sum(n > 0 for n in cuentas)
    total = sum(cuentas)
    return [total / (presentes * n) if n > 0 else 0.0 for n in cuentas]


@dataclass
class ClasificadorGrupo:
    """El clasificador ya ajustado de un grupo.

    ``estimador`` es el de scikit-learn (``None`` si solo había una clase: entonces ``constante``
    es su índice). ``escalador`` es el ``StandardScaler`` ajustado con el train (``None`` sin
    estandarizar).
    """

    grupo: str
    escalador: StandardScaler | None
    estimador: object | None
    constante: int | None = None

    def probabilidades(self, x: np.ndarray) -> np.ndarray:
        """Matriz (filas, clases del grupo en el orden de ``schema.py``) que suma 1 por fila.

        En lenguaje llano: se aplica la estandarización del train (sin reajustarla) y el
        clasificador; sus columnas son solo las clases que vio, así que se colocan en su sitio y
        las clases que no vio quedan a 0.
        """
        x = np.asarray(x, dtype=np.float64)
        salida = np.zeros((len(x), len(GROUPS[self.grupo])))
        if self.constante is not None:
            salida[:, self.constante] = 1.0
            return salida
        if self.escalador is not None:
            x = self.escalador.transform(x)
        salida[:, self.estimador.classes_] = self.estimador.predict_proba(x)
        return salida


def _crear_estimador(opciones: OpcionesClasificador, presentes: np.ndarray, pesos: Sequence[float]):
    """La logística (con los pesos de las clases presentes) o el kNN coseno, sin ajustar."""
    if opciones.tipo == "knn":
        return KNeighborsClassifier(
            n_neighbors=opciones.k_vecinos, metric="cosine", algorithm="brute",
            weights="distance" if opciones.pesos_knn == "distancia" else "uniform",
        )  # fmt: skip
    return LogisticRegression(
        C=opciones.C, max_iter=opciones.max_iter, random_state=opciones.semilla,
        class_weight={int(c): float(pesos[c]) for c in presentes},
    )  # fmt: skip


def ajustar_grupo(x: np.ndarray, y: np.ndarray, pesos: Sequence[float],
                  opciones: OpcionesClasificador, grupo: str
                  ) -> tuple[ClasificadorGrupo, list[str]]:  # fmt: skip
    """Ajusta el clasificador de ``grupo`` con las filas visibles de ``x`` e ``y``.

    En lenguaje llano: ``y`` tiene el índice de la etiqueta de cada fila (−1 = NO_VISIBLE, como
    en ``codificar``). Se quedan solo las visibles; con ellas se ajusta la estandarización y
    después el clasificador. ``pesos`` es el peso de cada clase del grupo (``pesos_de_clase``).
    Devuelve ``(clasificador, avisos)``.

    Error (``ValueError``): el grupo no tiene ninguna fila visible (no hay nada que aprender).
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y)
    visibles = y >= 0
    if not visibles.any():
        raise ValueError(f"el grupo {grupo} no tiene ninguna muestra visible en el train del "
                         "pliegue: no se puede ajustar su clasificador")  # fmt: skip
    x, y = x[visibles], y[visibles]
    presentes = np.unique(y)
    if len(presentes) == 1:
        etiqueta = GROUPS[grupo][int(presentes[0])]
        aviso = (f"{grupo}: solo hay una clase en train ({etiqueta}): se predice siempre esa")
        return ClasificadorGrupo(grupo, None, None, int(presentes[0])), [aviso]
    escalador = StandardScaler().fit(x) if opciones.estandarizar else None
    if escalador is not None:
        x = escalador.transform(x)
    estimador = _crear_estimador(opciones, presentes, pesos)
    if opciones.tipo == "knn":
        estimador.set_params(n_neighbors=min(opciones.k_vecinos, len(y)))
    avisos = []
    with warnings.catch_warnings(record=True) as capturados:
        warnings.simplefilter("always", ConvergenceWarning)
        estimador.fit(x, y)
    if any(issubclass(w.category, ConvergenceWarning) for w in capturados):
        avisos.append(f"{grupo}: la regresión logística no convergió en {opciones.max_iter} "
                      "iteraciones (sube clasificador.logistica.max_iter)")  # fmt: skip
    return ClasificadorGrupo(grupo, escalador, estimador), avisos


def ajustar_pliegue(x: np.ndarray, train: pd.DataFrame, opciones: OpcionesClasificador, *,
                    fuente: str, factor: int, grupos: Sequence[str] = tuple(GROUPS)
                    ) -> tuple[dict[str, ClasificadorGrupo], dict]:  # fmt: skip
    """Ajusta los clasificadores de un pliegue con su train. Devuelve ``(modelos, resumen)``.

    En lenguaje llano: ``x`` tiene el vector de cada fila de ``train`` (en el mismo orden). Se
    repiten las filas propias ``factor`` veces (``indices_por_epoca``, que además comprueba que
    todas las filas sean de train), se cuentan las clases con esas repeticiones y se calculan los
    pesos, y se ajusta cada grupo con ``ajustar_grupo``. ``resumen`` (para ``datos`` en el
    ``resumen.json`` del pliegue) tiene las mismas claves que el ``datos.json`` de la v2-04 que
    se comparan: ``pesos_clase``, ``clases_sin_muestras_train``, ``clases_mayoritarias``,
    ``muestras_por_ajuste`` (= ``muestras_por_epoca``) y ``avisos``.
    """
    x = np.asarray(x, dtype=np.float64)
    if len(x) != len(train):
        raise ValueError(f"hay {len(x)} vectores y {len(train)} filas de train: deben coincidir")
    indices = indices_por_epoca(train, fuente, factor)
    objetivos = codificar(train)
    vistos, x_vistos = objetivos[indices], x[indices]

    modelos, pesos, sin_muestras, visibles, avisos_grupo = {}, {}, {}, {}, []
    for grupo in grupos:
        j = list(GROUPS).index(grupo)
        etiquetas = GROUPS[grupo]
        columna = vistos[:, j]
        cuentas = np.bincount(columna[columna >= 0], minlength=len(etiquetas)).tolist()
        pesos_grupo = pesos_de_clase(cuentas, opciones.pesos_clase)
        pesos[grupo] = dict(zip(etiquetas, pesos_grupo, strict=True))
        sin_muestras[grupo] = [e for e, n in zip(etiquetas, cuentas, strict=True) if n == 0]
        visibles[grupo] = int((columna >= 0).sum())
        modelos[grupo], avisos = ajustar_grupo(x_vistos, columna, pesos_grupo, opciones, grupo)
        avisos_grupo += avisos

    avisos = []
    ausentes = [f"{g} ({', '.join(e)})" for g, e in sin_muestras.items() if e]
    if ausentes:
        avisos.append("clases sin muestras en train (peso 0: el modelo no puede aprenderlas): "
                      + "; ".join(ausentes))  # fmt: skip
    if factor > 1 and not (train["fuente"] == fuente).any():
        avisos.append(f"sobremuestreo_propio = {factor} pero no hay recortes de '{fuente}' en "
                      "train")  # fmt: skip
    if opciones.tipo == "knn" and opciones.pesos_clase != "ninguno":
        avisos.append("el kNN no usa pesos de clase: pesos_clase solo se aplica a la logística")
    resumen = {
        "muestras_train": len(train),
        "sobremuestreo_propio": factor,
        "muestras_por_ajuste": len(indices),
        "muestras_visibles_por_grupo": visibles,
        "pesos_clase": pesos,
        "clases_sin_muestras_train": sin_muestras,
        "clases_mayoritarias": clases_mayoritarias(objetivos),
        "avisos": avisos + avisos_grupo,
    }
    return modelos, resumen


def probabilidades_grupos(modelos: dict[str, ClasificadorGrupo], x: np.ndarray
                          ) -> dict[str, np.ndarray]:  # fmt: skip
    """``{grupo: matriz (filas, clases)}`` con las probabilidades de cada grupo."""
    return {grupo: modelo.probabilidades(x) for grupo, modelo in modelos.items()}


def predecir_grupos(modelos: dict[str, ClasificadorGrupo], x: np.ndarray) -> list[dict]:
    """Etiqueta y probabilidades de cada grupo para cada vector, con el formato de la etapa 2.

    Devuelve, en el orden de ``x``, ``{grupo: {"etiqueta": str, "probabilidades": {etiqueta:
    float}}}``. Como en ``src.train.etapa2.modelo.predecir``, nunca devuelve NO_VISIBLE: qué
    grupos ve cada vista lo decide el pipeline (matriz de visibilidad).
    """
    por_grupo = probabilidades_grupos(modelos, x)
    salida = []
    for i in range(len(x)):
        fila = {}
        for grupo, matriz in por_grupo.items():
            etiquetas = GROUPS[grupo]
            valores = [float(v) for v in matriz[i]]
            fila[grupo] = {
                "etiqueta": etiquetas[int(np.argmax(valores))],
                "probabilidades": dict(zip(etiquetas, valores, strict=True)),
            }
        salida.append(fila)
    return salida


def predecir_indices(modelos: dict[str, ClasificadorGrupo], x: np.ndarray) -> np.ndarray:
    """Matriz (filas, 6) con el índice de la etiqueta más probable de cada grupo.

    Es la forma que espera ``evaluar_conjunto`` (las métricas de test de la v2-02/v2-04).
    """
    por_grupo = probabilidades_grupos(modelos, x)
    salida = np.full((len(x), len(GROUPS)), -1, dtype=np.int64)
    for j, grupo in enumerate(GROUPS):
        if grupo in por_grupo:
            salida[:, j] = por_grupo[grupo].argmax(axis=1)
    return salida
