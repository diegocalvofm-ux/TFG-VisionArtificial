"""Unión de los pliegues de la validación cruzada y sus métricas (sin torch).

Qué hace, en lenguaje llano: cada pliegue guardó las predicciones de SUS lechugas de prueba
(``predicciones_foto.csv`` y ``predicciones_toma.csv``, con las columnas del pipeline de la v2-03
más ``pliegue``). Aquí se juntan, comprobando que cada lechuga sale una sola vez y la predijo el
modelo que no la vio, y se calculan con las funciones de la v2-03 (``metricas_grupos`` y
``metricas_global``):

- métricas por grupo (por foto y por toma) y la matriz de la salida global por toma, sobre todas
  las lechugas, por sesión (``tanda1`` = las 42 tomas de exp005) y por variedad;
- cuántas tomas rebajan la gravedad (p. ej. NON-CONFORMING predicha como REVIEW) y cuántas la
  suben;
- un resumen por lechuga;
- ``daño_bio`` en yssp/phs test: el de cada pliegue, su media y su desviación.
"""

import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from src.data.schema import GLOBAL_LEVELS, GROUPS
from src.eval.salidas import formato
from src.pipeline.metricas_lechuga import metricas_global, metricas_grupos

ARCHIVO_FOTO = "predicciones_foto.csv"
ARCHIVO_TOMA = "predicciones_toma.csv"


def _leer_csv(ruta: Path) -> pd.DataFrame:
    return pd.read_csv(ruta, dtype=str, keep_default_na=False, encoding="utf-8")


def juntar_pliegues(estado: Path, folds: Mapping, *, parcial: bool = False
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Junta las predicciones de todos los pliegues: ``(fotos, tomas)``.

    En lenguaje llano: lee los dos CSV de ``<estado>/pliegue_<k>/`` en el orden de los pliegues.
    Cada lechuga de un CSV tiene que estar en la prueba de ESE pliegue (si no, la predijo un
    modelo que la vio en train); ninguna toma puede salir dos veces; y, salvo con ``parcial``
    (el smoke, o una ejecución sin terminar), cada lechuga de prueba tiene que tener sus tomas.

    Errores (``ValueError``) que nombran el pliegue o la lechuga.
    """
    fotos, tomas = [], []
    for pliegue in folds["pliegues"]:
        numero = pliegue["pliegue"]
        carpeta = Path(estado) / f"pliegue_{numero}"
        rutas = (carpeta / ARCHIVO_FOTO, carpeta / ARCHIVO_TOMA)
        if not all(r.is_file() for r in rutas):
            if parcial:
                continue
            raise ValueError(f"Faltan las predicciones del pliegue {numero} ({carpeta.name}/)")
        de_fotos, de_tomas = (_leer_csv(r) for r in rutas)
        for tabla in (de_fotos, de_tomas):
            ajenas = sorted(set(tabla["lechuga_id"]) - set(pliegue["prueba"]))
            if ajenas:
                raise ValueError(f"El pliegue {numero} tiene predicciones de {', '.join(ajenas)}, "
                                 "que no están en su prueba (las vio en train)")  # fmt: skip
        sin_tomas = sorted(set(pliegue["prueba"]) - set(de_tomas["lechuga_id"]))
        if sin_tomas and not parcial:
            raise ValueError(f"El pliegue {numero} no tiene predicciones de su lechuga de prueba "
                             f"{', '.join(sin_tomas)}")  # fmt: skip
        fotos.append(de_fotos)
        tomas.append(de_tomas)
    if not tomas:
        raise ValueError("Ningún pliegue tiene predicciones todavía")
    fotos, tomas = pd.concat(fotos, ignore_index=True), pd.concat(tomas, ignore_index=True)
    repetidas = tomas[tomas.duplicated(["lechuga_id", "estado"], keep=False)]
    if not repetidas.empty:
        nombres = sorted({f"{r.lechuga_id} estado {r.estado}" for r in repetidas.itertuples()})
        raise ValueError(f"Tomas repetidas en las predicciones: {', '.join(nombres)}")
    if fotos["image_id"].duplicated().any():
        raise ValueError("Fotos repetidas en las predicciones: "
                         + ", ".join(sorted(set(fotos.loc[fotos["image_id"].duplicated(),
                                                          "image_id"]))))  # fmt: skip
    return fotos, tomas


# --- Piezas ---------------------------------------------------------------------------------


def errores_gravedad(referencia: Sequence[str], prediccion: Sequence[str]) -> dict:
    """Aciertos y errores de la salida global según su sentido.

    En lenguaje llano: con el orden ACCEPT < REVIEW < NON-CONFORMING, un error "rebaja" la
    gravedad si la predicción es menos grave que la referencia (lo más peligroso: una lechuga
    mala que pasa) y la "sube" si es más grave. Devuelve ``{n, aciertos, rebajan, suben}``.
    """
    posicion = {nivel: i for i, nivel in enumerate(GLOBAL_LEVELS)}
    pares = [(posicion[r], posicion[p]) for r, p in zip(referencia, prediccion, strict=True)]
    return {
        "n": len(pares),
        "aciertos": sum(r == p for r, p in pares),
        "rebajan": sum(p < r for r, p in pares),
        "suben": sum(p > r for r, p in pares),
    }


def _con_referencia(tomas: pd.DataFrame) -> pd.DataFrame:
    """Tomas con salida global de referencia (todas sus fotos tenían referencia)."""
    return tomas[tomas["salida_global_ref"] != ""]


def resumen_por_lechuga(tomas: pd.DataFrame) -> dict[str, dict]:
    """Por lechuga: su pliegue, cuántas tomas, aciertos de la salida global, rebajas y subidas."""
    resultado = {}
    for lechuga in sorted(set(tomas["lechuga_id"])):
        suyas = tomas[tomas["lechuga_id"] == lechuga]
        medidas = _con_referencia(suyas)
        gravedad = errores_gravedad(list(medidas["salida_global_ref"]),
                                    list(medidas["salida_global"]))  # fmt: skip
        resultado[lechuga] = {
            "pliegue": int(suyas["pliegue"].iloc[0]),
            "tomas": len(suyas),
            "aciertos": gravedad["aciertos"],
            "rebajan": gravedad["rebajan"],
            "suben": gravedad["suben"],
        }
    return resultado


def resumen_daño_bio(resumenes: Mapping) -> dict:
    """``daño_bio`` en yssp/phs test: la exactitud equilibrada de cada pliegue, media y desviación.

    En lenguaje llano: test es el mismo en todos los pliegues (las públicas no cambian de
    partición), así que lo que varía es el modelo. La desviación es la muestral (con n - 1);
    ``None`` con menos de dos pliegues medidos. ``resumenes`` es ``{pliegue: resumen.json}``.
    """
    por_pliegue = {}
    for numero, resumen in sorted(resumenes.items(), key=lambda par: int(par[0])):
        test = (resumen or {}).get("test")
        valor = None
        if test is not None:
            valor = test["grupos"]["daño_bio"]["modelo"].get("exactitud_equilibrada")
        por_pliegue[str(numero)] = valor
    valores = [v for v in por_pliegue.values() if v is not None]
    return {
        "por_pliegue": por_pliegue,
        "media": statistics.fmean(valores) if valores else None,
        "desviacion": statistics.stdev(valores) if len(valores) > 1 else None,
    }


def _metricas(fotos: pd.DataFrame, tomas: pd.DataFrame) -> dict:
    """Las métricas de la v2-03 sobre un subconjunto de fotos y tomas."""

    def filas(tabla: pd.DataFrame) -> tuple[list[dict], list[dict]]:
        registros = tabla.to_dict("records")
        return ([{g: r[f"{g}_ref"] for g in GROUPS} for r in registros],
                [{g: r[g] for g in GROUPS} for r in registros])  # fmt: skip

    con_ref = _con_referencia(tomas)
    referencia, prediccion = list(con_ref["salida_global_ref"]), list(con_ref["salida_global"])
    return {
        "lechugas": sorted(set(tomas["lechuga_id"])),
        "tomas": len(tomas),
        "fotos": len(fotos),
        "por_foto": metricas_grupos(*filas(fotos)),
        "por_toma": metricas_grupos(*filas(tomas)),
        "salida_global_toma": metricas_global(referencia, prediccion),
        "gravedad": errores_gravedad(referencia, prediccion),
    }


def _sesion_por_toma(fotos: pd.DataFrame, metadata: pd.DataFrame) -> dict[tuple[str, str], str]:
    """La sesión de cada toma, según las fotos que tiene en ``metadata.csv``."""
    sesion = dict(zip(metadata["image_id"], metadata["sesion"], strict=True))
    por_toma: dict[tuple[str, str], set] = {}
    for fila in fotos.itertuples():
        por_toma.setdefault((fila.lechuga_id, fila.estado), set()).add(sesion.get(fila.image_id))
    resultado = {}
    for (lechuga, estado), sesiones in por_toma.items():
        if len(sesiones) != 1 or None in sesiones:
            raise ValueError(f"La toma {lechuga} estado {estado} tiene fotos de varias sesiones "
                             f"o sin fila en metadata: {sorted(map(str, sesiones))}")  # fmt: skip
        resultado[(lechuga, estado)] = next(iter(sesiones))
    return resultado


def calcular_resumen_cv(fotos: pd.DataFrame, tomas: pd.DataFrame, metadata: pd.DataFrame,
                        folds: Mapping, resumenes: Mapping) -> dict:  # fmt: skip
    """El resumen de la CV: métricas de todas las lechugas, por sesión y por variedad, y el resto.

    Devuelve ``{pliegues, todas, sesiones: {sesión: ...}, variedades: {variedad: ...},
    por_lechuga, daño_bio_test}``. Cada subconjunto lleva ``lechugas``, ``tomas``, ``fotos``,
    ``por_foto``, ``por_toma``, ``salida_global_toma`` (matriz 3x3) y ``gravedad``. El orden de
    las filas no se toca (el de los pliegues).
    """
    sesiones = _sesion_por_toma(fotos, metadata)
    sesion_toma = [sesiones[(r.lechuga_id, r.estado)] for r in tomas.itertuples()]
    sesion_foto = [sesiones[(r.lechuga_id, r.estado)] for r in fotos.itertuples()]
    variedad = folds["variedad_por_lechuga"]

    def subconjunto(mascara_fotos, mascara_tomas) -> dict:
        return _metricas(fotos[mascara_fotos], tomas[mascara_tomas])

    return {
        "pliegues": folds["pliegues"],
        "todas": _metricas(fotos, tomas),
        "sesiones": {
            s: subconjunto([x == s for x in sesion_foto], [x == s for x in sesion_toma])
            for s in sorted(set(sesion_toma))
        },
        "variedades": {
            v: subconjunto(fotos["lechuga_id"].map(variedad) == v,
                           tomas["lechuga_id"].map(variedad) == v)  # fmt: skip
            for v in sorted(set(variedad.values()))
        },
        "por_lechuga": resumen_por_lechuga(tomas),
        "daño_bio_test": resumen_daño_bio(resumenes),
    }


# --- tabla_cv.md ---------------------------------------------------------------------------


def _fila_subconjunto(nombre: str, datos: Mapping) -> str:
    glob, grav = datos["salida_global_toma"], datos["gravedad"]
    return (f"| {nombre} | {len(datos['lechugas'])} | {datos['tomas']} | "
            f"{formato(glob['exactitud_equilibrada'])} | {grav['aciertos']} | {grav['rebajan']} | "
            f"{grav['suben']} |")  # fmt: skip


def generar_tabla_cv_md(resumen: Mapping) -> str:
    """Tabla de resultados de la CV en Markdown, lista para la memoria (coma decimal).

    Junto a cada número va con cuántas lechugas y tomas se calculó: con pocas, dice poco.
    """
    subconjuntos = {"todas": resumen["todas"], **resumen["sesiones"], **resumen["variedades"]}
    lineas = [
        "# Validación cruzada por lechuga",
        "",
        "Cada lechuga la predice el modelo del pliegue que la dejó fuera.",
        "",
        "## Salida global por toma",
        "",
        "Rebajan = la predicción es menos grave que la referencia; suben = más grave.",
        "",
        "| Subconjunto | Lechugas | Tomas | Exactitud equilibrada | Aciertos | Rebajan | Suben |",
        "|---|---|---|---|---|---|---|",
        *(_fila_subconjunto(n, d) for n, d in subconjuntos.items()),
        "",
    ]
    for nombre, datos in subconjuntos.items():
        glob = datos["salida_global_toma"]
        lineas += [
            f"## {nombre}: exactitud equilibrada por grupo",
            "",
            "| Grupo | Por foto | n | Por toma | n |",
            "|---|---|---|---|---|",
        ]
        for grupo in GROUPS:
            foto, toma = datos["por_foto"][grupo], datos["por_toma"][grupo]
            lineas.append(f"| {grupo} | {formato(foto['exactitud_equilibrada'])} | {foto['n']} | "
                          f"{formato(toma['exactitud_equilibrada'])} | {toma['n']} |")  # fmt: skip
        lineas += ["", "| Referencia \\ Predicción | " + " | ".join(glob["etiquetas"]) + " |",
                   "|---|" + "---|" * len(glob["etiquetas"])]  # fmt: skip
        for etiqueta, fila in zip(glob["etiquetas"], glob["matriz"], strict=True):
            lineas.append(f"| {etiqueta} | " + " | ".join(str(v) for v in fila) + " |")
        lineas.append("")
    lineas += [
        "## Por lechuga",
        "",
        "| Lechuga | Pliegue | Tomas | Aciertos | Rebajan | Suben |",
        "|---|---|---|---|---|---|",
        *(f"| {lechuga} | {d['pliegue']} | {d['tomas']} | {d['aciertos']} | {d['rebajan']} | "
          f"{d['suben']} |" for lechuga, d in resumen["por_lechuga"].items()),
        "",
    ]  # fmt: skip
    bio = resumen["daño_bio_test"]
    por_pliegue = ", ".join(f"pliegue {k}: {formato(v)}" for k, v in bio["por_pliegue"].items())
    lineas += [
        "## daño_bio en yssp/phs test",
        "",
        f"Media de los pliegues: {formato(bio['media'])} (desviación {formato(bio['desviacion'])};"
        f" {por_pliegue}).",
        "",
    ]
    return "\n".join(lineas)
