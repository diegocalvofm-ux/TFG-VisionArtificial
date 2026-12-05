"""Métricas del revisor B: detección de defectos de aspecto y efecto de la regla sobre exp008.

Sin torch. Qué se mide, en lenguaje llano:

- **Detección**: ¿marca como anómalas las fotos o tomas con algún defecto de aspecto? Con la
  puntuación (sin umbral) se calcula el AUROC: la probabilidad de que una con defecto puntúe más
  que una sana elegidas al azar (0,5 = azar, 1 = perfecto). Con el umbral, la matriz 2 x 2,
  la sensibilidad (defectuosas marcadas) y la especificidad (sanas sin marcar).
- **Techo de la regla**: la regla solo cambia tomas que exp008 dio por ACCEPT. Entre ellas, las que
  la referencia dice REVIEW o NON-CONFORMING son las rebajas que la regla puede arreglar; las que
  son ACCEPT de verdad son las que puede estropear.
"""

from collections.abc import Mapping, Sequence

import pandas as pd

from src.data.schema import GLOBAL_LEVELS
from src.eval.salidas import formato
from src.train.etapa2.cv_metricas import _fila_subconjunto
from src.train.revisor_b.datos import DEFECTOS

ACEPTAR = GLOBAL_LEVELS[0]
NOTA_FOTO = ("daño_fisico por foto no es fiable: «Solo en alguna vista» se leyó como visible, así "
             "que una foto puede llevar BRUISE_CRUSH o TORN_LEAF en la referencia aunque el daño "
             "no se vea en ella. Por eso la métrica principal es por toma.")  # fmt: skip


def auroc(etiquetas: Sequence, puntuaciones: Sequence[float]) -> float | None:
    """Área bajo la curva ROC por comparación de parejas (estadístico de Mann-Whitney).

    En lenguaje llano: se comparan todas las parejas (positivo, negativo); cada pareja en la que
    el positivo puntúa más cuenta 1, cada empate 0,5. El AUROC es la media. ``None`` si no hay
    positivos o no hay negativos (no se define). Con unas pocas centenas de muestras, comparar
    todas las parejas es rápido y fácil de comprobar a mano.
    """
    positivos = [float(p) for e, p in zip(etiquetas, puntuaciones, strict=True) if bool(e)]
    negativos = [float(p) for e, p in zip(etiquetas, puntuaciones, strict=True) if not bool(e)]
    if not positivos or not negativos:
        return None
    total = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positivos for n in negativos)
    return total / (len(positivos) * len(negativos))


def _cociente(a: int, b: int) -> float | None:
    return None if b == 0 else a / b


def deteccion(etiquetas: Sequence, puntuaciones: Sequence[float], anomalas: Sequence) -> dict:
    """AUROC, matriz 2 x 2, sensibilidad y especificidad de unas muestras.

    ``etiquetas``: 1 si la referencia tiene algún defecto de aspecto; ``puntuaciones``: la
    puntuación (para el AUROC); ``anomalas``: 1 si supera el umbral.
    """
    pares = [(bool(e), bool(a)) for e, a in zip(etiquetas, anomalas, strict=True)]
    matriz = {
        "vp": sum(e and a for e, a in pares),
        "fn": sum(e and not a for e, a in pares),
        "fp": sum(not e and a for e, a in pares),
        "vn": sum(not e and not a for e, a in pares),
    }
    return {
        "n": len(pares),
        "positivos": matriz["vp"] + matriz["fn"],
        "negativos": matriz["fp"] + matriz["vn"],
        "auroc": auroc(etiquetas, puntuaciones),
        "matriz": matriz,
        "sensibilidad": _cociente(matriz["vp"], matriz["vp"] + matriz["fn"]),
        "especificidad": _cociente(matriz["vn"], matriz["vn"] + matriz["fp"]),
    }


def _de(filas: pd.DataFrame) -> dict:
    return deteccion(list(filas["defecto_ref"].astype(int)), list(filas["normalizada"]),
                     list(filas["anomala"].astype(int)))  # fmt: skip


def evaluar_deteccion(filas: pd.DataFrame) -> dict:
    """Detección en total, por tipo de lechuga, por defecto y AUROC de cada pliegue.

    ``filas`` (fotos o tomas) lleva ``defecto_ref`` (1, 0 o vacío si no hay referencia),
    ``defectos_ref`` (nombres separados por ``;``), ``normalizada`` (puntuación / umbral),
    ``puntuacion`` (cruda), ``anomala``, ``tipo`` y ``pliegue``.

    En lenguaje llano: el total y los tipos usan la puntuación *normalizada*, porque cada pliegue
    y tipo tiene su propio umbral y las puntuaciones crudas no se pueden mezclar. Por defecto,
    los positivos con ese defecto frente a TODAS las sanas. Por pliegue, el AUROC con la
    puntuación cruda de cada tipo... y de los dos tipos juntos (mismo pliegue, distinto banco),
    así que es solo orientativo; ``auroc_medio_pliegues`` es su media.
    """
    referencia = pd.to_numeric(filas["defecto_ref"], errors="coerce")  # vacío -> NaN
    sin_referencia = int(referencia.isna().sum())
    filas = filas[referencia.notna()].copy()
    filas["defecto_ref"] = referencia[referencia.notna()].astype(int)
    filas["anomala"] = filas["anomala"].astype(float).astype(int)
    filas["normalizada"] = filas["normalizada"].astype(float)
    filas["puntuacion"] = filas["puntuacion"].astype(float)
    sanas = filas[filas["defecto_ref"] == 0]
    nombres = [set(filter(None, str(t).split(";"))) for t in filas["defectos_ref"]]
    por_defecto = {}
    for defecto in DEFECTOS:
        con = filas[[defecto in n for n in nombres]]
        if not con.empty:
            por_defecto[defecto] = _de(pd.concat([con, sanas]))
    por_pliegue = {}
    for pliegue in sorted(set(filas["pliegue"]), key=int):
        suyas = filas[filas["pliegue"] == pliegue]
        por_pliegue[str(pliegue)] = auroc(list(suyas["defecto_ref"]), list(suyas["puntuacion"]))
    medidos = [v for v in por_pliegue.values() if v is not None]
    return {
        "sin_referencia": sin_referencia,
        "total": _de(filas),
        "por_tipo": {t: _de(filas[filas["tipo"] == t]) for t in sorted(set(filas["tipo"]))},
        "por_defecto": por_defecto,
        "auroc_por_pliegue": por_pliegue,
        "auroc_medio_pliegues": sum(medidos) / len(medidos) if medidos else None,
    }


def techo_regla(tomas: pd.DataFrame) -> dict:
    """Cuántas tomas puede arreglar o estropear la regla "anómala y ACCEPT → REVIEW".

    ``tomas`` lleva ``salida_exp008``, ``salida_combinada`` y ``salida_global_ref``; solo
    cuentan las que tienen referencia. Devuelve ``tomas``, ``accept_exp008`` (las que exp008 da
    por ACCEPT), ``accept_ref_peor`` (de ellas, con referencia REVIEW o NON-CONFORMING),
    ``accept_ref_accept`` (de ellas, ACCEPT de verdad) y lo mismo para las que la regla ha
    cambiado (``cambiadas``...).
    """
    con_ref = tomas[tomas["salida_global_ref"].fillna("").astype(str) != ""]
    accept = con_ref[con_ref["salida_exp008"] == ACEPTAR]
    cambiadas = con_ref[con_ref["salida_exp008"] != con_ref["salida_combinada"]]
    return {
        "tomas": len(con_ref),
        "accept_exp008": len(accept),
        "accept_ref_peor": int((accept["salida_global_ref"] != ACEPTAR).sum()),
        "accept_ref_accept": int((accept["salida_global_ref"] == ACEPTAR).sum()),
        "cambiadas": len(cambiadas),
        "cambiadas_ref_peor": int((cambiadas["salida_global_ref"] != ACEPTAR).sum()),
        "cambiadas_ref_accept": int((cambiadas["salida_global_ref"] == ACEPTAR).sum()),
    }


# --- tabla_cv.md ---------------------------------------------------------------------------


def _fila_deteccion(nombre: str, d: Mapping) -> str:
    m = d["matriz"]
    return (f"| {nombre} | {d['n']} | {d['positivos']} | {d['negativos']} | "
            f"{formato(d['auroc'])} | {formato(d['sensibilidad'])} | "
            f"{formato(d['especificidad'])} | {m['vp']} | {m['fn']} | {m['fp']} | "
            f"{m['vn']} |")  # fmt: skip


def _tabla_deteccion(titulo: str, datos: Mapping, nota: str | None = None) -> list[str]:
    lineas = [f"## {titulo}", ""]
    if nota:
        lineas += [nota, ""]
    lineas += [
        "| Subconjunto | n | Con defecto | Sanas | AUROC | Sensibilidad | Especificidad | VP | "
        "FN | FP | VN |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        _fila_deteccion("todas", datos["total"]),
        *(_fila_deteccion(t, d) for t, d in datos["por_tipo"].items()),
        *(_fila_deteccion(f"defecto {k}", d) for k, d in datos["por_defecto"].items()),
        "",
        "AUROC con la puntuación normalizada (puntuación / umbral de su pliegue y tipo). Por "
        "defecto: las que tienen ese defecto frente a todas las sanas. AUROC por pliegue "
        "(puntuación cruda): "
        + ", ".join(f"{k}: {formato(v)}" for k, v in datos["auroc_por_pliegue"].items())
        + f"; media {formato(datos['auroc_medio_pliegues'])}.",
        "",
    ]  # fmt: skip
    return lineas


def _tabla_global(titulo: str, resumen: Mapping) -> list[str]:
    subconjuntos = {"todas": resumen["todas"], **resumen["sesiones"], **resumen["variedades"]}
    return [
        f"### {titulo}",
        "",
        "| Subconjunto | Lechugas | Tomas | Exactitud equilibrada | Aciertos | Rebajan | Suben |",
        "|---|---|---|---|---|---|---|",
        *(_fila_subconjunto(n, d) for n, d in subconjuntos.items()),
        "",
    ]


def _matriz_global(titulo: str, glob: Mapping) -> list[str]:
    lineas = [f"{titulo}:", "", "| Referencia \\ Predicción | " + " | ".join(glob["etiquetas"])
              + " |", "|---|" + "---|" * len(glob["etiquetas"])]  # fmt: skip
    for etiqueta, fila in zip(glob["etiquetas"], glob["matriz"], strict=True):
        lineas.append(f"| {etiqueta} | " + " | ".join(str(v) for v in fila) + " |")
    return [*lineas, ""]


def generar_tabla_md(resumen: Mapping) -> str:
    """``tabla_cv.md`` del revisor B, lista para la memoria (coma decimal).

    Orden: detección por toma (la métrica principal), las tomas con ROT_DECAY una a una, detección
    por foto (complemento, con su nota), la combinación con exp008 y su techo, los umbrales y los
    avisos.
    """
    extractor = resumen["extractor"]
    lineas = [
        f"# Revisor B (PatchCore): {resumen['exp_id']}",
        "",
        f"Extractor {extractor['nombre']} (`{extractor['timm']}`, {extractor['licencia']}, capas "
        f"{extractor['capas']}, {extractor['lado']} px). Coreset "
        f"{formato(resumen['patchcore']['coreset_proporcion'] * 100, 1)} %, umbral = percentil "
        f"{resumen['umbral_percentil']} dejando una lechuga fuera. Toma anómala = alguna vista "
        "C, F o G supera el umbral. Defecto de aspecto = hojas_ext, color, daño_fisico o daño_bio "
        "distinto de OK (NO_VISIBLE cuenta como OK).",
        "",
    ]
    if resumen["smoke"]:
        lineas += ["**SMOKE: no vale como resultado.**", ""]
    lineas += _tabla_deteccion("Detección por toma (métrica principal)", resumen["deteccion_toma"])
    lineas += [
        f"Tomas con defecto que solo se ve en la base (B), que el revisor B no puntúa: "
        f"{resumen['tomas_defecto_solo_base']}.",
        "",
        "## Tomas con ROT_DECAY",
        "",
        "| Lechuga | Estado | Pliegue | Normalizada máx. | Anómala | exp008 | Combinada | "
        "Referencia |",
        "|---|---|---|---|---|---|---|---|",
        *(f"| {t['lechuga_id']} | {t['estado']} | {t['pliegue']} | "
          f"{formato(t['normalizada_max'])} | {'sí' if t['anomala'] else 'no'} | "
          f"{t['salida_exp008']} | {t['salida_combinada']} | {t['salida_global_ref']} |"
          for t in resumen["rot_decay_tomas"]),
        "",
    ]  # fmt: skip
    lineas += _tabla_deteccion("Detección por foto (complemento)", resumen["deteccion_foto"],
                               f"Solo vistas C, F y G. {NOTA_FOTO}")  # fmt: skip

    combinacion = resumen["combinacion"]
    lineas += [
        "## Combinación con exp008 (salida global por toma)",
        "",
        "Regla: si la toma es anómala y exp008 dijo ACCEPT, pasa a REVIEW. Rebajan = la "
        "predicción es menos grave que la referencia; suben = más grave.",
        "",
        *_tabla_global("exp008 sin combinar", combinacion["exp008"]),
        *_tabla_global("exp008 + revisor B", combinacion["combinada"]),
        "### Techo de la regla",
        "",
        "ACCEPT de exp008 = las únicas tomas que la regla puede cambiar. Con referencia REVIEW o "
        "NON-CONFORMING: las rebajas que puede arreglar; con referencia ACCEPT: las que puede "
        "estropear.",
        "",
        "| Subconjunto | Tomas | ACCEPT exp008 | de ellas REVIEW/NC | de ellas ACCEPT | Cambiadas "
        "| Cambiadas arreglan | Cambiadas estropean |",
        "|---|---|---|---|---|---|---|---|",
        *(f"| {n} | {t['tomas']} | {t['accept_exp008']} | {t['accept_ref_peor']} | "
          f"{t['accept_ref_accept']} | {t['cambiadas']} | {t['cambiadas_ref_peor']} | "
          f"{t['cambiadas_ref_accept']} |" for n, t in combinacion["techo"].items()),
        "",
        *_matriz_global("Matriz de la salida global, exp008 sin combinar (todas)",
                        combinacion["exp008"]["todas"]["salida_global_toma"]),
        *_matriz_global("Matriz de la salida global, exp008 + revisor B (todas)",
                        combinacion["combinada"]["todas"]["salida_global_toma"]),
    ]  # fmt: skip

    lineas += [
        "## Umbrales y bancos por pliegue y tipo",
        "",
        "| Pliegue | Tipo | Lechugas sanas | Fotos sanas | Umbral | Parches | Banco (coreset) | "
        "Banco s | Umbral s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for pliegue, tipos in resumen["umbrales"].items():
        for tipo, u in tipos.items():
            lineas.append(f"| {pliegue} | {tipo} | {len(u['lechugas'])} | {u['fotos_sanas']} | "
                          f"{formato(u['umbral'])} | {u['banco']['parches_antes']} | "
                          f"{u['banco']['parches']} | {formato(u['tiempos']['banco_s'], 1)} | "
                          f"{formato(u['tiempos']['umbral_s'], 1)} |")  # fmt: skip
    lineas.append("")
    if resumen["avisos"]:
        lineas += ["## Avisos", "", *(f"- {a}" for a in resumen["avisos"]), ""]
    return "\n".join(lineas)
