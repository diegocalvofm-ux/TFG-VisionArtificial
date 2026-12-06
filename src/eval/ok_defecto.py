"""Análisis OK / defecto sin reentrenar: cuánto rinde el sistema con dos clases por grupo.

Uso::

    python -m src.eval.ok_defecto --config configs/eval/ok_defecto.yaml
        --salida runs/analisis-ok-defecto

Qué hace, en lenguaje llano: es una PROPUESTA para el tutor (la agrupación final la decide él).
Solo lee predicciones ya guardadas en runs/ (de los clasificadores y del revisor B), sin torch:

1. Agrupa cada grupo en OK (su etiqueta "sin defecto" de schema.py) o DEFECTO (cualquier otra);
   NO_VISIBLE queda fuera de la métrica de ese grupo, igual que en la métrica multiclase. Se aplica
   igual a la predicción y a la referencia.
2. Por grupo (por toma, la principal, y por foto): exactitud equilibrada binaria, sensibilidad
   (defectos detectados), especificidad (OK bien dados) y matriz 2 x 2, junto a la multiclase del
   mismo grupo. Al lado de cada exactitud equilibrada va el valor del azar: 1 / número de clases con
   soporte en la referencia (0,5 en la binaria); con una sola clase presente no aplica.
3. Salida global binaria por toma: aceptable = ACCEPT; no aceptable = REVIEW o NON-CONFORMING, y
   cuántas no aceptables salen aceptables (el error peligroso). También para exp008 + revisor B.
4. Defecto de aspecto por toma (hojas_ext, color, daño_fisico o daño_bio no OK) de todos.
5. Las tomas con ROT_DECAY, una a una.

Antes de medir comprueba que todas las ejecuciones tienen las mismas tomas y la misma referencia, y
que la exactitud multiclase recalculada coincide con la de cada ``resumen_cv.json``.
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import pandas as pd
import yaml

from src.config import load_config
from src.data.schema import GLOBAL_LEVELS, GROUPS, NO_VISIBLE, is_blank
from src.eval.config import _ruta_relativa
from src.eval.salidas import formato
from src.experimentos.privacidad import contiene_ruta_absoluta, sanear
from src.pipeline.metricas_lechuga import metricas_global, metricas_grupo
from src.train.etapa2.cv_metricas import (
    ARCHIVO_FOTO,
    ARCHIVO_TOMA,
    _leer_csv,
    _sesion_por_toma,
    calcular_resumen_cv,
)
from src.train.revisor_b.datos import ETIQUETA_OK, GRUPOS_ASPECTO, defectos_aspecto
from src.train.revisor_b.metricas import NOTA_FOTO

RAIZ = Path(__file__).resolve().parents[2]
CONFIG_POR_DEFECTO = Path("configs/eval/ok_defecto.yaml")

# Etiquetas binarias: (negativo, positivo). El positivo es siempre "lo que hay que detectar".
ETIQ_GRUPO = ("OK", "DEFECTO")
ETIQ_GLOBAL = ("ACEPTABLE", "NO_ACEPTABLE")
ETIQ_ASPECTO = ("SANA", "DEFECTO")

ACEPTAR = GLOBAL_LEVELS[0]
TOLERANCIA = 1e-9
# Cómo se escribe un subconjunto en tabla.md (en el código y en resumen.json, su nombre original).
ROTULOS = {"batavia": "mantecosa (batavia en el código)"}
NOTA_AZAR = ("La EE binaria sube casi siempre porque el azar pasa de 1/K a 0,5; para comparar, "
             "mirar la distancia al azar y, sobre todo, sensibilidad y especificidad del "
             "defecto.")  # fmt: skip
NOTA_UNA_CLASE = ("Con una sola clase presente, la EE es el acierto de esa clase; no se compara "
                  "con el azar.")  # fmt: skip
NO_APLICA = "no aplica"  # cómo se escribe en tabla.md un azar que no aplica


# --- Configuración --------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfigOkDefecto:
    """Parámetros del análisis, ya validados. Rutas relativas a la raíz del repositorio."""

    metadata: str
    clasificadores: dict[str, str]  # nombre corto -> carpeta de runs/
    revisor_b: dict[str, str]


def _ejecuciones(valor, clave: str) -> dict[str, str]:
    if not isinstance(valor, dict):
        raise ValueError(f"{clave}: debe ser un diccionario nombre corto -> carpeta")
    return {str(n): _ruta_relativa(c, f"{clave}.{n}") for n, c in valor.items()}


def cargar_config(ruta: str | Path) -> ConfigOkDefecto:
    """Lee y valida ``configs/eval/ok_defecto.yaml``.

    Errores (``ValueError``) que nombran la clave: falta o sobra una clave, una ruta es absoluta,
    un nombre corto se repite entre clasificadores y revisor B, o no hay ningún clasificador.
    """
    datos = load_config(ruta)
    esperadas = {"metadata", "clasificadores", "revisor_b"}
    faltan, sobran = esperadas - set(datos), set(datos) - esperadas
    if faltan:
        raise ValueError(f"Faltan claves en el YAML: {', '.join(sorted(faltan))}")
    if sobran:
        raise ValueError(f"Claves desconocidas en el YAML: {', '.join(sorted(sobran))}")
    clasificadores = _ejecuciones(datos["clasificadores"], "clasificadores")
    revisor_b = _ejecuciones(datos["revisor_b"] or {}, "revisor_b")
    if not clasificadores:
        raise ValueError("clasificadores: hace falta al menos un clasificador")
    repetidos = sorted(set(clasificadores) & set(revisor_b))
    if repetidos:
        raise ValueError(f"Nombre corto repetido entre clasificadores y revisor_b: "
                         f"{', '.join(repetidos)}")  # fmt: skip
    return ConfigOkDefecto(_ruta_relativa(datos["metadata"], "metadata"), clasificadores,
                           revisor_b)  # fmt: skip


# --- Agrupación y métricas binarias ---------------------------------------------------------


def agrupar(grupo: str, etiqueta: str) -> str:
    """OK si es la etiqueta "sin defecto" del grupo, DEFECTO si es cualquier otra del grupo.

    NO_VISIBLE y el vacío se devuelven tal cual (luego quedan fuera de la métrica si están en la
    referencia). Una etiqueta que no es del grupo da ``ValueError``.
    """
    if is_blank(etiqueta) or etiqueta == NO_VISIBLE:
        return etiqueta
    if etiqueta == ETIQUETA_OK[grupo]:
        return ETIQ_GRUPO[0]
    if etiqueta in GROUPS[grupo]:
        return ETIQ_GRUPO[1]
    raise ValueError(f"Etiqueta {etiqueta!r} no válida en el grupo {grupo}")


def agrupar_tabla(tabla: pd.DataFrame) -> pd.DataFrame:
    """Copia de la tabla con ``<grupo>`` y ``<grupo>_ref`` agrupados en OK / DEFECTO."""
    agrupada = tabla.copy()
    for grupo in GROUPS:
        for columna in (grupo, f"{grupo}_ref"):
            agrupada[columna] = [agrupar(grupo, e) for e in tabla[columna]]
    return agrupada


def azar(soporte: Mapping[str, int]) -> float | None:
    """La exactitud equilibrada de un clasificador al azar: 1 / K clases con soporte.

    En lenguaje llano: la exactitud equilibrada es la media del acierto de cada clase presente;
    quien responde al azar acierta de media 1/K en cada una (la convención de la exactitud
    equilibrada ajustada de scikit-learn). Con una sola clase presente (o ninguna) devuelve
    ``None``: la EE es entonces el acierto de esa clase y no tiene sentido compararla con el azar.
    """
    presentes = sum(1 for v in soporte.values() if v > 0)
    return 1 / presentes if presentes >= 2 else None


def _con_azar(metricas: dict) -> dict:
    """Añade ``azar`` y ``ee_menos_azar`` (la distancia de la exactitud equilibrada al azar)."""
    ee, base = metricas["exactitud_equilibrada"], azar(metricas["soporte"])
    return {**metricas, "azar": base,
            "ee_menos_azar": None if ee is None or base is None else ee - base}  # fmt: skip


def _cociente(a: int, b: int) -> float | None:
    return None if b == 0 else a / b


def binaria(referencia: Sequence[str], prediccion: Sequence[str],
            etiquetas: tuple[str, str]) -> dict:  # fmt: skip
    """Métricas de una clasificación en dos clases ``(negativo, positivo)``.

    En lenguaje llano: usa ``metricas_grupo`` (la misma matriz y exactitud equilibrada que la
    métrica multiclase), así que la referencia NO_VISIBLE o vacía no cuenta y una predicción
    NO_VISIBLE cuenta como fallo. A partir de su matriz: VP = positivos detectados, FN = positivos
    no detectados (incluida la predicción NO_VISIBLE), VN y FP igual con los negativos.
    Sensibilidad = VP / positivos; especificidad = VN / negativos (``None`` si no hay).
    """
    metricas = metricas_grupo(referencia, prediccion, etiquetas)
    fila_neg, fila_pos = metricas["matriz"][0], metricas["matriz"][1]
    vp, vn = fila_pos[1], fila_neg[0]
    fn, fp = fila_pos[0] + fila_pos[2], fila_neg[1] + fila_neg[2]
    return _con_azar({
        **metricas,
        "matriz_2x2": {"vp": vp, "fn": fn, "fp": fp, "vn": vn},
        "pred_no_visible": fila_pos[2] + fila_neg[2],
        "sensibilidad": _cociente(vp, vp + fn),
        "especificidad": _cociente(vn, vn + fp),
    })  # fmt: skip


def salida_binaria(niveles: Sequence[str]) -> list[str]:
    """ACCEPT -> ACEPTABLE; REVIEW o NON-CONFORMING -> NO_ACEPTABLE; vacío se queda vacío."""
    resultado = []
    for nivel in niveles:
        if is_blank(nivel):
            resultado.append("")
        elif nivel in GLOBAL_LEVELS:
            resultado.append(ETIQ_GLOBAL[0] if nivel == ACEPTAR else ETIQ_GLOBAL[1])
        else:
            raise ValueError(f"Salida global no válida: {nivel!r}")
    return resultado


def global_binaria(referencia: Sequence[str], prediccion: Sequence[str]) -> dict:
    """``binaria`` de la salida global y cuántas no aceptables salen aceptables.

    Solo cuentan las tomas con referencia. ``no_aceptables_aceptadas`` = las FN (el error
    peligroso: una lechuga que habría que mirar o rechazar y pasa), en total y según su referencia.
    """
    pares = [(r, p) for r, p in zip(referencia, prediccion, strict=True) if not is_blank(r)]
    ref, pred = [r for r, _ in pares], [p for _, p in pares]
    metricas = binaria(salida_binaria(ref), salida_binaria(pred), ETIQ_GLOBAL)
    aceptadas = {nivel: sum(r == nivel and p == ACEPTAR for r, p in pares)
                 for nivel in GLOBAL_LEVELS[1:]}  # fmt: skip
    metricas["no_aceptables_aceptadas"] = {"total": sum(aceptadas.values()), **aceptadas}
    return metricas


def multiclase_global(referencia: Sequence[str], prediccion: Sequence[str]) -> dict:
    """La métrica multiclase de la salida global (3 x 3) con su azar, solo con referencia."""
    pares = [(r, p) for r, p in zip(referencia, prediccion, strict=True) if not is_blank(r)]
    return _con_azar(metricas_global([r for r, _ in pares], [p for _, p in pares]))


def defecto_aspecto(tabla: pd.DataFrame, sufijo: str) -> list[str]:
    """SANA o DEFECTO por fila según ``defectos_aspecto`` (revisor_b/datos.py).

    ``sufijo`` es ``"_ref"`` para la referencia o ``""`` para la predicción del clasificador.
    NO_VISIBLE cuenta como sano; corte y recorte no cuentan. Sin referencia, vacío.
    """
    resultado = []
    for fila in tabla.to_dict("records"):
        defectos = defectos_aspecto({g: fila[f"{g}{sufijo}"] for g in GRUPOS_ASPECTO})
        resultado.append("" if defectos is None else ETIQ_ASPECTO[bool(defectos)])
    return resultado


def rot_decay(clasificadores: Mapping[str, pd.DataFrame],
              revisores: Mapping[str, pd.DataFrame]) -> list[dict]:  # fmt: skip
    """Las tomas con ROT_DECAY en la referencia, una a una, con lo que dice cada ejecución.

    Por clasificador, la etiqueta predicha en daño_bio y su versión agrupada; por revisor B, si
    marca la toma como anómala. Las tomas salen en el orden del primer clasificador.
    """
    primero = next(iter(clasificadores.values()))
    filas = []
    for toma in primero[primero["daño_bio_ref"] == "ROT_DECAY"].itertuples():
        clave = (toma.lechuga_id, toma.estado)
        de_clasificadores = {}
        for nombre, tomas in clasificadores.items():
            etiqueta = _fila_de(tomas, clave)["daño_bio"]
            de_clasificadores[nombre] = {"etiqueta": etiqueta,
                                         "agrupada": agrupar("daño_bio", etiqueta)}  # fmt: skip
        filas.append({
            "lechuga_id": toma.lechuga_id, "estado": toma.estado,
            "clasificadores": de_clasificadores,
            "revisor_b": {n: bool(int(float(_fila_de(t, clave)["anomala"])))
                          for n, t in revisores.items()},
        })  # fmt: skip
    return filas


# --- Comprobaciones -------------------------------------------------------------------------


def _claves(tabla: pd.DataFrame) -> list[tuple[str, str]]:
    return list(zip(tabla["lechuga_id"].astype(str), tabla["estado"].astype(str), strict=True))


def _fila_de(tabla: pd.DataFrame, clave: tuple[str, str]) -> dict:
    return tabla[[c == clave for c in _claves(tabla)]].iloc[0].to_dict()


def _nombres(claves) -> str:
    return ", ".join(f"{lechuga} {estado}" for lechuga, estado in sorted(claves))


TOMA = ("lechuga_id", "estado")


def _por_clave(tabla: pd.DataFrame, columnas: Sequence[str], clave=TOMA) -> pd.DataFrame:
    """Las ``columnas`` de la tabla, como texto, indexadas por ``clave`` y ordenadas."""
    return tabla.astype(str).set_index(list(clave))[list(columnas)].sort_index()


def comprobar_coincidencia(clasificadores: Mapping[str, tuple[pd.DataFrame, pd.DataFrame]],
                           revisores: Mapping[str, pd.DataFrame],
                           folds: Mapping[str, Mapping]) -> None:  # fmt: skip
    """Error claro si las ejecuciones no miden exactamente lo mismo.

    En lenguaje llano: todas tienen que tener las mismas tomas (lechuga, estado), sin repetir; los
    clasificadores, las mismas fotos y la misma referencia por grupo y de la salida global; el
    revisor B, la misma salida global de referencia y un ``defecto_ref`` que cuadre con el defecto
    de aspecto de esa referencia; y todos los ``folds.json``, las mismas variedades.
    ``clasificadores`` es ``{nombre: (fotos, tomas)}``.
    """
    tablas = {n: t for n, (_, t) in clasificadores.items()} | dict(revisores)
    for nombre, tabla in tablas.items():
        claves = _claves(tabla)
        repetidas = {c for c in claves if claves.count(c) > 1}
        if repetidas:
            raise ValueError(f"La ejecución {nombre} tiene alguna toma repetida: "
                             f"{_nombres(repetidas)}")  # fmt: skip
    base_nombre, (base_fotos, base_tomas) = next(iter(clasificadores.items()))
    base_claves = set(_claves(base_tomas))
    for nombre, tabla in tablas.items():
        claves = set(_claves(tabla))
        if claves != base_claves:
            faltan, sobran = base_claves - claves, claves - base_claves
            raise ValueError(
                f"La ejecución {nombre} no tiene las mismas tomas que {base_nombre}: "
                f"faltan {_nombres(faltan) or 'ninguna'}; sobran {_nombres(sobran) or 'ninguna'}")

    columnas_ref = [f"{g}_ref" for g in GROUPS]
    referencia = _por_clave(base_tomas, [*columnas_ref, "salida_global_ref"])
    ref_fotos = _por_clave(base_fotos, columnas_ref, ("image_id",))
    for nombre, (fotos, tomas) in clasificadores.items():
        distintas = _diferencias(referencia, _por_clave(tomas, referencia.columns))
        if distintas:
            raise ValueError(f"La ejecución {nombre} no tiene la misma referencia que "
                             f"{base_nombre} en las tomas {distintas}")  # fmt: skip
        if set(fotos["image_id"]) != set(base_fotos["image_id"]):
            raise ValueError(f"La ejecución {nombre} no tiene las mismas fotos que {base_nombre}")
        if not ref_fotos.equals(_por_clave(fotos, columnas_ref, ("image_id",))):
            raise ValueError(f"La ejecución {nombre} no tiene la misma referencia por foto que "
                             f"{base_nombre}")  # fmt: skip

    aspecto = dict(zip(_claves(base_tomas), defecto_aspecto(base_tomas, "_ref"), strict=True))
    for nombre, tomas in revisores.items():
        distintas = _diferencias(referencia[["salida_global_ref"]],
                                 _por_clave(tomas, ["salida_global_ref"]))  # fmt: skip
        if distintas:
            raise ValueError(f"El revisor B {nombre} no tiene la misma referencia de la salida "
                             f"global en las tomas {distintas}")  # fmt: skip
        malas = {c for c, d in zip(_claves(tomas), tomas["defecto_ref"], strict=True)
                 if str(d) != str(int(aspecto[c] == ETIQ_ASPECTO[1]))}  # fmt: skip
        if malas:
            raise ValueError(f"El defecto_ref del revisor B {nombre} no cuadra con la referencia "
                             f"de los clasificadores en las tomas {_nombres(malas)}")  # fmt: skip

    variedades = {n: dict(f["variedad_por_lechuga"]) for n, f in folds.items()}
    primera = next(iter(variedades.values()))
    for nombre, variedad in variedades.items():
        if variedad != primera:
            raise ValueError(f"La variedad por lechuga del folds.json de {nombre} no coincide "
                             "con la de las demás ejecuciones")  # fmt: skip


def _diferencias(a: pd.DataFrame, b: pd.DataFrame) -> str:
    """Las tomas en que dos tablas indexadas por (lechuga, estado) no coinciden ('' si ninguna)."""
    distintas = a.index[(a != b).any(axis=1)]
    return _nombres(distintas)


def _partes(resumen: Mapping) -> dict[str, Mapping]:
    """Los subconjuntos de un resumen de la CV: todas, cada sesión y cada variedad."""
    partes = {"todas": resumen["todas"], **resumen["sesiones"], **resumen["variedades"]}
    if len(partes) != 1 + len(resumen["sesiones"]) + len(resumen["variedades"]):
        raise ValueError("Una sesión y una variedad tienen el mismo nombre")
    return partes


def _iguales(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= TOLERANCIA


def comprobar_multiclase(nombre: str, recalculado: Mapping, guardado: Mapping) -> None:
    """La exactitud multiclase recalculada tiene que coincidir con la de ``resumen_cv.json``.

    En lenguaje llano: es una prueba de coherencia. Si no coincide, este análisis no está leyendo
    las mismas predicciones (o del mismo modo) que la ejecución original, y no vale.
    Compara, en todas, cada sesión y cada variedad, la de cada grupo por toma y por foto y la de la
    salida global por toma.
    """
    nuevas, viejas = _partes(recalculado), _partes(guardado)
    if set(nuevas) != set(viejas):
        raise ValueError(f"{nombre}: los subconjuntos de resumen_cv.json ({', '.join(viejas)}) no "
                         f"son los recalculados ({', '.join(nuevas)})")  # fmt: skip
    for parte, datos in nuevas.items():
        medidas = [(f"{nivel} {g}", datos[nivel][g], viejas[parte][nivel][g])
                   for nivel in ("por_toma", "por_foto") for g in GROUPS]
        medidas.append(("salida global", datos["salida_global_toma"],
                        viejas[parte]["salida_global_toma"]))  # fmt: skip
        for que, nueva, vieja in medidas:
            if not _iguales(nueva["exactitud_equilibrada"], vieja["exactitud_equilibrada"]):
                raise ValueError(
                    f"{nombre}, {parte}, {que}: la exactitud multiclase recalculada "
                    f"({nueva['exactitud_equilibrada']}) no coincide con la de resumen_cv.json "
                    f"({vieja['exactitud_equilibrada']})")


# --- Cálculo --------------------------------------------------------------------------------


def _leer_json(ruta: Path) -> dict:
    return json.loads(ruta.read_text(encoding="utf-8"))


def _mismo_camino(a: str, b: str) -> bool:
    return PurePosixPath(a.replace("\\", "/")) == PurePosixPath(b.replace("\\", "/"))


def _mascaras(tabla: pd.DataFrame, sesiones: Mapping, variedad: Mapping,
              nombres: Sequence[str], resumen: Mapping) -> dict[str, list[bool]]:  # fmt: skip
    """Qué filas de la tabla entran en cada subconjunto (todas, sesiones, variedades)."""
    claves = _claves(tabla)
    mascaras = {"todas": [True] * len(tabla)}
    for nombre in nombres:
        if nombre in resumen["sesiones"]:
            mascaras[nombre] = [sesiones[c] == nombre for c in claves]
        elif nombre != "todas":
            mascaras[nombre] = [variedad[lechuga] == nombre for lechuga, _ in claves]
    return mascaras


def _grupos_binarios(tabla: pd.DataFrame, multiclase: Mapping) -> dict:
    agrupada = agrupar_tabla(tabla)
    return {g: {"binaria": binaria(list(agrupada[f"{g}_ref"]), list(agrupada[g]), ETIQ_GRUPO),
                "multiclase": _con_azar(dict(multiclase[g]))} for g in GROUPS}  # fmt: skip


def analizar(config: ConfigOkDefecto, raiz: Path) -> dict:
    """Lee todas las ejecuciones, las comprueba y calcula el resumen completo.

    Devuelve ``{ejecuciones, agrupacion, subconjuntos, comprobaciones, grupos, salida_global,
    aspecto, rot_decay, notas}``. Las métricas van por ejecución y por subconjunto; la salida
    global incluye las filas ``<clasificador> + <revisor B>`` con la regla ya aplicada.
    """
    raiz = Path(raiz)
    metadata = _leer_csv(raiz / config.metadata)
    clasificadores, resumenes, folds = {}, {}, {}
    for nombre, carpeta in config.clasificadores.items():
        ruta = raiz / carpeta
        clasificadores[nombre] = (_leer_csv(ruta / ARCHIVO_FOTO), _leer_csv(ruta / ARCHIVO_TOMA))
        resumenes[nombre] = _leer_json(ruta / "resumen_cv.json")
        folds[nombre] = _leer_json(ruta / "folds.json")
    revisores, combina_con = {}, {}
    for nombre, carpeta in config.revisor_b.items():
        ruta = raiz / carpeta
        revisores[nombre] = _leer_csv(ruta / ARCHIVO_TOMA)
        folds[nombre] = _leer_json(ruta / "folds.json")
        base = _leer_json(ruta / "resumen_cv.json")["combinacion"]["exp008_carpeta"]
        coinciden = [n for n, c in config.clasificadores.items() if _mismo_camino(c, base)]
        if not coinciden:
            raise ValueError(f"El revisor B {nombre} se combinó con {base}, que no está entre los "
                             "clasificadores del YAML")  # fmt: skip
        combina_con[nombre] = coinciden[0]

    comprobar_coincidencia(clasificadores, revisores, folds)
    for nombre, base in combina_con.items():
        salidas = _por_clave(clasificadores[base][1], ["salida_global"])
        salidas.columns = ["salida_exp008"]
        distintas = _diferencias(salidas, _por_clave(revisores[nombre], ["salida_exp008"]))
        if distintas:
            raise ValueError(f"La salida_exp008 del revisor B {nombre} no es la salida global de "
                             f"{base} en las tomas {distintas}")  # fmt: skip

    recalculados = {}
    for nombre, (fotos, tomas) in clasificadores.items():
        recalculados[nombre] = calcular_resumen_cv(fotos, tomas, metadata, folds[nombre], {})
        comprobar_multiclase(nombre, recalculados[nombre], resumenes[nombre])

    base_fotos, base_tomas = next(iter(clasificadores.values()))
    sesiones = _sesion_por_toma(base_fotos, metadata)
    variedad = next(iter(folds.values()))["variedad_por_lechuga"]
    modelo = next(iter(recalculados.values()))
    nombres = list(_partes(modelo))

    def mascaras(tabla):
        return _mascaras(tabla, sesiones, variedad, nombres, modelo)

    grupos, salida, aspecto = {}, {}, {}
    for nombre, (fotos, tomas) in clasificadores.items():
        partes = _partes(recalculados[nombre])
        m_fotos, m_tomas = mascaras(fotos), mascaras(tomas)
        grupos[nombre], salida[nombre], aspecto[nombre] = {}, {}, {}
        for sub in nombres:
            de_tomas, de_fotos = tomas[m_tomas[sub]], fotos[m_fotos[sub]]
            grupos[nombre][sub] = {
                "por_toma": _grupos_binarios(de_tomas, partes[sub]["por_toma"]),
                "por_foto": _grupos_binarios(de_fotos, partes[sub]["por_foto"]),
            }
            salida[nombre][sub] = {
                "binaria": global_binaria(list(de_tomas["salida_global_ref"]),
                                          list(de_tomas["salida_global"])),
                "multiclase": _con_azar(dict(partes[sub]["salida_global_toma"])),
            }  # fmt: skip
            aspecto[nombre][sub] = binaria(defecto_aspecto(de_tomas, "_ref"),
                                           defecto_aspecto(de_tomas, ""), ETIQ_ASPECTO)  # fmt: skip

    ref_aspecto = dict(zip(_claves(base_tomas), defecto_aspecto(base_tomas, "_ref"), strict=True))
    for nombre, tomas in revisores.items():
        combinada = f"{combina_con[nombre]} + {nombre}"
        m_tomas = mascaras(tomas)
        salida[combinada], aspecto[nombre] = {}, {}
        for sub in nombres:
            de_tomas = tomas[m_tomas[sub]]
            ref, pred = list(de_tomas["salida_global_ref"]), list(de_tomas["salida_combinada"])
            salida[combinada][sub] = {"binaria": global_binaria(ref, pred),
                                      "multiclase": multiclase_global(ref, pred)}  # fmt: skip
            aspecto[nombre][sub] = binaria(
                [ref_aspecto[c] for c in _claves(de_tomas)],
                [ETIQ_ASPECTO[int(float(a))] for a in de_tomas["anomala"]], ETIQ_ASPECTO)

    m_base = mascaras(base_tomas)
    m_fotos = mascaras(base_fotos)
    return {
        "ejecuciones": {"clasificadores": dict(config.clasificadores),
                        "revisor_b": dict(config.revisor_b),
                        "revisor_b_combinado_con": combina_con},
        "agrupacion": {g: {"OK": ETIQUETA_OK[g],
                           "DEFECTO": [e for e in GROUPS[g] if e != ETIQUETA_OK[g]]}
                       for g in GROUPS},
        "subconjuntos": {s: {"lechugas": sorted(set(base_tomas[m_base[s]]["lechuga_id"])),
                             "tomas": int(sum(m_base[s])), "fotos": int(sum(m_fotos[s]))}
                         for s in nombres},
        "comprobaciones": {"tomas": len(base_tomas), "fotos": len(base_fotos),
                           "mismas_tomas_y_referencia": True,
                           "multiclase_igual_a_resumen_cv": True},
        "grupos": grupos,
        "salida_global": salida,
        "aspecto": aspecto,
        "rot_decay": rot_decay({n: t for n, (_, t) in clasificadores.items()}, revisores),
        "notas": {"azar": NOTA_AZAR, "una_clase": NOTA_UNA_CLASE, "por_foto": NOTA_FOTO},
    }  # fmt: skip


# --- tabla.md -------------------------------------------------------------------------------


def _rotulo(subconjunto: str) -> str:
    return ROTULOS.get(subconjunto, subconjunto)


def _azar(m: Mapping) -> str:
    return formato(m["azar"], ausente=NO_APLICA)


def _matriz(m: Mapping) -> str:
    c = m["matriz_2x2"]
    return f"{c['vp']} | {c['fn']} | {c['fp']} | {c['vn']}"


def _tabla_grupos(grupos: Mapping, sub: str, nivel: str) -> list[str]:
    lineas = [
        "| Grupo | Ejecución | n | OK | DEFECTO | EE multiclase | Azar | EE binaria | Azar | "
        "Sensibilidad | Especificidad | VP | FN | FP | VN |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for grupo in GROUPS:
        for nombre, datos in grupos.items():
            b, m = datos[sub][nivel][grupo]["binaria"], datos[sub][nivel][grupo]["multiclase"]
            lineas.append(
                f"| {grupo} | {nombre} | {b['n']} | {b['soporte']['OK']} | "
                f"{b['soporte']['DEFECTO']} | {formato(m['exactitud_equilibrada'])} | "
                f"{_azar(m)} | {formato(b['exactitud_equilibrada'])} | "
                f"{_azar(b)} | {formato(b['sensibilidad'])} | "
                f"{formato(b['especificidad'])} | {_matriz(b)} |")
    return [*lineas, ""]


def generar_tabla_md(resumen: Mapping) -> str:
    """``tabla.md`` del análisis OK / defecto, lista para la memoria (coma decimal)."""
    ejecuciones = resumen["ejecuciones"]
    nombres = list(resumen["subconjuntos"])
    lineas = [
        "# Análisis OK / defecto (sin reentrenar)",
        "",
        "Propuesta para el tutor: cada grupo se reduce a OK (su etiqueta sin defecto) o DEFECTO "
        "(cualquier otra). NO_VISIBLE en la referencia queda fuera de la métrica de ese grupo; "
        "una predicción NO_VISIBLE cuenta como fallo. Se aplica igual a predicción y referencia. "
        "Solo se leen predicciones ya guardadas de la validación cruzada por lechuga.",
        "",
        f"**{NOTA_AZAR}** Azar = 1 / número de clases con soporte en la referencia de ese "
        f"subconjunto (0,5 en la binaria si hay de las dos clases). {NOTA_UNA_CLASE} En esos "
        f"casos el azar figura como «{NO_APLICA}».",
        "",
        "Ejecuciones: "
        + "; ".join(f"{n} (`{c}`)" for n, c in {**ejecuciones["clasificadores"],
                                                **ejecuciones["revisor_b"]}.items())
        + ". EE = exactitud equilibrada.",
        "",
        "| Subconjunto | Lechugas | Tomas | Fotos |",
        "|---|---|---|---|",
        *(f"| {_rotulo(s)} | {len(d['lechugas'])} | {d['tomas']} | {d['fotos']} |"
          for s, d in resumen["subconjuntos"].items()),
        "",
        "## Grupos por toma (métrica principal)",
        "",
    ]  # fmt: skip
    for sub in nombres:
        lineas += [f"### {_rotulo(sub)}", "", *_tabla_grupos(resumen["grupos"], sub, "por_toma")]
    lineas += ["## Grupos por foto (complemento), todas", "", NOTA_FOTO,
               "", *_tabla_grupos(resumen["grupos"], "todas", "por_foto")]  # fmt: skip

    lineas += [
        "## Salida global binaria por toma",
        "",
        "Aceptable = ACCEPT; no aceptable = REVIEW o NON-CONFORMING (el positivo). «No aceptables "
        "→ aceptables» = no aceptables que salen ACCEPT (el error peligroso), en total y según su "
        "referencia. Las filas «A + B» son el clasificador A con la regla del revisor B.",
        "",
        "| Ejecución | Subconjunto | n | EE multiclase | Azar | EE binaria | Azar | Sensibilidad "
        "| Especificidad | VP | FN | FP | VN | No aceptables → aceptables | de REVIEW | de NC |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for nombre, datos in resumen["salida_global"].items():
        for sub in nombres:
            b, m = datos[sub]["binaria"], datos[sub]["multiclase"]
            fn = b["no_aceptables_aceptadas"]
            lineas.append(
                f"| {nombre} | {_rotulo(sub)} | {b['n']} | {formato(m['exactitud_equilibrada'])} | "
                f"{_azar(m)} | {formato(b['exactitud_equilibrada'])} | "
                f"{_azar(b)} | {formato(b['sensibilidad'])} | "
                f"{formato(b['especificidad'])} | {_matriz(b)} | {fn['total']} | {fn['REVIEW']} | "
                f"{fn['NON-CONFORMING']} |")
    lineas += [
        "",
        "## Defecto de aspecto por toma",
        "",
        "Defecto de aspecto = hojas_ext, color, daño_fisico o daño_bio distinto de OK (NO_VISIBLE "
        "cuenta como OK). Clasificadores: a partir de sus etiquetas por grupo; revisor B: su "
        "columna `anomala`.",
        "",
        "| Ejecución | Subconjunto | n | Con defecto | Sanas | EE | Azar | Sensibilidad | "
        "Especificidad | VP | FN | FP | VN |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for nombre, datos in resumen["aspecto"].items():
        for sub in nombres:
            b = datos[sub]
            lineas.append(
                f"| {nombre} | {_rotulo(sub)} | {b['n']} | {b['soporte']['DEFECTO']} | "
                f"{b['soporte']['SANA']} | {formato(b['exactitud_equilibrada'])} | "
                f"{_azar(b)} | {formato(b['sensibilidad'])} | "
                f"{formato(b['especificidad'])} | {_matriz(b)} |")

    clasificadores = list(ejecuciones["clasificadores"])
    revisores = list(ejecuciones["revisor_b"])
    lineas += [
        "",
        "## Tomas con ROT_DECAY",
        "",
        "Clasificadores: etiqueta predicha en daño_bio → agrupada. Revisor B: si marca la toma.",
        "",
        "| Lechuga | Estado | " + " | ".join([*clasificadores, *revisores]) + " |",
        "|---|---|" + "---|" * (len(clasificadores) + len(revisores)),
    ]
    for t in resumen["rot_decay"]:
        celdas = [f"{t['clasificadores'][n]['etiqueta']} → {t['clasificadores'][n]['agrupada']}"
                  for n in clasificadores]
        celdas += ["sí" if t["revisor_b"][n] else "no" for n in revisores]
        lineas.append(f"| {t['lechuga_id']} | {t['estado']} | " + " | ".join(celdas) + " |")
    lineas.append("")
    return "\n".join(lineas)


# --- CLI ------------------------------------------------------------------------------------


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.eval.ok_defecto",
        description="Análisis OK / defecto sin reentrenar a partir de predicciones guardadas.",
    )
    parser.add_argument("--config", type=Path, default=CONFIG_POR_DEFECTO,
                        help="YAML con las ejecuciones")  # fmt: skip
    parser.add_argument("--salida", type=Path, required=True,
                        help="carpeta donde escribir tabla.md y resumen.json")  # fmt: skip
    parser.add_argument("--raiz", type=Path, default=RAIZ,
                        help="raíz a la que son relativas las rutas")  # fmt: skip
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ejecuta el análisis. Devuelve 0 si va bien y 1 si hay un error (con mensaje saneado)."""
    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(errors="replace")
    args = crear_parser().parse_args(argv)
    raiz = Path(args.raiz)
    try:
        config_ruta = args.config if args.config.is_absolute() else raiz / args.config
        resumen = analizar(cargar_config(config_ruta), raiz)
        tabla = generar_tabla_md(resumen)
        texto = json.dumps(resumen, ensure_ascii=False, indent=2)
        if contiene_ruta_absoluta(tabla) or contiene_ruta_absoluta(texto):
            raise ValueError("Las salidas contienen una ruta absoluta; no se escriben")
        salida = args.salida if args.salida.is_absolute() else raiz / args.salida
        salida.mkdir(parents=True, exist_ok=True)
        (salida / "tabla.md").write_text(tabla, encoding="utf-8")
        (salida / "resumen.json").write_text(texto + "\n", encoding="utf-8")
    except (ValueError, KeyError, OSError, yaml.YAMLError) as error:
        print(f"ERROR: {sanear(str(error), raiz)}", file=sys.stderr)
        return 1
    print(f"Escritos tabla.md y resumen.json en {sanear(str(salida), raiz)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
