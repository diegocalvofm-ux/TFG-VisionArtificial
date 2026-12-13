"""Comparación de la salida global por toma: clasificador solo y con dos redes de seguridad.

Uso::

    python -m src.eval.comparacion_seguridad --config configs/eval/comparacion_v3.yaml
        --salida runs/comparacion-seguridad-v3

Qué hace, en lenguaje llano. Solo lee predicciones ya guardadas en runs/ (sin torch) y, sobre las
mismas tomas y los mismos pliegues, calcula para tres sistemas la exactitud equilibrada (EE) de la
salida global por toma, los aciertos, las rebajas (predicción menos grave que la referencia) y las
subidas (más grave):

(a) el clasificador solo (p. ej. exp013): su ``salida_global``;
(b) el clasificador + red de seguridad con el ``daño_bio`` del revisor A (p. ej. exp014): si el
    revisor A da en la toma un daño_bio distinto de BIO_OK y el clasificador dijo ACCEPT, la toma
    pasa a REVIEW (``regla_dano_bio``). Regla elegida por el autor en la v3-05; NO_VISIBLE no
    cuenta como defecto (como en el revisor B) y se informa de cuántas tomas lo tienen;
(c) el clasificador + revisor B (p. ej. exp015): si la toma es anómala y el clasificador dijo
    ACCEPT, pasa a REVIEW (``combinar_salida`` de ``src/train/revisor_b/datos.py``). Se recalcula y
    se comprueba que coincide con la ``salida_combinada`` que guardó el revisor B.

No aplica ningún criterio de decisión: solo da los números, en una tabla con las tres filas juntas
(todas las tomas y, debajo, por sesión y por variedad).

Antes de medir comprueba (error claro si falla): mismas tomas sin repetir en las tres ejecuciones,
cada toma en el mismo pliegue, el mismo reparto en los tres ``folds.json``, la misma referencia de
la salida global (y de daño_bio entre clasificador y revisor A), que el revisor B se combinó con
ESTE clasificador y que su ``salida_exp008`` es la salida global de este clasificador.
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
from src.data.schema import GLOBAL_LEVELS, GROUPS, NO_VISIBLE
from src.eval.config import _ruta_relativa
from src.eval.salidas import formato
from src.experimentos.privacidad import contiene_ruta_absoluta, sanear
from src.pipeline.metricas_lechuga import metricas_global
from src.train.etapa2.cv_metricas import (
    ARCHIVO_FOTO,
    ARCHIVO_TOMA,
    _leer_csv,
    _sesion_por_toma,
    errores_gravedad,
)
from src.train.revisor_b.datos import ETIQUETA_OK, combinar_salida

RAIZ = Path(__file__).resolve().parents[2]
CONFIG_POR_DEFECTO = Path("configs/eval/comparacion_v3.yaml")
BIO = "daño_bio"
REGLA_B = (f"si el revisor A da {BIO} distinto de {ETIQUETA_OK[BIO]} (NO_VISIBLE no cuenta) y "
           f"el clasificador dijo {GLOBAL_LEVELS[0]}, pasa a {GLOBAL_LEVELS[1]}")  # fmt: skip
REGLA_C = (f"si el revisor B marca la toma como anómala y el clasificador dijo {GLOBAL_LEVELS[0]}, "
           f"pasa a {GLOBAL_LEVELS[1]}")  # fmt: skip
ROTULOS = {"batavia": "mantecosa (batavia en el código)"}
CLAVE = ("lechuga_id", "estado")


# --- Configuración --------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfigComparacion:
    """Rutas relativas a la raíz del repositorio, ya validadas."""

    metadata: str
    clasificador: str  # carpeta de runs/ del clasificador (a)
    revisor_a: str  # carpeta de runs/ del revisor A, de la que sale el daño_bio de (b)
    revisor_b: str  # carpeta de runs/ del revisor B (c), combinado con el clasificador


def cargar_config(ruta: str | Path) -> ConfigComparacion:
    """Lee y valida el YAML. Error (``ValueError``) si falta o sobra una clave o una ruta es
    absoluta."""
    datos = load_config(ruta)
    esperadas = ("metadata", "clasificador", "revisor_a", "revisor_b")
    faltan = [c for c in esperadas if c not in datos]
    sobran = sorted(str(c) for c in datos if c not in esperadas)
    if faltan:
        raise ValueError(f"Faltan claves en el YAML: {', '.join(faltan)}")
    if sobran:
        raise ValueError(f"Claves desconocidas en el YAML: {', '.join(sobran)}")
    return ConfigComparacion(*(_ruta_relativa(datos[c], c) for c in esperadas))


# --- Regla (b) ------------------------------------------------------------------------------


def regla_dano_bio(salida: str, dano_bio: str) -> str:
    """La red de seguridad con el daño_bio del revisor A: ACCEPT + daño_bio no OK → REVIEW.

    En lenguaje llano: si el revisor A ve algún daño biológico en la toma (cualquier etiqueta de
    daño_bio que no sea BIO_OK, por ejemplo ROT_DECAY o DISEASE_VISIBLE) y el clasificador había
    dicho ACCEPT, la toma pasa a REVIEW. NO_VISIBLE no es defecto. Nunca baja la gravedad ni sube
    a NON-CONFORMING: es la misma forma que la regla del revisor B (``combinar_salida``).
    Error (``ValueError``) si ``dano_bio`` no es una etiqueta de daño_bio ni NO_VISIBLE, o si
    ``salida`` no es un nivel válido.
    """
    if dano_bio not in (*GROUPS[BIO], NO_VISIBLE):
        raise ValueError(f"{BIO} no válido en el revisor A: {dano_bio!r}")
    return combinar_salida(salida, dano_bio not in (ETIQUETA_OK[BIO], NO_VISIBLE))


# --- Lectura y comprobaciones ---------------------------------------------------------------


def _leer_json(ruta: Path) -> dict:
    return json.loads(ruta.read_text(encoding="utf-8"))


def _mismo_camino(a: str, b: str) -> bool:
    return PurePosixPath(a.replace("\\", "/")) == PurePosixPath(b.replace("\\", "/"))


def _indexar(tabla: pd.DataFrame, nombre: str) -> pd.DataFrame:
    """La tabla indexada por (lechuga, estado); error si alguna toma está repetida."""
    repetidas = tabla[tabla.duplicated(list(CLAVE), keep=False)]
    if len(repetidas):
        tomas = sorted({f"{x} {e}" for x, e in zip(repetidas["lechuga_id"], repetidas["estado"])})
        raise ValueError(f"{nombre}: toma repetida ({', '.join(tomas)})")
    return tabla.set_index(list(CLAVE)).sort_index()


def _distintas(a: pd.Series, b: pd.Series) -> str:
    """Las tomas en que dos columnas indexadas por (lechuga, estado) no coinciden."""
    return ", ".join(f"{x} {e}" for x, e in a.index[a != b])


def _comprobar(tablas: Mapping[str, pd.DataFrame], folds: Mapping[str, Mapping],
               base: str, revisor_a: str, revisor_b: str) -> None:  # fmt: skip
    """Error claro si las tres ejecuciones no miden exactamente lo mismo (ver el docstring)."""
    indice = tablas[base].index
    for nombre, tabla in tablas.items():
        if not tabla.index.equals(indice):
            faltan = sorted(set(indice) - set(tabla.index))
            sobran = sorted(set(tabla.index) - set(indice))
            raise ValueError(f"{nombre} no tiene las mismas tomas que {base}: faltan "
                             f"{faltan or 'ninguna'}; sobran {sobran or 'ninguna'}")  # fmt: skip
    for nombre, tabla in tablas.items():
        if distintas := _distintas(tablas[base]["pliegue"], tabla["pliegue"]):
            raise ValueError(f"{nombre} tiene en otro pliegue que {base} las tomas {distintas}")
        if distintas := _distintas(tablas[base]["salida_global_ref"], tabla["salida_global_ref"]):
            raise ValueError(f"{nombre} no tiene la misma referencia de la salida global que "
                             f"{base} en las tomas {distintas}")  # fmt: skip
    ref_bio = f"{BIO}_ref"
    if distintas := _distintas(tablas[base][ref_bio], tablas[revisor_a][ref_bio]):
        raise ValueError(f"{revisor_a} no tiene la misma {ref_bio} que {base} en las tomas "
                         f"{distintas}")  # fmt: skip
    for nombre, f in folds.items():
        if (f["pliegues"] != folds[base]["pliegues"]
                or f["variedad_por_lechuga"] != folds[base]["variedad_por_lechuga"]):  # fmt: skip
            raise ValueError(f"El folds.json de {nombre} no es el mismo reparto que el de {base}")
    if distintas := _distintas(tablas[base]["salida_global"], tablas[revisor_b]["salida_exp008"]):
        raise ValueError(f"La salida_exp008 de {revisor_b} no es la salida global de {base} en "
                         f"las tomas {distintas}")  # fmt: skip


# --- Cálculo --------------------------------------------------------------------------------


def _metricas(referencia: Sequence[str], prediccion: Sequence[str]) -> dict:
    """EE, matriz 3x3, aciertos, rebajas y subidas de la salida global por toma."""
    global_ = metricas_global(list(referencia), list(prediccion))
    gravedad = errores_gravedad(list(referencia), list(prediccion))
    return {"n": gravedad["n"], "exactitud_equilibrada": global_["exactitud_equilibrada"],
            "aciertos": gravedad["aciertos"], "rebajan": gravedad["rebajan"],
            "suben": gravedad["suben"], "matriz": global_["matriz"],
            "etiquetas": global_["etiquetas"]}  # fmt: skip


def comparar(config: ConfigComparacion, raiz: Path) -> dict:
    """Lee las tres ejecuciones, las comprueba y calcula (a), (b) y (c) por subconjunto.

    Devuelve ``{ejecuciones, subconjuntos, sistemas, comprobaciones, smoke}``. ``sistemas`` tiene
    ``a``, ``b`` y ``c``, cada uno con su nombre, su regla y sus métricas por subconjunto (todas,
    cada sesión y cada variedad).
    """
    raiz = Path(raiz)
    base, rev_a, rev_b = config.clasificador, config.revisor_a, config.revisor_b
    tablas = {n: _indexar(_leer_csv(raiz / n / ARCHIVO_TOMA), n) for n in (base, rev_a, rev_b)}
    folds = {n: _leer_json(raiz / n / "folds.json") for n in tablas}
    resumenes = {n: _leer_json(raiz / n / "resumen_cv.json") for n in tablas}
    combinado_con = resumenes[rev_b].get("combinacion", {}).get("exp008_carpeta")
    if combinado_con is None or not _mismo_camino(combinado_con, base):
        raise ValueError(f"El revisor B {rev_b} se combinó con {combinado_con}, no con {base}")
    _comprobar(tablas, folds, base, rev_a, rev_b)

    t_base = tablas[base]
    referencia = t_base["salida_global_ref"]
    pred_a = t_base["salida_global"]
    pred_b = pd.Series([regla_dano_bio(s, b) for s, b in zip(pred_a, tablas[rev_a][BIO])],
                       index=t_base.index)  # fmt: skip
    anomala = [bool(int(float(x))) for x in tablas[rev_b]["anomala"]]
    pred_c = pd.Series([combinar_salida(s, a) for s, a in zip(pred_a, anomala)],
                       index=t_base.index)  # fmt: skip
    if distintas := _distintas(pred_c, tablas[rev_b]["salida_combinada"]):
        raise ValueError(f"La salida_combinada de {rev_b} no es la regla del revisor B aplicada a "
                         f"{base} en las tomas {distintas}")  # fmt: skip

    # Subconjuntos: todas, cada sesión (de metadata.csv) y cada variedad (de folds.json).
    metadata = _leer_csv(raiz / config.metadata)
    sesion = _sesion_por_toma(_leer_csv(raiz / base / ARCHIVO_FOTO), metadata)
    variedad = folds[base]["variedad_por_lechuga"]
    claves = list(t_base.index)
    mascaras = {"todas": [True] * len(claves)}
    for nombre in sorted({sesion[c] for c in claves}):
        mascaras[nombre] = [sesion[c] == nombre for c in claves]
    for nombre in sorted({variedad[c[0]] for c in claves}):
        if nombre in mascaras:
            raise ValueError(f"Una sesión y una variedad se llaman igual: {nombre}")
        mascaras[nombre] = [variedad[c[0]] == nombre for c in claves]

    def por_subconjunto(prediccion: pd.Series) -> dict:
        return {sub: _metricas(referencia[m], prediccion[m]) for sub, m in mascaras.items()}

    corto = {n: PurePosixPath(n.replace("\\", "/")).name for n in tablas}
    sistemas = {
        "a": {"nombre": f"(a) {corto[base]}", "regla": "salida global del clasificador",
              "subconjuntos": por_subconjunto(pred_a)},
        "b": {"nombre": f"(b) {corto[base]} + {BIO} de {corto[rev_a]}", "regla": REGLA_B,
              "subconjuntos": por_subconjunto(pred_b),
              "cambiadas_respecto_a_a": int((pred_b != pred_a).sum()),
              "dano_bio_no_visible": int((tablas[rev_a][BIO] == NO_VISIBLE).sum())},
        "c": {"nombre": f"(c) {corto[base]} + revisor B {corto[rev_b]}", "regla": REGLA_C,
              "subconjuntos": por_subconjunto(pred_c),
              "cambiadas_respecto_a_a": int((pred_c != pred_a).sum())},
    }  # fmt: skip
    return {
        "ejecuciones": {"clasificador": base, "revisor_a": rev_a, "revisor_b": rev_b},
        "subconjuntos": {sub: int(sum(m)) for sub, m in mascaras.items()},
        "sistemas": sistemas,
        "comprobaciones": {"tomas": len(claves), "mismas_tomas_pliegues_y_referencia": True,
                           "mismo_folds_json": True, "salida_combinada_recalculada": True},
        "smoke": [n for n in tablas if resumenes[n].get("smoke")],
    }  # fmt: skip


# --- tabla.md -------------------------------------------------------------------------------


def _filas(resumen: Mapping, sub: str) -> list[str]:
    lineas = ["| Sistema | n | EE por toma | Aciertos | Rebajas | Subidas |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for sistema in resumen["sistemas"].values():
        m = sistema["subconjuntos"][sub]
        lineas.append(f"| {sistema['nombre']} | {m['n']} | "
                      f"{formato(m['exactitud_equilibrada'])} | {m['aciertos']} | "
                      f"{m['rebajan']} | {m['suben']} |")  # fmt: skip
    return [*lineas, ""]


def generar_tabla_md(resumen: Mapping) -> str:
    """La tabla para la memoria (coma decimal): las tres filas juntas, primero con todas las
    tomas y después por sesión y por variedad. Sin criterio de decisión: solo los números."""
    sistemas = resumen["sistemas"]
    lineas = [
        "# Salida global por toma: clasificador solo y con red de seguridad",
        "",
        "Mismas tomas y mismos pliegues en los tres sistemas. EE = exactitud equilibrada de la "
        "salida global por toma (ACCEPT, REVIEW, NON-CONFORMING). Rebaja = predicción menos grave "
        "que la referencia; subida = más grave.",
        "",
        f"- (b): {sistemas['b']['regla']}. Tomas que cambia respecto a (a): "
        f"{sistemas['b']['cambiadas_respecto_a_a']}. Tomas con {BIO} NO_VISIBLE en el revisor A: "
        f"{sistemas['b']['dano_bio_no_visible']}.",
        f"- (c): {sistemas['c']['regla']}. Tomas que cambia respecto a (a): "
        f"{sistemas['c']['cambiadas_respecto_a_a']}.",
        "",
    ]
    if resumen["smoke"]:
        lineas += [f"**AVISO:** ejecuciones smoke ({', '.join(resumen['smoke'])}): estos números "
                   "no valen como resultado.", ""]  # fmt: skip
    for sub, n in resumen["subconjuntos"].items():
        lineas += [f"## {ROTULOS.get(sub, sub)} ({n} tomas)", "", *_filas(resumen, sub)]
    return "\n".join(lineas)


# --- CLI ------------------------------------------------------------------------------------


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.eval.comparacion_seguridad",
        description="Salida global por toma del clasificador solo y con dos redes de seguridad.",
    )
    parser.add_argument("--config", type=Path, default=CONFIG_POR_DEFECTO,
                        help="YAML con las tres ejecuciones")  # fmt: skip
    parser.add_argument("--salida", type=Path, required=True,
                        help="carpeta donde escribir tabla.md y resumen.json")  # fmt: skip
    parser.add_argument("--raiz", type=Path, default=RAIZ,
                        help="raíz a la que son relativas las rutas")  # fmt: skip
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ejecuta la comparación. Devuelve 0 si va bien y 1 si hay un error (mensaje saneado)."""
    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(errors="replace")
    args = crear_parser().parse_args(argv)
    raiz = Path(args.raiz)
    try:
        config_ruta = args.config if args.config.is_absolute() else raiz / args.config
        resumen = comparar(cargar_config(config_ruta), raiz)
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
    print(generar_tabla_md(resumen).split("\n## ")[1].split("\n", 1)[1])  # la tabla de todas
    return 0


if __name__ == "__main__":
    sys.exit(main())
