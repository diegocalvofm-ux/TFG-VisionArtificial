"""Configuración del pipeline por lechuga (``configs/eval/pipeline_lechuga.yaml``).

Como en la evaluación de la localización: todo parámetro sale del YAML, una clave que falta,
sobra o tiene un valor fuera de rango da un error que la nombra, y las rutas deben ser relativas
a la raíz del repositorio (así ninguna salida lleva una ruta absoluta).
"""

from dataclasses import dataclass
from pathlib import Path

from src.config import load_config
from src.eval.config import DISPOSITIVOS, _numero, _ruta_relativa, _umbral
from src.train.config import _entero, _opcion, _texto

# Claves de cada sección; cualquier otra es un error (casi seguro una errata).
_ESQUEMA = {
    "detector": ("pesos", "umbral"),
    "recorte": ("margen", "lado_px", "calidad_jpeg"),
    "clasificador": ("pesos",),
    "fuga": ("recortes", "fuente"),
    "medicion": ("repeticiones", "calentamiento"),
    "salida": ("carpeta", "mosaico_lado_px"),
}
_CLAVES_RAIZ = ("reglas_nombre", "referencia", "tabla_salida", "dispositivo", *_ESQUEMA)


@dataclass(frozen=True)
class ConfigPipeline:
    """Parámetros del pipeline ya validados. ``None`` = el YAML dice ``null`` (no se usa)."""

    reglas_nombre: str  # YAML de la ingesta: nombre de archivo, vistas y visibilidad
    referencia: str | None  # metadata.csv con las etiquetas de referencia
    tabla_salida: str
    dispositivo: str
    detector_pesos: str
    detector_umbral: float
    recorte_margen: float
    recorte_lado_px: int
    recorte_calidad_jpeg: int | None
    clasificador_pesos: str
    fuga_recortes: str | None
    fuga_fuente: str
    repeticiones: int
    calentamiento: int
    salida: str
    mosaico_lado_px: int

    def a_diccionario(self) -> dict:
        """La configuración con la misma forma que el YAML (para guardarla con la ejecución)."""
        return {
            "reglas_nombre": self.reglas_nombre,
            "referencia": self.referencia,
            "tabla_salida": self.tabla_salida,
            "dispositivo": self.dispositivo,
            "detector": {"pesos": self.detector_pesos, "umbral": self.detector_umbral},
            "recorte": {
                "margen": self.recorte_margen,
                "lado_px": self.recorte_lado_px,
                "calidad_jpeg": self.recorte_calidad_jpeg,
            },
            "clasificador": {"pesos": self.clasificador_pesos},
            "fuga": {"recortes": self.fuga_recortes, "fuente": self.fuga_fuente},
            "medicion": {"repeticiones": self.repeticiones, "calentamiento": self.calentamiento},
            "salida": {"carpeta": self.salida, "mosaico_lado_px": self.mosaico_lado_px},
        }


def _comprobar_claves(config) -> None:
    """Exige exactamente las claves de ``_CLAVES_RAIZ`` y de cada sección de ``_ESQUEMA``."""
    if not isinstance(config, dict):
        raise ValueError("El YAML del pipeline debe ser un diccionario de claves")
    for donde, esperadas, encontradas in [
        ("la raíz", _CLAVES_RAIZ, config),
        *[(s, c, config.get(s)) for s, c in _ESQUEMA.items()],
    ]:
        if not isinstance(encontradas, dict):
            raise ValueError(f"{donde}: debe ser un diccionario de claves")
        sobran = [c for c in encontradas if c not in esperadas]
        faltan = [c for c in esperadas if c not in encontradas]
        if sobran:
            raise ValueError(f"{donde}: claves desconocidas: {', '.join(map(str, sobran))}")
        if faltan:
            raise ValueError(f"{donde}: faltan las claves: {', '.join(faltan)}")


def _ruta_opcional(valor, clave: str) -> str | None:
    return None if valor is None else _ruta_relativa(valor, clave)


def cargar_config_pipeline(ruta: str | Path) -> ConfigPipeline:
    """Lee y valida el YAML del pipeline. No mira el disco (los pesos se buscan al ejecutar).

    Errores: ``ValueError`` con la clave afectada; los de ``load_config`` si no se puede leer.
    """
    config = load_config(ruta)
    _comprobar_claves(config)
    det, rec, cla = config["detector"], config["recorte"], config["clasificador"]
    fuga, med, sal = config["fuga"], config["medicion"], config["salida"]
    calidad = rec["calidad_jpeg"]
    return ConfigPipeline(
        reglas_nombre=_ruta_relativa(config["reglas_nombre"], "reglas_nombre"),
        referencia=_ruta_opcional(config["referencia"], "referencia"),
        tabla_salida=_ruta_relativa(config["tabla_salida"], "tabla_salida"),
        dispositivo=_opcion(config["dispositivo"], "dispositivo", DISPOSITIVOS),
        detector_pesos=_ruta_relativa(det["pesos"], "detector.pesos"),
        detector_umbral=_umbral(det["umbral"], "detector.umbral"),
        recorte_margen=float(_numero(rec["margen"], "recorte.margen", 0, 1)),
        recorte_lado_px=_entero(rec["lado_px"], "recorte.lado_px", 32),
        recorte_calidad_jpeg=(
            None if calidad is None
            else int(_numero(_entero(calidad, "recorte.calidad_jpeg", 1),
                             "recorte.calidad_jpeg", 1, 100))
        ),  # fmt: skip
        clasificador_pesos=_ruta_relativa(cla["pesos"], "clasificador.pesos"),
        fuga_recortes=_ruta_opcional(fuga["recortes"], "fuga.recortes"),
        fuga_fuente=_texto(fuga["fuente"], "fuga.fuente"),
        repeticiones=_entero(med["repeticiones"], "medicion.repeticiones", 1),
        calentamiento=_entero(med["calentamiento"], "medicion.calentamiento", 0),
        salida=_ruta_relativa(sal["carpeta"], "salida.carpeta"),
        mosaico_lado_px=_entero(sal["mosaico_lado_px"], "salida.mosaico_lado_px", 400),
    )
