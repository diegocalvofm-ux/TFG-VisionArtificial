"""Configuración del revisor A (``configs/train/revisor_a.yaml``): lectura y validación.

Como en el resto del proyecto, todo parámetro sale del YAML y un YAML mal escrito (falta una
clave, sobra una con una errata o un valor está fuera de rango) da un error que nombra la clave.
Sin torch ni scikit-learn: se puede probar sin ellos.
"""

from dataclasses import dataclass
from pathlib import Path

from src.config import load_config
from src.eval.config import _ruta_relativa
from src.train.config import DISPOSITIVOS, _booleano, _entero, _opcion, _positivo, _texto

# Extractores admitidos (nombre de timm con su etiqueta de pesos), con la licencia de los pesos
# tal como la dicen su ``pretrained_cfg`` en timm 1.0.30 y su ficha en Hugging Face, el tamaño
# del parche del ViT (la resolución tiene que ser múltiplo de él) y su resolución de entrada
# (``input_size`` del ``pretrained_cfg``; al cargar el modelo se comprueba que sigue siendo esa).
# Antes de añadir otro hay que comprobar su licencia: no todos los pesos de timm son libres.
EXTRACTORES = {
    "vit_small_patch14_dinov2.lvd142m": {"licencia": "apache-2.0", "parche": 14, "lado": 518},
    "vit_base_patch16_siglip_224.v2_webli": {"licencia": "apache-2.0", "parche": 16, "lado": 224},
}
TIPOS = ("logistica", "knn")
# ninguno, inv_raiz e inverso son los de la v2-04 (``pesos_por_clase``); balanced, el de sklearn.
MODOS_PESOS = ("ninguno", "inv_raiz", "inverso", "balanced")
PESOS_KNN = ("uniforme", "distancia")

# Claves esperadas de cada sección. Cualquier otra es un error (casi seguro una errata).
_RAIZ = ("extractores", "extractor", "extraccion", "clasificador", "semilla", "datos", "salida",
         "smoke", "validacion_cruzada")  # fmt: skip
_EXTRACTOR = ("timm", "resolucion")
_EXTRACCION = ("batch_size", "num_workers", "dispositivo", "carpeta")
_CLASIFICADOR = ("tipo", "estandarizar", "pesos_clase", "logistica", "knn")
_LOGISTICA = ("C", "max_iter")
_KNN = ("k_vecinos", "pesos")
_DATOS = ("dataset", "fuente_propia", "sobremuestreo_propio")
_SALIDA = ("carpeta",)
_SMOKE = ("recortes_publicos",)
_CV = ("k", "folds_de", "metadata", "pipeline", "entradas", "smoke_pliegues", "smoke_tomas")


@dataclass(frozen=True)
class Extractor:
    """Un extractor del YAML: su nombre corto, el modelo de timm y la resolución pedida."""

    nombre: str  # clave del YAML (dinov2_s14)
    timm: str  # modelo y pesos de timm (vit_small_patch14_dinov2.lvd142m)
    resolucion: int | None  # None = la de la config de timm
    licencia: str
    parche: int
    lado_modelo: int  # la resolución de su pretrained_cfg

    @property
    def lado(self) -> int:
        """El lado con el que se extrae: el del YAML o, si es null, el del modelo."""
        return self.lado_modelo if self.resolucion is None else self.resolucion


@dataclass(frozen=True)
class OpcionesClasificador:
    """Cómo se ajusta el clasificador de cada grupo dentro de un pliegue."""

    tipo: str  # logistica | knn
    estandarizar: bool
    pesos_clase: str  # ninguno | inv_raiz | inverso | balanced
    C: float
    max_iter: int
    k_vecinos: int
    pesos_knn: str  # uniforme | distancia
    semilla: int


@dataclass(frozen=True)
class ConfigCVRevisorA:
    """La sección ``validacion_cruzada`` (como la de la v2-04, más ``folds_de``)."""

    k: int
    folds_de: str | None  # folds.json de otra ejecución (exp008) o None = repartir con la semilla
    metadata: str
    pipeline: str
    entradas: tuple[str, ...]
    smoke_pliegues: int
    smoke_tomas: int


@dataclass(frozen=True)
class ConfigRevisorA:
    """Parámetros del revisor A, ya validados."""

    extractores: dict[str, Extractor]
    extractor: str  # el que usa la CV si no se pide otro
    batch_size: int
    num_workers: int
    dispositivo: str
    carpeta_caracteristicas: str
    clasificador: OpcionesClasificador
    semilla: int
    dataset: str
    fuente_propia: str
    sobremuestreo_propio: int
    salida: str
    smoke_recortes_publicos: int
    validacion_cruzada: ConfigCVRevisorA

    def elegir_extractor(self, nombre: str | None) -> Extractor:
        """El extractor ``nombre`` (``None`` = el de ``extractor`` en el YAML)."""
        nombre = self.extractor if nombre is None else nombre
        if nombre not in self.extractores:
            raise ValueError(f"extractor {nombre!r} no está en 'extractores' del YAML (hay: "
                             f"{', '.join(self.extractores)})")  # fmt: skip
        return self.extractores[nombre]

    def a_diccionario(self) -> dict:
        """La configuración con la misma forma que el YAML (para guardarla con la ejecución)."""
        opciones, cv = self.clasificador, self.validacion_cruzada
        return {
            "extractores": {e.nombre: {"timm": e.timm, "resolucion": e.resolucion}
                            for e in self.extractores.values()},  # fmt: skip
            "extractor": self.extractor,
            "extraccion": {
                "batch_size": self.batch_size,
                "num_workers": self.num_workers,
                "dispositivo": self.dispositivo,
                "carpeta": self.carpeta_caracteristicas,
            },
            "clasificador": {
                "tipo": opciones.tipo,
                "estandarizar": opciones.estandarizar,
                "pesos_clase": opciones.pesos_clase,
                "logistica": {"C": opciones.C, "max_iter": opciones.max_iter},
                "knn": {"k_vecinos": opciones.k_vecinos, "pesos": opciones.pesos_knn},
            },
            "semilla": self.semilla,
            "datos": {
                "dataset": self.dataset,
                "fuente_propia": self.fuente_propia,
                "sobremuestreo_propio": self.sobremuestreo_propio,
            },
            "salida": {"carpeta": self.salida},
            "smoke": {"recortes_publicos": self.smoke_recortes_publicos},
            "validacion_cruzada": {
                "k": cv.k,
                "folds_de": cv.folds_de,
                "metadata": cv.metadata,
                "pipeline": cv.pipeline,
                "entradas": list(cv.entradas),
                "smoke_pliegues": cv.smoke_pliegues,
                "smoke_tomas": cv.smoke_tomas,
            },
        }


def _bloque(valor, clave: str, esperadas: tuple[str, ...]) -> dict:
    """Un bloque con exactamente las claves ``esperadas``; si no, error que nombra la clave.

    En lenguaje llano: si falta una clave se dice cuál (``clave.falta``); si sobra alguna, se
    listan todas las que sobran (casi seguro una errata).
    """
    if not isinstance(valor, dict):
        raise ValueError(f"'{clave}' debe ser un bloque con claves (llegó {valor!r})")
    for nombre in esperadas:
        if nombre not in valor:
            raise ValueError(f"falta '{clave}.{nombre}' en la configuración")
    sobran = [f"{clave}.{c}" for c in valor if c not in esperadas]
    if sobran:
        raise ValueError(f"claves desconocidas en la configuración: {', '.join(sobran)}")
    return valor


def _extractor(nombre: str, valor) -> Extractor:
    """Un extractor del YAML: modelo admitido (licencia comprobada) y resolución válida."""
    clave = f"extractores.{nombre}"
    bloque = _bloque(valor, clave, _EXTRACTOR)
    timm = bloque["timm"]
    if timm not in EXTRACTORES:
        raise ValueError(f"{clave}.timm: {timm!r} no está admitido; válidos (licencia de los pesos "
                         f"comprobada): {', '.join(EXTRACTORES)}")  # fmt: skip
    parche = EXTRACTORES[timm]["parche"]
    resolucion = bloque["resolucion"]
    if resolucion is not None:
        resolucion = _entero(resolucion, f"{clave}.resolucion", parche)
        if resolucion % parche:
            raise ValueError(f"{clave}.resolucion: debe ser múltiplo de {parche} (el parche del "
                             f"modelo); llegó {resolucion}")  # fmt: skip
    datos = EXTRACTORES[timm]
    return Extractor(nombre, timm, resolucion, datos["licencia"], parche, datos["lado"])


def _validacion_cruzada(valor) -> ConfigCVRevisorA:
    clave = "validacion_cruzada"
    bloque = _bloque(valor, clave, _CV)
    entradas = bloque["entradas"]
    if not isinstance(entradas, list) or not entradas:
        raise ValueError(f"{clave}.entradas: debe ser una lista de carpetas (llegó {entradas!r})")
    folds_de = bloque["folds_de"]
    return ConfigCVRevisorA(
        k=_entero(bloque["k"], f"{clave}.k", 2),
        folds_de=None if folds_de is None else _ruta_relativa(folds_de, f"{clave}.folds_de"),
        metadata=_ruta_relativa(bloque["metadata"], f"{clave}.metadata"),
        pipeline=_ruta_relativa(bloque["pipeline"], f"{clave}.pipeline"),
        entradas=tuple(_ruta_relativa(e, f"{clave}.entradas") for e in entradas),
        smoke_pliegues=_entero(bloque["smoke_pliegues"], f"{clave}.smoke_pliegues", 1),
        smoke_tomas=_entero(bloque["smoke_tomas"], f"{clave}.smoke_tomas", 1),
    )


def _clasificador(valor, semilla: int) -> OpcionesClasificador:
    clave = "clasificador"
    bloque = _bloque(valor, clave, _CLASIFICADOR)
    logistica = _bloque(bloque["logistica"], f"{clave}.logistica", _LOGISTICA)
    knn = _bloque(bloque["knn"], f"{clave}.knn", _KNN)
    return OpcionesClasificador(
        tipo=_opcion(bloque["tipo"], f"{clave}.tipo", TIPOS),
        estandarizar=_booleano(bloque["estandarizar"], f"{clave}.estandarizar"),
        pesos_clase=_opcion(bloque["pesos_clase"], f"{clave}.pesos_clase", MODOS_PESOS),
        C=float(_positivo(logistica["C"], f"{clave}.logistica.C")),
        max_iter=_entero(logistica["max_iter"], f"{clave}.logistica.max_iter", 1),
        k_vecinos=_entero(knn["k_vecinos"], f"{clave}.knn.k_vecinos", 1),
        pesos_knn=_opcion(knn["pesos"], f"{clave}.knn.pesos", PESOS_KNN),
        semilla=semilla,
    )


def cargar_config_revisor_a(ruta: str | Path) -> ConfigRevisorA:
    """Lee y valida el YAML del revisor A.

    En lenguaje llano: abre el YAML, comprueba que están todas las secciones y claves (y ninguna
    de más), que cada extractor es uno de licencia comprobada con una resolución múltiplo de su
    parche, que el clasificador y los pesos de clase son de los admitidos, que los números están
    en rango y que las rutas son relativas. Si algo falla, el error nombra la clave (por ejemplo
    ``clasificador.logistica.C``).

    Errores: ``FileNotFoundError`` si el archivo no existe; ``ValueError`` si no es válido.
    """
    config = _bloque(load_config(ruta), "configuración", _RAIZ)
    bruto = config["extractores"]
    if not isinstance(bruto, dict) or not bruto:
        raise ValueError("'extractores' debe ser un bloque con al menos un extractor")
    extractores = {str(nombre): _extractor(str(nombre), valor) for nombre, valor in bruto.items()}
    extractor = _texto(config["extractor"], "extractor")
    if extractor not in extractores:
        raise ValueError(f"extractor: {extractor!r} no está en 'extractores' (hay: "
                         f"{', '.join(extractores)})")  # fmt: skip
    extraccion = _bloque(config["extraccion"], "extraccion", _EXTRACCION)
    datos = _bloque(config["datos"], "datos", _DATOS)
    salida = _bloque(config["salida"], "salida", _SALIDA)
    smoke = _bloque(config["smoke"], "smoke", _SMOKE)
    semilla = _entero(config["semilla"], "semilla", 0)
    return ConfigRevisorA(
        extractores=extractores,
        extractor=extractor,
        batch_size=_entero(extraccion["batch_size"], "extraccion.batch_size", 1),
        num_workers=_entero(extraccion["num_workers"], "extraccion.num_workers", 0),
        dispositivo=_opcion(extraccion["dispositivo"], "extraccion.dispositivo", DISPOSITIVOS),
        carpeta_caracteristicas=_ruta_relativa(extraccion["carpeta"], "extraccion.carpeta"),
        clasificador=_clasificador(config["clasificador"], semilla),
        semilla=semilla,
        dataset=_ruta_relativa(datos["dataset"], "datos.dataset"),
        fuente_propia=_texto(datos["fuente_propia"], "datos.fuente_propia"),
        sobremuestreo_propio=_entero(datos["sobremuestreo_propio"], "datos.sobremuestreo_propio",
                                     1),  # fmt: skip
        salida=_ruta_relativa(salida["carpeta"], "salida.carpeta"),
        smoke_recortes_publicos=_entero(smoke["recortes_publicos"], "smoke.recortes_publicos", 1),
        validacion_cruzada=_validacion_cruzada(config["validacion_cruzada"]),
    )
