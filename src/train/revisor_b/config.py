"""Configuración del revisor B (``configs/train/revisor_b.yaml``): lectura y validación.

Como en el revisor A, todo parámetro sale del YAML y un YAML mal escrito (falta una clave, sobra
una con una errata o un valor está fuera de rango) da un error que nombra la clave. Sin torch.
"""

from dataclasses import dataclass
from pathlib import Path

from src.config import load_config
from src.eval.config import _ruta_relativa
from src.train.config import DISPOSITIVOS, _entero, _opcion, _positivo, _texto
from src.train.revisor_a.config import ConfigCVRevisorA, _bloque, _validacion_cruzada
from src.train.revisor_b.patchcore import OpcionesPatchCore

# Extractores admitidos (nombre de timm con la etiqueta de los pesos). La licencia y la
# interpolación son las de su ``pretrained_cfg`` en timm 1.0.30 (al cargar el modelo se comprueba
# que siguen siendo esas). ``capas`` son los índices válidos de ``forward_intermediates`` con su
# reducción (cuántos píxeles de entrada mide un parche de esa capa):
# - WideResNet-50-2: 1 = layer1 (4), 2 = layer2 (8), 3 = layer3 (16), 4 = layer4 (32);
# - ViT-S/14 (DINOv2): cada bloque 0..11, con parches de 14 píxeles.
# Ojo: ``wide_resnet50_2`` sin etiqueta carga ``racm_in1k`` (pesos de timm), no los de torchvision
# que usa el artículo de PatchCore (``tv_in1k``): por eso se exige la etiqueta.
_CAPAS_WRN = {1: 4, 2: 8, 3: 16, 4: 32}
EXTRACTORES_B = {
    "wide_resnet50_2.tv_in1k": {"licencia": "bsd-3-clause", "tipo": "cnn",
                                "interpolacion": "bilinear", "capas": _CAPAS_WRN},
    "wide_resnet50_2.racm_in1k": {"licencia": "apache-2.0", "tipo": "cnn",
                                  "interpolacion": "bicubic", "capas": _CAPAS_WRN},
    "vit_small_patch14_dinov2.lvd142m": {"licencia": "apache-2.0", "tipo": "vit",
                                         "interpolacion": "bicubic",
                                         "capas": dict.fromkeys(range(12), 14)},
}  # fmt: skip

_RAIZ = ("extractores", "extractor", "extraccion", "patchcore", "umbral", "mapas", "semilla",
         "datos", "exp008", "salida", "validacion_cruzada")  # fmt: skip
_EXTRACTOR = ("timm", "capas", "lado")
_EXTRACCION = ("batch_size", "dispositivo")
_PATCHCORE = ("vecindario", "coreset_proporcion", "coreset_dim_proyeccion", "lote_distancias")
_UMBRAL = ("percentil",)
_MAPAS = ("sigma", "fotos_mosaico")
_DATOS = ("dataset", "fuente_propia")
_EXP008 = ("carpeta",)
_SALIDA = ("carpeta",)


@dataclass(frozen=True)
class ExtractorB:
    """Un extractor del YAML: modelo de timm, capas, lado y lo leído de su ``pretrained_cfg``."""

    nombre: str  # clave del YAML (wrn50)
    timm: str
    capas: tuple[int, ...]
    lado: int
    licencia: str
    tipo: str  # cnn | vit
    interpolacion: str


@dataclass(frozen=True)
class ConfigRevisorB:
    """Parámetros del revisor B, ya validados."""

    extractores: dict[str, ExtractorB]
    extractor: str
    batch_size: int
    dispositivo: str
    patchcore: OpcionesPatchCore
    percentil: float
    sigma: float
    fotos_mosaico: int
    semilla: int
    dataset: str
    fuente_propia: str
    exp008_carpeta: str
    salida: str
    validacion_cruzada: ConfigCVRevisorA

    def elegir_extractor(self, nombre: str | None) -> ExtractorB:
        """El extractor ``nombre`` (``None`` = el de ``extractor`` en el YAML)."""
        nombre = self.extractor if nombre is None else nombre
        if nombre not in self.extractores:
            raise ValueError(f"extractor {nombre!r} no está en 'extractores' del YAML (hay: "
                             f"{', '.join(self.extractores)})")  # fmt: skip
        return self.extractores[nombre]

    def a_diccionario(self) -> dict:
        """La configuración con la misma forma que el YAML (para guardarla y para su huella)."""
        cv, opciones = self.validacion_cruzada, self.patchcore
        return {
            "extractores": {e.nombre: {"timm": e.timm, "capas": list(e.capas), "lado": e.lado}
                            for e in self.extractores.values()},  # fmt: skip
            "extractor": self.extractor,
            "extraccion": {"batch_size": self.batch_size, "dispositivo": self.dispositivo},
            "patchcore": {
                "vecindario": opciones.vecindario,
                "coreset_proporcion": opciones.proporcion,
                "coreset_dim_proyeccion": opciones.dim_proyeccion,
                "lote_distancias": opciones.lote,
            },
            "umbral": {"percentil": self.percentil},
            "mapas": {"sigma": self.sigma, "fotos_mosaico": self.fotos_mosaico},
            "semilla": self.semilla,
            "datos": {"dataset": self.dataset, "fuente_propia": self.fuente_propia},
            "exp008": {"carpeta": self.exp008_carpeta},
            "salida": {"carpeta": self.salida},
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


def _extractor(nombre: str, valor) -> ExtractorB:
    """Un extractor del YAML: modelo admitido, capas válidas y en orden, lado múltiplo."""
    clave = f"extractores.{nombre}"
    bloque = _bloque(valor, clave, _EXTRACTOR)
    timm = bloque["timm"]
    if timm not in EXTRACTORES_B:
        raise ValueError(f"{clave}.timm: {timm!r} no está admitido; válidos (licencia de los pesos "
                         f"comprobada): {', '.join(EXTRACTORES_B)}")  # fmt: skip
    datos = EXTRACTORES_B[timm]
    capas = bloque["capas"]
    validas = datos["capas"]
    if (not isinstance(capas, list) or not capas
            or any(isinstance(c, bool) or c not in validas for c in capas)
            or capas != sorted(set(capas))):  # fmt: skip
        raise ValueError(f"{clave}.capas: lista creciente y sin repetir de índices de "
                         f"{', '.join(map(str, validas))} (llegó {capas!r})")  # fmt: skip
    reduccion = max(validas[c] for c in capas)
    lado = _entero(bloque["lado"], f"{clave}.lado", reduccion)
    if lado % reduccion:
        raise ValueError(f"{clave}.lado: debe ser múltiplo de {reduccion} (el tamaño del parche "
                         f"de la capa más profunda); llegó {lado}")  # fmt: skip
    return ExtractorB(nombre, timm, tuple(capas), lado, datos["licencia"], datos["tipo"],
                      datos["interpolacion"])  # fmt: skip


def _numero(valor, clave: str) -> float:
    if isinstance(valor, bool) or not isinstance(valor, int | float):
        raise ValueError(f"{clave}: debe ser un número (llegó {valor!r})")
    return float(valor)


def _patchcore(valor, semilla: int) -> OpcionesPatchCore:
    clave = "patchcore"
    bloque = _bloque(valor, clave, _PATCHCORE)
    vecindario = _entero(bloque["vecindario"], f"{clave}.vecindario", 1)
    if vecindario % 2 == 0:
        raise ValueError(f"{clave}.vecindario: debe ser impar (3 = 3x3); llegó {vecindario}")
    proporcion = _positivo(bloque["coreset_proporcion"], f"{clave}.coreset_proporcion")
    if proporcion > 1:
        raise ValueError(f"{clave}.coreset_proporcion: debe estar en (0, 1]; llegó {proporcion}")
    dim = bloque["coreset_dim_proyeccion"]
    if dim is not None:
        dim = _entero(dim, f"{clave}.coreset_dim_proyeccion", 1)
    return OpcionesPatchCore(
        vecindario=vecindario,
        proporcion=float(proporcion),
        dim_proyeccion=dim,
        semilla=semilla,
        lote=_entero(bloque["lote_distancias"], f"{clave}.lote_distancias", 1),
    )


def cargar_config_revisor_b(ruta: str | Path) -> ConfigRevisorB:
    """Lee y valida el YAML del revisor B.

    En lenguaje llano: abre el YAML, comprueba que están todas las secciones y claves (y ninguna
    de más), que cada extractor es uno de licencia comprobada con capas válidas y un lado múltiplo
    del parche de su capa más profunda, que los números están en rango (proporción del coreset en
    (0, 1], percentil en (0, 100), vecindario impar...) y que las rutas son relativas. Si algo
    falla, el error nombra la clave (por ejemplo ``patchcore.coreset_proporcion``).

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
    umbral = _bloque(config["umbral"], "umbral", _UMBRAL)
    mapas = _bloque(config["mapas"], "mapas", _MAPAS)
    datos = _bloque(config["datos"], "datos", _DATOS)
    exp008 = _bloque(config["exp008"], "exp008", _EXP008)
    salida = _bloque(config["salida"], "salida", _SALIDA)
    semilla = _entero(config["semilla"], "semilla", 0)
    percentil = _numero(umbral["percentil"], "umbral.percentil")
    if not 0 < percentil < 100:
        raise ValueError(f"umbral.percentil: debe estar en (0, 100); llegó {percentil}")
    sigma = _numero(mapas["sigma"], "mapas.sigma")
    if sigma < 0:
        raise ValueError(f"mapas.sigma: debe ser >= 0 (0 = sin suavizar); llegó {sigma}")
    return ConfigRevisorB(
        extractores=extractores,
        extractor=extractor,
        batch_size=_entero(extraccion["batch_size"], "extraccion.batch_size", 1),
        dispositivo=_opcion(extraccion["dispositivo"], "extraccion.dispositivo", DISPOSITIVOS),
        patchcore=_patchcore(config["patchcore"], semilla),
        percentil=umbral["percentil"],
        sigma=mapas["sigma"],
        fotos_mosaico=_entero(mapas["fotos_mosaico"], "mapas.fotos_mosaico", 1),
        semilla=semilla,
        dataset=_ruta_relativa(datos["dataset"], "datos.dataset"),
        fuente_propia=_texto(datos["fuente_propia"], "datos.fuente_propia"),
        exp008_carpeta=_ruta_relativa(exp008["carpeta"], "exp008.carpeta"),
        salida=_ruta_relativa(salida["carpeta"], "salida.carpeta"),
        validacion_cruzada=_validacion_cruzada(config["validacion_cruzada"]),
    )
