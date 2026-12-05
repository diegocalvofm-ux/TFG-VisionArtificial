"""Extracción de los vectores del revisor A: una vez, para todos los recortes, y a disco.

Uso (desde la raíz del repositorio):
    python -m src.train.revisor_a.extraer --config configs/train/revisor_a.yaml \
        [--extractor dinov2_s14|siglip2_b16] [--smoke]

Qué hace, en lenguaje llano:

1. Carga el extractor de timm con sus pesos preentrenados y SIN su clasificador
   (``num_classes=0``): lo que devuelve es el vector de características. Lo deja congelado
   (``eval`` y sin gradientes).
2. Lee ``recortes.csv`` (``leer_recortes``: valida la tabla, comprueba las imágenes y quita las
   filas sin ningún grupo visible, que no se usan nunca).
3. Cada recorte se encaja en el cuadrado del modelo sin deformarlo ni cortarlo (``cuadrar``, como
   EfficientNet), con la resolución, la interpolación y la media/desviación de la config de timm
   de ESE modelo, y sin aumentos. Va por lotes, con barra de progreso, en CPU o GPU.
4. Guarda la caché (``cache.py``): la matriz de vectores, el orden de ``recorte_id`` y cómo se
   hizo, con la huella de ``recortes.csv`` y el tiempo de extracción.

¿Por qué extraer una vez para todos los pliegues no es una fuga? El extractor no se entrena ni ve
ninguna etiqueta: es una función fija (pesos de ImageNet/LVD/WebLI) que se aplica igual a cada
imagen. El vector de un recorte de prueba sale igual se calcule antes o después de repartir los
pliegues. Lo que sí aprende de los datos (la estandarización y el clasificador) se ajusta dentro
de cada pliegue, solo con su train (``clasificador.py`` y ``cv.py``).

``--smoke``: todas las propias y ``smoke.recortes_publicos`` públicas, en una caché ``.smoke``
aparte (para probar en local en minutos).
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from src.data.schema import GROUPS
from src.experimentos.privacidad import mostrar, sanear
from src.train.entorno import versiones_paquetes
from src.train.etapa2.aumentos import Cuadrar, DatasetRecortes, a_tensor_rgb
from src.train.etapa2.datos import leer_recortes, subconjunto
from src.train.etapa2.entrenar import resolver_dispositivo
from src.train.revisor_a.cache import escribir_cache, nombre_cache
from src.train.revisor_a.config import ConfigRevisorA, Extractor, cargar_config_revisor_a

RAIZ = Path(__file__).resolve().parents[3]
CONFIG_POR_DEFECTO = RAIZ / "configs" / "train" / "revisor_a.yaml"
INTERPOLACIONES = {
    "bilinear": v2.InterpolationMode.BILINEAR,
    "bicubic": v2.InterpolationMode.BICUBIC,
    "nearest": v2.InterpolationMode.NEAREST,
}


@dataclass
class ExtractorCargado:
    """El extractor listo para usar y el preprocesado que espera.

    ``modelo`` recibe un lote (n, 3, lado, lado) ya normalizado y devuelve (n, ``dim``).
    """

    modelo: torch.nn.Module
    lado: int
    media: tuple[float, float, float]
    desv: tuple[float, float, float]
    interpolacion: str  # bilinear | bicubic | nearest (la de la config de timm)
    dim: int
    dispositivo: str


def crear_extractor_timm(extractor: Extractor, dispositivo: str) -> ExtractorCargado:
    """Carga el modelo de timm preentrenado, sin clasificador y congelado.

    En lenguaje llano: ``num_classes=0`` quita la capa final, así que el modelo devuelve su
    vector (el "pooled": el token CLS en DINOv2 y la cabeza de atención en SigLIP 2). Si el YAML
    pide otra resolución, timm adapta los "pos-embeddings" (la posición de cada parche) al
    cargarlo. La media, la desviación y la interpolación salen de la config de datos del modelo
    (``resolve_data_config``): son las que se usaron al preentrenarlo.

    Error (``ImportError``) si no está timm. La primera vez descarga los pesos de Hugging Face a
    la caché del usuario (no al repositorio).
    """
    import timm
    from timm.data import resolve_data_config

    adicional = {} if extractor.resolucion is None else {"img_size": extractor.resolucion}
    modelo = timm.create_model(extractor.timm, pretrained=True, num_classes=0, **adicional)
    modelo.eval().requires_grad_(False).to(dispositivo)
    datos = resolve_data_config({}, model=modelo)
    lado = extractor.lado
    if extractor.resolucion is None and int(datos["input_size"][-1]) != lado:
        raise ValueError(
            f"{extractor.timm}: la config de timm dice {datos['input_size'][-1]} px y "
            f"EXTRACTORES dice {lado}: revisa src/train/revisor_a/config.py"
        )
    interpolacion = datos.get("interpolation", "bicubic")
    if interpolacion not in INTERPOLACIONES:
        raise ValueError(f"{extractor.timm}: interpolación {interpolacion!r} no prevista")
    return ExtractorCargado(modelo, lado, tuple(datos["mean"]), tuple(datos["std"]),
                            interpolacion, int(modelo.num_features), dispositivo)  # fmt: skip


def transformacion_extractor(extractor: ExtractorCargado) -> v2.Compose:
    """Encajar sin deformar (relleno = color medio del modelo) y normalizar. Sin aumentos.

    Es la transformación de evaluación de EfficientNet (``transformacion_eval``) con lo propio
    de cada modelo: su lado, su interpolación y su media/desviación.
    """
    relleno = tuple(round(m * 255) for m in extractor.media)
    return v2.Compose([
        Cuadrar(extractor.lado, relleno, INTERPOLACIONES[extractor.interpolacion]),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(extractor.media, extractor.desv),
    ])  # fmt: skip


@torch.no_grad()
def _pasar(extractor: ExtractorCargado, lote: torch.Tensor) -> np.ndarray:
    salida = extractor.modelo(lote.to(extractor.dispositivo))
    return salida.float().cpu().numpy().astype(np.float32)


def vectores_de_imagenes(extractor: ExtractorCargado, imagenes: list[np.ndarray],
                         tamano_lote: int = 32) -> np.ndarray:  # fmt: skip
    """Vectores de imágenes BGR ya en memoria (los recortes del pipeline), en su orden."""
    if not imagenes:
        return np.zeros((0, extractor.dim), dtype=np.float32)
    transformacion = transformacion_extractor(extractor)
    partes = []
    for inicio in range(0, len(imagenes), tamano_lote):
        lote = torch.stack([transformacion(a_tensor_rgb(imagen))
                            for imagen in imagenes[inicio : inicio + tamano_lote]])  # fmt: skip
        partes.append(_pasar(extractor, lote))
    return np.concatenate(partes)


def extraer_vectores(extractor: ExtractorCargado, rutas: list[Path], *, batch_size: int,
                     num_workers: int, barra: bool = True) -> np.ndarray:  # fmt: skip
    """Vectores de los recortes de ``rutas``, en ese orden: matriz (len(rutas), dim) float32.

    En lenguaje llano: un ``DataLoader`` sin barajar lee y transforma las imágenes por lotes
    (en ``num_workers`` procesos) y el extractor las convierte en vectores. Cada lote trae la
    posición de sus imágenes, y el vector se coloca en esa fila: el orden no depende de los
    procesos.
    """
    salida = np.zeros((len(rutas), extractor.dim), dtype=np.float32)
    objetivos = np.full((len(rutas), len(GROUPS)), -1, dtype=np.int64)  # no se usan
    cargador = DataLoader(
        DatasetRecortes(rutas, objetivos, transformacion_extractor(extractor)),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=extractor.dispositivo == "cuda",
    )  # fmt: skip
    from tqdm.auto import tqdm

    with tqdm(total=len(rutas), unit="recorte", disable=not barra) as progreso:
        for imagenes, _, indices in cargador:
            salida[indices.numpy()] = _pasar(extractor, imagenes)
            progreso.update(len(indices))
    return salida


def ejecutar_extraccion(config: ConfigRevisorA, nombre: str | None, *, smoke: bool = False,
                        raiz: Path = RAIZ, crear_extractor=crear_extractor_timm,
                        reloj=time.perf_counter, barra: bool = True) -> dict:  # fmt: skip
    """Extrae los vectores de todos los recortes con el extractor ``nombre`` y los guarda.

    ``nombre`` es la clave del YAML (``None`` = ``extractor``). ``crear_extractor`` se puede
    sustituir al probar. Devuelve los metadatos guardados en el ``.json`` de la caché.
    """
    elegido = config.elegir_extractor(nombre)
    dataset = raiz / config.dataset
    tabla, quitadas = leer_recortes(dataset, admitir_cv=True)
    if smoke:
        propias = tabla["fuente"] == config.fuente_propia
        publicas = subconjunto(tabla[~propias], config.smoke_recortes_publicos, config.semilla)
        tabla = tabla[propias | tabla["recorte_id"].isin(set(publicas["recorte_id"]))]
    dispositivo = resolver_dispositivo(config.dispositivo)
    print(f"Extractor {elegido.nombre} ({elegido.timm}, {elegido.licencia}) en {dispositivo}",
          flush=True)  # fmt: skip
    cargado = crear_extractor(elegido, dispositivo)
    if cargado.lado != elegido.lado:
        raise ValueError(f"el extractor cargado usa {cargado.lado} px y el YAML pide "
                         f"{elegido.lado}")  # fmt: skip
    print(f"{len(tabla)} recortes a {cargado.lado} px (dimensión {cargado.dim})"
          + (" [smoke]" if smoke else ""), flush=True)  # fmt: skip

    inicio = reloj()
    vectores = extraer_vectores(cargado, list(tabla["ruta"]), batch_size=config.batch_size,
                                num_workers=config.num_workers, barra=barra)  # fmt: skip
    segundos = reloj() - inicio
    versiones = versiones_paquetes(("timm", "torch", "torchvision"))
    meta = {
        "extractor": elegido.nombre,
        "modelo": elegido.timm,
        "licencia": elegido.licencia,
        "lado": cargado.lado,
        "media": list(cargado.media),
        "desv": list(cargado.desv),
        "interpolacion": cargado.interpolacion,
        "encaje": "cuadrar (sin deformar ni cortar; relleno = color medio del modelo)",
        "dispositivo": dispositivo,
        "batch_size": config.batch_size,
        "dataset": config.dataset,
        "filas_sin_grupos_quitadas": len(quitadas),
        "smoke": smoke,
        "tiempo_extraccion_s": round(segundos, 3),
        "versiones": versiones,
    }
    carpeta = raiz / config.carpeta_caracteristicas
    nombre_archivos = nombre_cache(elegido.timm, cargado.lado, smoke=smoke)
    ruta = escribir_cache(carpeta, nombre_archivos, vectores, list(tabla["recorte_id"]),
                          dataset / "recortes.csv", meta)  # fmt: skip
    print(f"Caché guardada en {mostrar(ruta.with_suffix('.npy'), raiz)} "
          f"({len(tabla)} x {cargado.dim}) en {segundos:.1f} s", flush=True)  # fmt: skip
    return json.loads(ruta.read_text(encoding="utf-8"))


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.train.revisor_a.extraer",
        description="Calcula una vez los vectores del extractor congelado para todos los "
        "recortes y los guarda en extraccion.carpeta.",
    )
    parser.add_argument("--config", type=Path, default=CONFIG_POR_DEFECTO,
                        help="YAML del revisor A")  # fmt: skip
    parser.add_argument("--extractor", default=None,
                        help="clave de 'extractores' (por defecto, 'extractor' del YAML)")
    parser.add_argument("--smoke", action="store_true",
                        help="solo las propias y smoke.recortes_publicos públicas (caché aparte)")
    parser.add_argument("--raiz", type=Path, default=RAIZ,
                        help="raíz a la que son relativas las rutas")  # fmt: skip
    return parser


def main(argv: list[str] | None = None, **inyecciones) -> int:
    """Ejecuta la extracción. Devuelve 0 si va bien y 1 si hay un error (con mensaje saneado).

    ``inyecciones`` (``crear_extractor``, ``reloj``) se pasan a ``ejecutar_extraccion``.
    """
    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(errors="replace")
    args = crear_parser().parse_args(argv)
    try:
        config = cargar_config_revisor_a(args.config)
        ejecutar_extraccion(config, args.extractor, smoke=args.smoke, raiz=args.raiz,
                            **inyecciones)  # fmt: skip
    except (ValueError, OSError, ImportError, RuntimeError, yaml.YAMLError) as error:
        print(f"ERROR: {sanear(str(error), args.raiz)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
