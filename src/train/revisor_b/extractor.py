"""Características de parche del revisor B: extractor congelado de timm + agregación local.

Qué hace, en lenguaje llano (sección 3.1 del artículo de PatchCore):

1. Carga el modelo de timm con sus pesos preentrenados, congelado, y le quita lo que no se usa
   (las capas más profundas que la última pedida y el clasificador): ``prune_intermediate_layers``.
2. Cada recorte se encaja sin deformar en el cuadrado del lado del YAML (``cuadrar``, relleno =
   color medio) y se normaliza con la media y desviación del modelo: es la transformación del
   revisor A (``transformacion_extractor``).
3. Se sacan las capas intermedias pedidas (``forward_intermediates``): con WideResNet-50-2 a
   224 px, layer2 da una rejilla de 28 x 28 vectores de 512 números y layer3 una de 14 x 14 de
   1024. Cada vector describe un trozo de la imagen (un *parche*).
4. **Agregación local**: cada vector se sustituye por la media de su vecindario 3 x 3 (un
   ``avg_pool2d`` con paso 1). Así cada parche "ve" un poco más alrededor sin perder resolución.
5. Las capas se llevan a la rejilla de la primera (layer3 se reescala a 28 x 28, bilineal) y se
   concatenan: 28 x 28 parches de 1536 números.

Con DINOv2 (ViT) la capa es un bloque del transformer: ``forward_intermediates`` devuelve ya la
rejilla de tokens de parche (sin el token CLS ni los de registro).
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src.train.etapa2.aumentos import a_tensor_rgb, cuadrar
from src.train.revisor_a.extraer import INTERPOLACIONES, transformacion_extractor
from src.train.revisor_b.config import ExtractorB


@dataclass
class ExtractorParches:
    """El extractor listo para usar y el preprocesado que espera.

    ``lado``, ``media``, ``desv`` e ``interpolacion`` tienen los mismos nombres que en el revisor A
    para poder usar su ``transformacion_extractor``. ``modelo.forward_intermediates`` recibe un
    lote normalizado y devuelve una lista de mapas (n, canales, alto, ancho), uno por capa.
    """

    modelo: torch.nn.Module
    capas: tuple[int, ...]
    lado: int
    media: tuple[float, float, float]
    desv: tuple[float, float, float]
    interpolacion: str
    vecindario: int
    dispositivo: str


def crear_extractor_parches(extractor: ExtractorB, dispositivo: str,
                            vecindario: int) -> ExtractorParches:  # fmt: skip
    """Carga el modelo de timm preentrenado, congelado y recortado a las capas pedidas.

    En lenguaje llano: la licencia y la interpolación de ``pretrained_cfg`` (la "ficha" del modelo
    en timm) tienen que ser las de ``EXTRACTORES_B``: si timm cambiara de pesos por debajo, se
    para. La primera vez descarga los pesos a la caché del usuario (no al repositorio).

    Errores: ``ImportError`` sin timm; ``ValueError`` si la ficha no es la esperada.
    """
    import timm
    from timm.data import resolve_data_config

    adicional = {"img_size": extractor.lado} if extractor.tipo == "vit" else {}
    modelo = timm.create_model(extractor.timm, pretrained=True, **adicional)
    ficha = modelo.pretrained_cfg
    if ficha.get("license") != extractor.licencia:
        raise ValueError(f"{extractor.timm}: la licencia de su pretrained_cfg es "
                         f"{ficha.get('license')!r} y EXTRACTORES_B dice {extractor.licencia!r}: "
                         "revisa src/train/revisor_b/config.py")  # fmt: skip
    modelo.prune_intermediate_layers(list(extractor.capas), prune_head=True)
    modelo.eval().requires_grad_(False).to(dispositivo)
    datos = resolve_data_config({}, model=modelo)
    interpolacion = datos.get("interpolation")
    if interpolacion != extractor.interpolacion or interpolacion not in INTERPOLACIONES:
        raise ValueError(f"{extractor.timm}: interpolación {interpolacion!r} en timm y "
                         f"{extractor.interpolacion!r} en EXTRACTORES_B")  # fmt: skip
    return ExtractorParches(modelo, extractor.capas, extractor.lado, tuple(datos["mean"]),
                            tuple(datos["std"]), interpolacion, vecindario,
                            dispositivo)  # fmt: skip


def agregar_capas(capas: list[torch.Tensor], vecindario: int) -> torch.Tensor:
    """Agregación local y unión de capas: lista de (n, c_i, h_i, w_i) → (n, h_0, w_0, Σ c_i).

    En lenguaje llano: a cada capa, media de cada vecindario ``vecindario`` x ``vecindario`` con
    paso 1 (la rejilla no cambia de tamaño; en los bordes se rellena con ceros, como el código
    oficial); después todas se reescalan (bilineal) a la rejilla de la primera y se concatenan.
    """
    alto, ancho = capas[0].shape[-2:]
    unidas = []
    for capa in capas:
        capa = F.avg_pool2d(capa.float(), vecindario, stride=1, padding=vecindario // 2)
        if capa.shape[-2:] != (alto, ancho):
            capa = F.interpolate(capa, size=(alto, ancho), mode="bilinear", align_corners=False)
        unidas.append(capa)
    return torch.cat(unidas, dim=1).permute(0, 2, 3, 1).contiguous()


@torch.no_grad()
def caracteristicas_parche(extractor: ExtractorParches, imagenes_bgr: list[np.ndarray],
                           tamano_lote: int = 16) -> np.ndarray:  # fmt: skip
    """Características de parche de imágenes BGR en memoria: (n, alto, ancho, dim) float32."""
    transformacion = transformacion_extractor(extractor)
    partes = []
    for inicio in range(0, len(imagenes_bgr), tamano_lote):
        lote = torch.stack([transformacion(a_tensor_rgb(imagen))
                            for imagen in imagenes_bgr[inicio : inicio + tamano_lote]])  # fmt: skip
        capas = extractor.modelo.forward_intermediates(
            lote.to(extractor.dispositivo), indices=list(extractor.capas), intermediates_only=True)
        partes.append(agregar_capas(list(capas), extractor.vecindario).cpu().numpy())
    if not partes:
        raise ValueError("no hay imágenes de las que sacar características")
    return np.concatenate(partes).astype(np.float32, copy=False)


def recorte_cuadrado(extractor: ExtractorParches, imagen_bgr: np.ndarray) -> np.ndarray:
    """El recorte tal como lo ve el extractor (encajado en el cuadrado), en BGR ``uint8``.

    Sirve para dibujar el mapa de calor encima: el mapa cubre exactamente este cuadrado.
    """
    relleno = tuple(round(m * 255) for m in extractor.media)
    cuadrado = cuadrar(a_tensor_rgb(imagen_bgr), extractor.lado, relleno,
                       INTERPOLACIONES[extractor.interpolacion])  # fmt: skip
    rgb = cuadrado.permute(1, 2, 0).numpy()
    return np.ascontiguousarray(rgb[:, :, ::-1])
