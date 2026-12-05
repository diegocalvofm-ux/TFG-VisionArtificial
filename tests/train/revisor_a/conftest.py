"""Fixtures de las pruebas del revisor A.

Se reutiliza el dataset sintético de las pruebas de la etapa 2 (``tests/train/etapa2/conftest.py``):
así el revisor A y la v2-04 se prueban con las mismas tablas. Se carga por su ruta, porque
``tests`` no es un paquete instalable.

El extractor simulado sustituye a timm: una red diminuta con pesos fijos (semilla), que da siempre
el mismo vector para la misma imagen. Nada descarga pesos ni usa imágenes reales.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_RUTA = Path(__file__).resolve().parents[1] / "etapa2" / "conftest.py"
_spec = importlib.util.spec_from_file_location("conftest_etapa2_para_revisor_a", _RUTA)
etapa2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(etapa2)


def crear_extractor_simulado(extractor, dispositivo: str):
    """Sustituye a ``crear_extractor_timm``: convolución + media global, 4 números por imagen.

    Usa el lado del extractor pedido (32 px si no se pide ninguno). torch se importa aquí dentro
    para que las pruebas que no lo usan no lo necesiten.
    """
    import torch
    from torch import nn

    from src.train.revisor_a.extraer import ExtractorCargado

    torch.manual_seed(0)
    red = nn.Sequential(nn.Conv2d(3, 4, 3, stride=2, padding=1), nn.ReLU(),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten()).eval()  # fmt: skip
    red.requires_grad_(False)
    lado = 32 if extractor is None else extractor.lado
    return ExtractorCargado(red, lado=lado, media=(0.5, 0.5, 0.5), desv=(0.5, 0.5, 0.5),
                            interpolacion="bicubic", dim=4, dispositivo=dispositivo)  # fmt: skip


@pytest.fixture(scope="session")
def sinteticos():
    """Las funciones del conftest de la etapa 2 (filas, dataset, YAML) y el extractor simulado."""
    return SimpleNamespace(
        filas=etapa2.filas_sinteticas,
        escribir_dataset=etapa2.escribir_dataset,
        escribir_config_etapa2=etapa2.escribir_config_en,
        extractor=crear_extractor_simulado,
    )
