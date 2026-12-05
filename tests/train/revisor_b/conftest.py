"""Fixtures de las pruebas del revisor B.

El extractor simulado sustituye a timm: dos convoluciones diminutas con pesos fijos (semilla)
que imitan a layer2 y layer3 (dos rejillas, la segunda a la mitad de resolución). Da siempre las
mismas características para la misma imagen. Nada descarga pesos ni usa imágenes reales.
"""

import pytest


def crear_extractor_simulado(extractor, dispositivo: str, vecindario: int):
    """Sustituye a ``crear_extractor_parches``: lado 32, rejillas de 16 x 16 y 8 x 8."""
    import torch
    from torch import nn

    from src.train.revisor_b.extractor import ExtractorParches

    class _Red(nn.Module):
        def __init__(self):
            super().__init__()
            self.capa1 = nn.Conv2d(3, 3, 3, stride=2, padding=1)
            self.capa2 = nn.Conv2d(3, 2, 3, stride=2, padding=1)

        def forward_intermediates(self, x, indices, intermediates_only=True):
            primera = torch.relu(self.capa1(x))
            return [primera, torch.relu(self.capa2(primera))]

    torch.manual_seed(0)
    red = _Red().eval().requires_grad_(False)
    return ExtractorParches(red, capas=(2, 3), lado=32, media=(0.5, 0.5, 0.5),
                            desv=(0.5, 0.5, 0.5), interpolacion="bilinear",
                            vecindario=vecindario, dispositivo=dispositivo)  # fmt: skip


@pytest.fixture(scope="session")
def extractor_simulado():
    return crear_extractor_simulado
