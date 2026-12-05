"""Pruebas de las características de parche (src/train/revisor_b/extractor.py)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.train.revisor_b.extractor import (  # noqa: E402
    ExtractorParches,
    agregar_capas,
    caracteristicas_parche,
    recorte_cuadrado,
)


def test_agregacion_local_3x3_y_union_de_capas():
    fina = torch.ones(1, 2, 4, 4)
    gruesa = torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2)
    unidas = agregar_capas([fina, gruesa], vecindario=3)
    assert tuple(unidas.shape) == (1, 4, 4, 3)  # rejilla de la primera, 2 + 1 canales
    # Media 3x3 con relleno de ceros: en el centro 9/9, en una esquina 4/9, en un borde 6/9.
    assert unidas[0, 1, 1, 0].item() == pytest.approx(1.0)
    assert unidas[0, 0, 0, 0].item() == pytest.approx(4 / 9)
    assert unidas[0, 0, 1, 1].item() == pytest.approx(6 / 9)
    sin_agregar = agregar_capas([fina], vecindario=1)
    assert torch.equal(sin_agregar[0, :, :, 0], torch.ones(4, 4))


def test_caracteristicas_con_el_extractor_simulado(extractor_simulado):
    extractor = extractor_simulado(None, "cpu", 3)
    imagenes = [np.full((40, 60, 3), v, dtype=np.uint8) for v in (10, 200, 10)]
    mapas = caracteristicas_parche(extractor, imagenes, tamano_lote=2)
    assert mapas.shape == (3, 16, 16, 5) and mapas.dtype == np.float32
    assert np.allclose(mapas[0], mapas[2]) and not np.allclose(mapas[0], mapas[1])
    cuadrado = recorte_cuadrado(extractor, imagenes[1])
    assert cuadrado.shape == (32, 32, 3) and cuadrado.dtype == np.uint8
    assert tuple(cuadrado[0, 0]) == (128, 128, 128)  # relleno = color medio del modelo
    assert tuple(cuadrado[16, 16]) == (200, 200, 200)


@pytest.mark.slow
def test_wide_resnet_sin_pesos_da_28x28x1536():
    """Con la arquitectura real de timm (sin descargar pesos): layer2 + layer3 a 224 px."""
    timm = pytest.importorskip("timm")
    modelo = timm.create_model("wide_resnet50_2.tv_in1k", pretrained=False)
    assert modelo.pretrained_cfg["license"] == "bsd-3-clause"
    modelo.prune_intermediate_layers([2, 3], prune_head=True)
    extractor = ExtractorParches(modelo.eval(), (2, 3), 224, (0.485, 0.456, 0.406),
                                 (0.229, 0.224, 0.225), "bilinear", 3, "cpu")  # fmt: skip
    mapas = caracteristicas_parche(extractor, [np.zeros((300, 200, 3), dtype=np.uint8)])
    assert mapas.shape == (1, 28, 28, 1536)
