"""Pruebas del núcleo de PatchCore (src/train/revisor_b/patchcore.py), solo con numpy."""

import numpy as np
import pytest

from src.train.revisor_b.patchcore import (
    OpcionesPatchCore,
    construir_banco,
    coreset_kcenter,
    distancias_vecino,
    puntuar,
)


def _tres_grupos(semilla: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """30 puntos en 3 grupos muy separados (radio 0,1; centros a 100 de distancia)."""
    generador = np.random.default_rng(semilla)
    centros = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0]])
    grupo = np.repeat(np.arange(3), 10)
    puntos = centros[grupo] + generador.uniform(-0.1, 0.1, size=(30, 3))
    return puntos.astype(np.float32), grupo


@pytest.mark.parametrize("dim_proyeccion", [None, 2, 128])
def test_coreset_elige_un_punto_de_cada_grupo_y_cubre_el_conjunto(dim_proyeccion):
    puntos, grupo = _tres_grupos()
    elegidos = coreset_kcenter(puntos, 0.10, dim_proyeccion, semilla=3)  # 10 % de 30 = 3
    assert len(elegidos) == 3 and len(set(elegidos)) == 3
    assert sorted(grupo[elegidos]) == [0, 1, 2]
    # Cobertura: todo punto queda a menos de 1 (radio de un grupo) de algún elegido.
    assert distancias_vecino(puntos, puntos[elegidos]).max() < 1.0


def test_coreset_misma_semilla_mismo_resultado_y_proporcion_1_todos():
    puntos, _ = _tres_grupos()
    a = coreset_kcenter(puntos, 0.2, 2, semilla=7)
    b = coreset_kcenter(puntos, 0.2, 2, semilla=7)
    assert list(a) == list(b) and len(a) == 6
    assert sorted(coreset_kcenter(puntos, 1.0, None, semilla=0)) == list(range(30))
    assert len(coreset_kcenter(puntos[:3], 0.01, None, semilla=0)) == 1  # al menos uno


def test_distancia_al_vecino_mas_cercano_con_numeros_conocidos():
    banco = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32)
    consulta = np.array([[3.0, 4.0], [10.0, 0.0], [7.0, 4.0], [-6.0, -8.0]], dtype=np.float32)
    distancias = distancias_vecino(consulta, banco, lote=2)  # lotes de 2: el resultado no cambia
    assert distancias == pytest.approx([5.0, 0.0, 5.0, 10.0], abs=1e-4)


def test_puntuacion_de_imagen_es_el_maximo_de_sus_parches():
    opciones = OpcionesPatchCore(vecindario=3, proporcion=1.0, dim_proyeccion=None, semilla=0,
                                 lote=16)  # fmt: skip
    normales = np.zeros((2, 2, 2, 2), dtype=np.float32)  # todos los parches en el origen
    banco = construir_banco(normales, ["LI-001"], opciones)
    assert banco.n_original == 8 and banco.parches.shape[1] == 2
    prueba = np.zeros((1, 2, 2, 2), dtype=np.float32)
    prueba[0, 1, 0] = [3.0, 4.0]  # un parche a distancia 5
    prueba[0, 0, 1] = [1.0, 0.0]  # otro a distancia 1
    imagen, mapas = puntuar(banco, prueba)
    assert mapas.shape == (1, 2, 2)
    assert mapas[0] == pytest.approx(np.array([[0.0, 1.0], [5.0, 0.0]]), abs=1e-4)
    assert imagen[0] == pytest.approx(5.0, abs=1e-4)


def test_banco_con_coreset_y_sus_datos():
    puntos, _ = _tres_grupos()
    mapas = puntos.reshape(3, 2, 5, 3)  # 3 fotos de 2 x 5 parches
    opciones = OpcionesPatchCore(3, 0.10, None, 1, 64)
    banco = construir_banco(mapas, ["LB-002", "LB-001"], opciones)
    assert banco.n_original == 30 and len(banco.parches) == 3 and banco.dim == 3
    assert banco.lechugas == ("LB-001", "LB-002") and banco.fotos == 3
    with pytest.raises(ValueError, match="ninguna foto"):
        construir_banco(np.zeros((0, 2, 2, 3), dtype=np.float32), [], opciones)
