"""Pruebas de src/train/revisor_a/cache.py: guardar y leer los vectores con la huella.

Sin torch: los vectores son matrices de numpy inventadas.
"""

import json

import numpy as np
import pytest

from src.experimentos.privacidad import contiene_ruta_absoluta
from src.train.revisor_a import cache
from src.train.revisor_a.cache import escribir_cache, leer_cache, nombre_cache

IDS = ["propio_000002", "yssp_000001", "propio_000001", "phs_000007"]


@pytest.fixture
def recortes(tmp_path):
    ruta = tmp_path / "etapa2_v2" / "recortes.csv"
    ruta.parent.mkdir()
    ruta.write_text("recorte_id\n" + "\n".join(IDS) + "\n", encoding="utf-8")
    return ruta


def _vectores() -> np.ndarray:
    return np.arange(len(IDS) * 3, dtype=np.float32).reshape(len(IDS), 3) / 10


def _escribir(carpeta, recortes, vectores=None, ids=IDS, meta=None):
    return escribir_cache(carpeta, "modelo_518px", _vectores() if vectores is None else vectores,
                          ids, recortes, meta or {"modelo": "m", "lado": 518})  # fmt: skip


def test_el_nombre_lleva_el_modelo_el_lado_y_el_smoke():
    assert nombre_cache("vit_small_patch14_dinov2.lvd142m", 518, smoke=False) == (
        "vit_small_patch14_dinov2.lvd142m_518px")
    assert nombre_cache("vit_small_patch14_dinov2.lvd142m", 224, smoke=True) == (
        "vit_small_patch14_dinov2.lvd142m_224px.smoke")


def test_escribir_y_leer_conserva_el_orden_y_los_vectores(tmp_path, recortes):
    carpeta = tmp_path / "caracteristicas"
    _escribir(carpeta, recortes)

    leida = leer_cache(carpeta, "modelo_518px", recortes)

    assert leida.recorte_ids == IDS
    np.testing.assert_array_equal(leida.vectores, _vectores())
    assert leida.vectores.dtype == np.float32
    assert leida.meta["huella_recortes"] == cache.huella_archivo(recortes)
    assert leida.meta["n"] == len(IDS) and leida.meta["dim"] == 3
    assert leida.meta["modelo"] == "m"
    filas = (carpeta / "modelo_518px.csv").read_text(encoding="utf-8").splitlines()
    assert filas == ["posicion,recorte_id", *(f"{i},{r}" for i, r in enumerate(IDS))]
    assert not list(carpeta.glob("*.tmp"))  # los temporales se renombran


def test_filas_devuelve_los_vectores_en_el_orden_pedido(tmp_path, recortes):
    _escribir(tmp_path, recortes)
    leida = leer_cache(tmp_path, "modelo_518px", recortes)
    pedidos = ["phs_000007", "propio_000002", "phs_000007"]
    np.testing.assert_array_equal(leida.filas(pedidos), _vectores()[[3, 0, 3]])
    with pytest.raises(ValueError, match="no_esta_000001"):
        leida.filas(["propio_000001", "no_esta_000001"])
    assert leida.contiene(["propio_000001", "no"]) == [True, False]


def test_si_recortes_csv_cambia_la_huella_no_coincide_y_da_error(tmp_path, recortes):
    _escribir(tmp_path, recortes)
    recortes.write_text(recortes.read_text(encoding="utf-8") + "phs_000008\n", encoding="utf-8")
    with pytest.raises(ValueError, match="huella"):
        leer_cache(tmp_path, "modelo_518px", recortes)


def test_npy_y_csv_de_distinta_longitud_dan_error(tmp_path, recortes):
    _escribir(tmp_path, recortes)
    np.save(tmp_path / "modelo_518px.npy", _vectores()[:2])
    with pytest.raises(ValueError, match="filas"):
        leer_cache(tmp_path, "modelo_518px", recortes)


def test_ids_repetidos_o_longitudes_distintas_al_escribir_dan_error(tmp_path, recortes):
    with pytest.raises(ValueError, match="repetid"):
        _escribir(tmp_path, recortes, ids=[IDS[0], *IDS[:3]])
    with pytest.raises(ValueError, match="filas"):
        _escribir(tmp_path, recortes, vectores=_vectores()[:3])
    assert not list(tmp_path.glob("modelo_518px*"))


def test_sin_cache_el_error_dice_como_crearla(tmp_path, recortes):
    with pytest.raises(FileNotFoundError, match="src.train.revisor_a.extraer"):
        leer_cache(tmp_path, "modelo_518px", recortes)


def test_meta_sin_rutas_absolutas(tmp_path, recortes):
    _escribir(tmp_path, recortes, meta={"modelo": "m", "lado": 518, "nota": "sin rutas"})
    texto = (tmp_path / "modelo_518px.json").read_text(encoding="utf-8")
    assert not contiene_ruta_absoluta(texto)
    with pytest.raises(ValueError, match="ruta"):
        _escribir(tmp_path, recortes, meta={"origen": str(tmp_path / "x.jpg")})
    assert json.loads(texto)["nota"] == "sin rutas"
