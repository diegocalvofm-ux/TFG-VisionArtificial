"""Pruebas de src/train/revisor_a/extraer.py con un extractor simulado (sin timm ni pesos).

El extractor simulado es una red diminuta con pesos fijos (semilla): da siempre el mismo vector
para la misma imagen, que es lo único que importa aquí. Las imágenes son las del dataset
sintético de la etapa 2.
"""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")

from src.experimentos.privacidad import contiene_ruta_absoluta  # noqa: E402
from src.pipeline.imagenes import leer_imagen  # noqa: E402
from src.train.revisor_a import extraer  # noqa: E402
from src.train.revisor_a.cache import leer_cache, nombre_cache  # noqa: E402
from src.train.revisor_a.config import cargar_config_revisor_a  # noqa: E402
from src.train.revisor_a.extraer import (  # noqa: E402
    ejecutar_extraccion,
    extraer_vectores,
    transformacion_extractor,
    vectores_de_imagenes,
)

YAML_REPO = extraer.RAIZ / "configs" / "train" / "revisor_a.yaml"


def preparar(raiz, sinteticos, cambios: dict | None = None):
    """Dataset sintético en ``raiz`` y el YAML del repositorio apuntando a él."""
    sinteticos.escribir_dataset(raiz / "data" / "processed" / "etapa2_v2")
    config = yaml.safe_load(YAML_REPO.read_text(encoding="utf-8"))
    config["extraccion"].update(batch_size=3, num_workers=0, dispositivo="cpu")
    config["smoke"]["recortes_publicos"] = 5
    config["extractores"]["dinov2_s14"]["resolucion"] = 28  # pequeño: múltiplo de 14
    config["extractores"]["siglip2_b16"]["resolucion"] = 32
    for clave, valor in (cambios or {}).items():
        seccion, nombre = clave.split(".")
        config[seccion][nombre] = valor
    ruta = raiz / "revisor_a.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return ruta


def test_la_transformacion_encaja_sin_cortar_y_normaliza_con_la_media_del_modelo(sinteticos):
    cargado = sinteticos.extractor(None, "cpu")
    transformacion = transformacion_extractor(cargado)
    imagen = torch.full((3, 20, 40), 255, dtype=torch.uint8)  # blanca y el doble de ancha

    salida = transformacion(imagen)

    assert salida.shape == (3, 32, 32) and salida.dtype == torch.float32
    # Lo blanco: (1 - 0.5) / 0.5 = 1. El relleno es la media del modelo (128 ≈ 0.5): ≈ 0.
    assert torch.allclose(salida[:, 8:24, :], torch.ones(1))
    assert salida[:, :8, :].abs().max() < 0.01 and salida[:, 24:, :].abs().max() < 0.01
    assert "bicubic" in repr(transformacion)


def test_extraer_por_lotes_da_un_vector_por_ruta_y_en_su_orden(tmp_path, sinteticos):
    carpeta = sinteticos.escribir_dataset(tmp_path / "dataset")
    rutas = sorted((carpeta / "imagenes").glob("*.jpg"))[:7]
    cargado = sinteticos.extractor(None, "cpu")

    por_lotes = extraer_vectores(cargado, rutas, batch_size=3, num_workers=0, barra=False)
    una_a_una = vectores_de_imagenes(cargado, [leer_imagen(r) for r in rutas])
    al_reves = extraer_vectores(cargado, rutas[::-1], batch_size=2, num_workers=0, barra=False)

    assert por_lotes.shape == (7, 4) and por_lotes.dtype == np.float32
    np.testing.assert_allclose(por_lotes, una_a_una, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(al_reves, por_lotes[::-1], rtol=1e-5, atol=1e-6)
    # Imágenes distintas dan vectores distintos.
    assert len({tuple(np.round(v, 5)) for v in por_lotes}) == 7


def test_la_extraccion_guarda_la_cache_en_el_orden_de_recortes_csv(tmp_path, sinteticos):
    ruta = preparar(tmp_path, sinteticos)
    config = cargar_config_revisor_a(ruta)

    meta = ejecutar_extraccion(config, "dinov2_s14", raiz=tmp_path,
                               crear_extractor=sinteticos.extractor, barra=False)  # fmt: skip

    dataset = tmp_path / config.dataset
    tabla = pd.read_csv(dataset / "recortes.csv", dtype=str, keep_default_na=False)
    carpeta = tmp_path / config.carpeta_caracteristicas
    nombre = nombre_cache("vit_small_patch14_dinov2.lvd142m", 28, smoke=False)
    cache = leer_cache(carpeta, nombre, dataset / "recortes.csv")
    assert cache.recorte_ids == list(tabla["recorte_id"])  # ninguna fila sin grupos en el sintético
    assert meta["modelo"] == "vit_small_patch14_dinov2.lvd142m" and meta["licencia"] == "apache-2.0"
    assert meta["lado"] == 28 and meta["dim"] == 4 and meta["smoke"] is False
    assert meta["tiempo_extraccion_s"] >= 0 and meta["dispositivo"] == "cpu"
    # El vector guardado de un recorte es el del extractor sobre su imagen.
    cargado = sinteticos.extractor(config.elegir_extractor("dinov2_s14"), "cpu")
    imagen = leer_imagen(dataset / "imagenes" / f"{cache.recorte_ids[5]}.jpg")
    primero = vectores_de_imagenes(cargado, [imagen])
    np.testing.assert_allclose(cache.vectores[5], primero[0], rtol=1e-5, atol=1e-6)
    texto = (carpeta / f"{nombre}.json").read_text(encoding="utf-8")
    assert not contiene_ruta_absoluta(texto)
    assert json.loads(texto)["huella_recortes"] == meta["huella_recortes"]


def test_el_smoke_guarda_todas_las_propias_y_n_publicas_aparte(tmp_path, sinteticos):
    ruta = preparar(tmp_path, sinteticos)
    config = cargar_config_revisor_a(ruta)

    ejecutar_extraccion(config, None, smoke=True, raiz=tmp_path,
                        crear_extractor=sinteticos.extractor, barra=False)  # fmt: skip

    dataset = tmp_path / config.dataset
    tabla = pd.read_csv(dataset / "recortes.csv", dtype=str, keep_default_na=False)
    nombre = nombre_cache("vit_small_patch14_dinov2.lvd142m", 28, smoke=True)
    cache = leer_cache(tmp_path / config.carpeta_caracteristicas, nombre, dataset / "recortes.csv")
    fuentes = tabla.set_index("recorte_id").loc[cache.recorte_ids, "fuente"]
    assert (fuentes == "propio").sum() == (tabla["fuente"] == "propio").sum()
    assert (fuentes != "propio").sum() == 5
    assert not (tmp_path / config.carpeta_caracteristicas
                / f"{nombre_cache('vit_small_patch14_dinov2.lvd142m', 28, smoke=False)}.json"
                ).exists()  # fmt: skip


def test_main_con_un_extractor_que_no_esta_da_error_y_codigo_1(tmp_path, sinteticos, capsys):
    ruta = preparar(tmp_path, sinteticos)
    codigo = extraer.main(["--config", str(ruta), "--extractor", "clip", "--raiz", str(tmp_path)],
                          crear_extractor=sinteticos.extractor)  # fmt: skip
    assert codigo == 1
    error = capsys.readouterr().err
    assert "clip" in error and not contiene_ruta_absoluta(error)


def test_main_extrae_con_el_extractor_pedido(tmp_path, sinteticos):
    ruta = preparar(tmp_path, sinteticos)
    codigo = extraer.main(["--config", str(ruta), "--extractor", "siglip2_b16", "--smoke",
                           "--raiz", str(tmp_path)],
                          crear_extractor=sinteticos.extractor)  # fmt: skip
    assert codigo == 0
    nombre = nombre_cache("vit_base_patch16_siglip_224.v2_webli", 32, smoke=True)
    assert (tmp_path / "data" / "processed" / "etapa2_v2" / "caracteristicas"
            / f"{nombre}.npy").is_file()  # fmt: skip
