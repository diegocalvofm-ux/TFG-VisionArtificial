"""Pruebas del entrenamiento del modelo final de la etapa 2 (``src/train/etapa2/final.py``).

Se entrena de verdad (1 o 2 épocas, imágenes de 32 px) con el extractor diminuto del conftest y
un dataset sintético con 4 lechugas propias en la partición ``cv`` (como etapa2_v3). Se comprueba
que ``--final`` hace lo mismo que un pliegue de exp013 pero sin lechugas de prueba, y que deja el
modelo congelado y trazable (sha256 de los pesos, commit, config y lista de train).
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from src.experimentos.privacidad import contiene_ruta_absoluta  # noqa: E402
from src.train.etapa2 import entrenar  # noqa: E402
from src.train.etapa2.config import cargar_config_etapa2  # noqa: E402
from src.train.etapa2.cv_ejecutar import datos_de_pliegue  # noqa: E402
from src.train.etapa2.datos import leer_recortes  # noqa: E402
from src.train.etapa2.final import (  # noqa: E402
    MODELO_FINAL_JSON,
    TRAIN_CSV,
    datos_finales,
    ejecutar_final,
)

ENTORNO = {"python": "3.12.10", "torch": "2.14.1", "gpu": None, "plataforma": "local",
           "commit": "abc1234", "dirty": False, "timm": "1.0.30"}  # fmt: skip
DATASET = "data/processed/etapa2_v3"
LECHUGAS = ["LB-001", "LB-002", "LI-001", "LI-002"]
FINAL = {"seleccion": "ultimo", "valid_informativa": True}


def _filas_dataset(fabricas) -> list[dict]:
    """Las filas sintéticas del conftest con 4 lechugas propias reales en la partición cv."""
    nombres = {"L1": "LI-001", "L2": "LI-002", "L3": "LB-001", "L4": "LB-002"}
    filas = []
    for fila in fabricas.filas():
        if fila["fuente"] == "propio":
            if fila["lechuga_id"] not in nombres:
                continue
            lechuga = nombres[fila["lechuga_id"]]
            letra = "C" if fila["vista"] == "cenital" else "B"
            fila.update(lechuga_id=lechuga, particion="cv",
                        imagen_origen=f"{lechuga}_0_{letra}.jpg")  # fmt: skip
        filas.append(fila)
    return filas


def _preparar(raiz: Path, fabricas, cambios: dict | None = None) -> Path:
    """Dataset sintético en ``raiz/DATASET`` y el YAML final en ``raiz/configs/final.yaml``."""
    fabricas.escribir_dataset(raiz / DATASET, _filas_dataset(fabricas))
    (raiz / "configs").mkdir(parents=True, exist_ok=True)
    return fabricas.escribir_config(
        raiz / "configs",
        {"datos.dataset": DATASET, "datos.sobremuestreo_propio": 5, "entrenamiento.epocas": 2,
         "modelo_final": dict(FINAL), **(cambios or {})},
        nombre="final.yaml",
    )  # fmt: skip


def _correr(raiz: Path, ruta: Path, fabricas, exp_id: str = "final_a", **opciones) -> dict:
    return ejecutar_final(
        cargar_config_etapa2(ruta), exp_id, ruta_config=ruta, raiz=raiz,
        crear_extractor=fabricas.extractor, entorno=lambda: dict(ENTORNO),
        memoria_gpu=lambda: None, **opciones,
    )  # fmt: skip


def _leer(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8"))


def _sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def ejecucion(tmp_path_factory, fabricas):
    """Un entrenamiento final completo (2 épocas) compartido por las pruebas que solo leen."""
    raiz = tmp_path_factory.mktemp("final")
    ruta = _preparar(raiz, fabricas)
    resultado = _correr(raiz, ruta, fabricas)
    return raiz, ruta, resultado, raiz / "runs" / "final_a"


# --- Datos: los de un pliegue sin lechugas de prueba ----------------------------------------


def test_todas_las_propias_van_a_train_y_las_publicas_conservan_su_particion(tmp_path, fabricas):
    ruta = _preparar(tmp_path, fabricas)
    config = cargar_config_etapa2(ruta)
    tabla, sin_etiquetas = leer_recortes(tmp_path / DATASET, admitir_cv=True)

    datos = datos_finales(config, tabla, sin_etiquetas, smoke=False)

    train = datos["tablas"]["train"]
    assert sorted(set(train.loc[train["fuente"] == "propio", "lechuga_id"])) == LECHUGAS
    assert int((train["fuente"] == "propio").sum()) == int((tabla["fuente"] == "propio").sum())
    for particion in ("valid", "test"):
        assert not (datos["tablas"][particion]["fuente"] == "propio").any()
        publicas = tabla[(tabla["fuente"] != "propio") & (tabla["particion"] == particion)]
        assert len(datos["tablas"][particion]) == len(publicas)


def test_los_datos_son_los_de_un_pliegue_con_la_prueba_vacia(tmp_path, fabricas):
    # Mismo camino que cada pliegue de exp013: mismos índices, pesos de clase y mayoritarias.
    ruta = _preparar(tmp_path, fabricas)
    config = cargar_config_etapa2(ruta)
    tabla, sin_etiquetas = leer_recortes(tmp_path / DATASET, admitir_cv=True)

    final = datos_finales(config, tabla, sin_etiquetas, smoke=False)
    pliegue = datos_de_pliegue(config, tabla, sin_etiquetas, [], smoke=False)

    assert final["indices_train"] == pliegue["indices_train"]
    assert final["resumen"] == pliegue["resumen"]
    for grupo, pesos in final["pesos"].items():
        assert torch.equal(pesos, pliegue["pesos"][grupo])
    assert np.array_equal(final["objetivos"]["train"], pliegue["objetivos"]["train"])


# --- La ejecución completa ------------------------------------------------------------------


def test_se_guarda_el_ultimo_punto_y_no_mejor_pt(ejecucion):
    _, _, resultado, carpeta = ejecucion
    assert (carpeta / "pesos" / "ultimo.pt").is_file()
    assert not (carpeta / "pesos" / "mejor.pt").exists()
    assert resultado["resumen"]["punto_final"] == {"seleccion": "ultimo", "epoca": 2}
    assert torch.load(carpeta / "pesos" / "ultimo.pt", weights_only=True)["epoca"] == 2
    usada = yaml.safe_load((carpeta / "config_usada.yaml").read_text(encoding="utf-8"))
    assert usada["ejecucion"]["seleccion"] == "ultimo"
    assert usada["modelo_final"] == FINAL and "validacion_cruzada" not in usada


def test_valid_se_vigila_cada_epoca(ejecucion):
    _, _, _, carpeta = ejecucion
    historial = _leer(carpeta / "metricas_por_epoca.json")
    assert historial["seleccion"] == "ultimo"
    assert all(e["valid"] is not None for e in historial["epocas"])


def test_modelo_final_json_tiene_el_sha256_real_de_los_pesos(ejecucion):
    _, _, _, carpeta = ejecucion
    final = _leer(carpeta / MODELO_FINAL_JSON)
    assert final["pesos"]["archivo"] == "pesos/ultimo.pt"
    assert final["pesos"]["sha256"] == _sha256(carpeta / "pesos" / "ultimo.pt")
    assert final["pesos"]["bytes"] == (carpeta / "pesos" / "ultimo.pt").stat().st_size
    assert final["punto_final"] == {"seleccion": "ultimo", "epoca": 2}


def test_modelo_final_json_tiene_commit_config_y_dataset(ejecucion):
    raiz, ruta, _, carpeta = ejecucion
    final = _leer(carpeta / MODELO_FINAL_JSON)
    assert final["commit"] == "abc1234" and final["dirty"] is False
    assert final["config"]["archivo"] == "configs/final.yaml"
    assert final["config"]["sha256"] == _sha256(ruta)
    assert final["config"]["config_usada_sha256"] == _sha256(carpeta / "config_usada.yaml")
    assert len(final["config"]["huella"]) == 64
    assert final["dataset"]["carpeta"] == DATASET
    assert final["dataset"]["recortes_sha256"] == _sha256(raiz / DATASET / "recortes.csv")


def test_la_lista_de_train_es_la_del_dataset(ejecucion):
    raiz, _, _, carpeta = ejecucion
    final = _leer(carpeta / MODELO_FINAL_JSON)
    tabla, _ = leer_recortes(raiz / DATASET, admitir_cv=True)
    propias = tabla[tabla["fuente"] == "propio"]

    assert final["train"]["lechugas_propias"] == LECHUGAS
    assert final["train"]["n_lechugas_propias"] == 4
    esperados = sorted({Path(n).stem for n in propias["imagen_origen"]})
    assert final["train"]["image_ids_propios"] == esperados
    assert final["train"]["n_image_ids_propios"] == len(esperados)

    with (carpeta / TRAIN_CSV).open(encoding="utf-8", newline="") as archivo:
        filas = list(csv.DictReader(archivo))
    assert list(filas[0]) == ["recorte_id", "fuente", "lechuga_id", "image_id"]
    por_fuente = {}
    for fila in filas:
        por_fuente[fila["fuente"]] = por_fuente.get(fila["fuente"], 0) + 1
    assert por_fuente == final["train"]["recortes_por_fuente"]
    datos = _leer(carpeta / "datos.json")
    assert por_fuente == {f: d["recortes"] for f, d in datos["recuentos"]["train"].items()}
    assert sorted({f["image_id"] for f in filas if f["fuente"] == "propio"}) == esperados


def test_ningun_json_lleva_rutas_absolutas(ejecucion):
    _, _, _, carpeta = ejecucion
    for ruta in [*carpeta.glob("*.json"), carpeta / "config_usada.yaml", carpeta / TRAIN_CSV]:
        assert not contiene_ruta_absoluta(ruta.read_text(encoding="utf-8")), ruta.name


def test_sin_avisos_de_congelado_en_una_ejecucion_limpia(ejecucion):
    _, _, _, carpeta = ejecucion
    avisos = _leer(carpeta / MODELO_FINAL_JSON)["avisos"]
    assert not any("smoke" in a or "dirty" in a for a in avisos)


# --- Avisos, smoke y copia --------------------------------------------------------------------


def test_con_dirty_avisa_que_no_se_reproduce_con_el_commit(tmp_path, fabricas):
    ruta = _preparar(tmp_path, fabricas, {"entrenamiento.epocas": 1})
    ejecutar_final(cargar_config_etapa2(ruta), "sucio", ruta_config=ruta, raiz=tmp_path,
                   crear_extractor=fabricas.extractor,
                   entorno=lambda: {**ENTORNO, "dirty": True},
                   memoria_gpu=lambda: None)  # fmt: skip
    final = _leer(tmp_path / "runs" / "sucio" / MODELO_FINAL_JSON)
    assert final["dirty"] is True
    assert any("dirty" in a for a in final["avisos"])


def test_smoke_usa_pocos_recortes_y_avisa(tmp_path, fabricas):
    ruta = _preparar(tmp_path, fabricas)
    resultado = _correr(tmp_path, ruta, fabricas, exp_id="final_smoke", smoke=True)
    carpeta = tmp_path / "runs" / "final_smoke"
    final = _leer(carpeta / MODELO_FINAL_JSON)
    assert final["smoke"] is True
    assert any("smoke" in a for a in final["avisos"])
    assert resultado["resumen"]["epocas_completadas"] == 1
    assert sum(final["train"]["recortes_por_fuente"].values()) == 6  # smoke.recortes_train


def test_copiar_a_copia_todo_con_el_mismo_sha256(tmp_path, fabricas):
    ruta = _preparar(tmp_path, fabricas, {"entrenamiento.epocas": 1})
    drive = tmp_path / "drive"
    _correr(tmp_path, ruta, fabricas, exp_id="copiado", copiar_a=drive)
    local, copia = tmp_path / "runs" / "copiado", drive / "copiado"
    archivos = sorted(p.relative_to(local).as_posix() for p in local.rglob("*") if p.is_file())
    assert archivos and archivos == sorted(
        p.relative_to(copia).as_posix() for p in copia.rglob("*") if p.is_file())
    for relativa in archivos:
        assert _sha256(local / relativa) == _sha256(copia / relativa), relativa


# --- Paradas antes de entrenar ----------------------------------------------------------------


def _extractor_prohibido(arquitectura, preentrenado):
    raise AssertionError("no debería entrenarse nada")


def _correr_prohibido(raiz, ruta, exp_id="final_a", **opciones):
    return ejecutar_final(cargar_config_etapa2(ruta), exp_id, ruta_config=ruta, raiz=raiz,
                          crear_extractor=_extractor_prohibido, entorno=lambda: dict(ENTORNO),
                          memoria_gpu=lambda: None, **opciones)  # fmt: skip


def test_sin_seccion_modelo_final_se_para(tmp_path, fabricas):
    ruta = _preparar(tmp_path, fabricas)
    contenido = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    del contenido["modelo_final"]
    ruta.write_text(yaml.safe_dump(contenido, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="modelo_final"):
        _correr_prohibido(tmp_path, ruta)


def test_con_reparto_propio_se_para(tmp_path, fabricas):
    ruta = _preparar(tmp_path, fabricas,
                     {"datos.reparto_propio": {"train": 0.5, "valid": 0.25, "test": 0.25}})
    with pytest.raises(ValueError, match="reparto_propio"):
        _correr_prohibido(tmp_path, ruta)


def test_con_validacion_cruzada_en_el_yaml_se_para(tmp_path, fabricas):
    cv = {"k": 2, "metadata": "data/metadata.csv", "valid_informativa": True,
          "pipeline": "configs/eval/pipeline_lechuga.yaml", "entradas": ["entradas/piloto"],
          "smoke_pliegues": 1, "smoke_tomas": 1}  # fmt: skip
    ruta = _preparar(tmp_path, fabricas, {"validacion_cruzada": cv})
    with pytest.raises(ValueError, match="validacion_cruzada"):
        _correr_prohibido(tmp_path, ruta)


@pytest.mark.parametrize("donde", ["local", "copiar_a"])
def test_no_se_pisa_un_modelo_final_que_ya_existe(tmp_path, fabricas, donde):
    ruta = _preparar(tmp_path, fabricas)
    drive = tmp_path / "drive"
    existente = (tmp_path / "runs" if donde == "local" else drive) / "final_a"
    existente.mkdir(parents=True)
    (existente / "algo.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="ya existe"):
        _correr_prohibido(tmp_path, ruta, copiar_a=drive)


def test_exp_id_no_valido_se_para(tmp_path, fabricas):
    ruta = _preparar(tmp_path, fabricas)
    with pytest.raises(ValueError, match="exp-id"):
        _correr_prohibido(tmp_path, ruta, exp_id="../fuera")


# --- Línea de comandos ------------------------------------------------------------------------


def _inyecciones(fabricas) -> dict:
    return {"crear_extractor": fabricas.extractor, "entorno": lambda: dict(ENTORNO),
            "memoria_gpu": lambda: None}  # fmt: skip


def test_main_con_final_entrena_y_devuelve_0(tmp_path, fabricas, capsys):
    ruta = _preparar(tmp_path, fabricas, {"entrenamiento.epocas": 1})
    argumentos = ["--config", str(ruta), "--exp-id", "final_main", "--final", "--raiz",
                  str(tmp_path)]  # fmt: skip
    assert entrenar.main(argumentos, **_inyecciones(fabricas)) == 0
    salida = capsys.readouterr().out
    final = _leer(tmp_path / "runs" / "final_main" / MODELO_FINAL_JSON)
    assert final["pesos"]["sha256"] in salida
    assert "registro campos" in salida
    assert final["config"]["archivo"] == "configs/final.yaml"


def test_main_final_y_cv_lechuga_juntos_da_error(tmp_path, fabricas, capsys):
    ruta = _preparar(tmp_path, fabricas)
    argumentos = ["--config", str(ruta), "--exp-id", "x", "--final", "--cv-lechuga",
                  "--raiz", str(tmp_path)]  # fmt: skip
    assert entrenar.main(argumentos, crear_extractor=_extractor_prohibido) == 1
    assert "--final" in capsys.readouterr().err


def test_main_copiar_a_sin_final_ni_cv_sigue_dando_error(tmp_path, fabricas, capsys):
    ruta = _preparar(tmp_path, fabricas)
    argumentos = ["--config", str(ruta), "--exp-id", "x", "--copiar-a", str(tmp_path / "d"),
                  "--raiz", str(tmp_path)]  # fmt: skip
    assert entrenar.main(argumentos, crear_extractor=_extractor_prohibido) == 1
    assert "--copiar-a" in capsys.readouterr().err
