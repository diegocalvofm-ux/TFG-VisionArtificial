"""Pruebas de src/train/etapa2/cv.py: reparto por lechuga, tabla de cada pliegue y reanudación.

Lógica pura: sin torch, sin modelos y sin fotos. Las lechugas son las 10 del proyecto (5 iceberg y
5 batavia), pero solo como nombres.
"""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from src.train.etapa2 import cv
from src.train.etapa2.cv import (
    HUELLAS_JSON,
    MARCADOR,
    PLIEGUES_JSON,
    apartar,
    comprobar_sin_fuga,
    copiar_pliegue,
    crear_folds,
    huella_archivo,
    huella_config,
    pliegue_hecho,
    preparar_estado,
    repartir_lechugas,
    tabla_pliegue,
    validar_folds,
)

VARIEDADES = {
    **{f"LI-00{i}": "iceberg" for i in range(1, 6)},
    **{f"LB-00{i}": "batavia" for i in range(1, 6)},
}
CONFIG = {"semilla": 42, "entrenamiento": {"epocas": 15}}


# --- Reparto de lechugas ------------------------------------------------------------------


def _todas(pliegues: list[list[str]]) -> list[str]:
    return [lechuga for pliegue in pliegues for lechuga in pliegue]


def test_ninguna_lechuga_en_dos_pliegues_ni_sin_pliegue():
    pliegues = repartir_lechugas(VARIEDADES, 5, 42)

    assert len(pliegues) == 5
    assert sorted(_todas(pliegues)) == sorted(VARIEDADES)  # todas, y cada una una sola vez


def test_con_10_lechugas_y_k_5_cada_pliegue_tiene_un_iceberg_y_una_batavia():
    for semilla in (0, 1, 42, 2026):
        for pliegue in repartir_lechugas(VARIEDADES, 5, semilla):
            assert sorted(VARIEDADES[lechuga] for lechuga in pliegue) == ["batavia", "iceberg"]


def test_la_misma_semilla_da_el_mismo_reparto_y_otra_semilla_otro():
    assert repartir_lechugas(VARIEDADES, 5, 42) == repartir_lechugas(VARIEDADES, 5, 42)
    repartos = {json.dumps(repartir_lechugas(VARIEDADES, 5, s)) for s in range(10)}
    assert len(repartos) > 1


def test_el_reparto_no_depende_del_orden_del_diccionario():
    al_reves = dict(reversed(list(VARIEDADES.items())))
    assert repartir_lechugas(al_reves, 5, 42) == repartir_lechugas(VARIEDADES, 5, 42)


def test_con_k_que_no_divide_los_tamanos_se_equilibran():
    pliegues = repartir_lechugas(VARIEDADES, 3, 7)
    assert sorted(len(p) for p in pliegues) == [3, 3, 4]
    assert sorted(_todas(pliegues)) == sorted(VARIEDADES)


@pytest.mark.parametrize("k", [0, 1, 11, -2])
def test_k_menor_que_2_o_mayor_que_las_lechugas_da_error(k):
    with pytest.raises(ValueError, match="K"):
        repartir_lechugas(VARIEDADES, k, 42)


def test_crear_folds_guarda_semilla_k_y_train_de_cada_pliegue():
    folds = crear_folds(VARIEDADES, 5, 42)

    assert folds["semilla"] == 42 and folds["k"] == 5
    assert folds["variedad_por_lechuga"] == dict(sorted(VARIEDADES.items()))
    assert [p["pliegue"] for p in folds["pliegues"]] == [1, 2, 3, 4, 5]
    for pliegue in folds["pliegues"]:
        assert sorted(pliegue["prueba"] + pliegue["train"]) == sorted(VARIEDADES)
        assert not set(pliegue["prueba"]) & set(pliegue["train"])
    assert folds["avisos"] == []
    validar_folds(folds)


def test_crear_folds_avisa_si_a_un_pliegue_le_falta_una_variedad():
    folds = crear_folds({"LI-001": "iceberg", "LI-002": "iceberg", "LB-001": "batavia"}, 2, 42)
    assert any("variedad" in aviso for aviso in folds["avisos"])


# --- Estratificación por ROT_DECAY ----------------------------------------------------------

CON_ROT = {"LI-005", "LB-005"}  # las del envejecimiento con ROT_DECAY en la referencia


def _rot_por_pliegue(pliegues, con_rot) -> list[int]:
    return [len(set(p) & set(con_rot)) for p in pliegues]


def test_las_lechugas_con_rot_decay_nunca_comparten_pliegue():
    for semilla in range(30):
        for k in (2, 3, 5):
            pliegues = repartir_lechugas(VARIEDADES, k, semilla, con_rot=CON_ROT)
            assert max(_rot_por_pliegue(pliegues, CON_ROT)) == 1, (semilla, k)
            assert sorted(_todas(pliegues)) == sorted(VARIEDADES)


def test_con_rot_y_k_5_un_iceberg_y_una_batavia_y_rot_separadas_con_varias_semillas():
    for semilla in (0, 1, 7, 42, 2026, *range(100, 120)):
        pliegues = repartir_lechugas(VARIEDADES, 5, semilla, con_rot=CON_ROT)
        for pliegue in pliegues:
            assert sorted(VARIEDADES[x] for x in pliegue) == ["batavia", "iceberg"], semilla
        assert _rot_por_pliegue(pliegues, CON_ROT).count(1) == 2, semilla


def test_con_rot_el_reparto_sigue_siendo_determinista():
    primero = repartir_lechugas(VARIEDADES, 5, 42, con_rot=CON_ROT)
    assert repartir_lechugas(dict(reversed(list(VARIEDADES.items()))), 5, 42,
                             con_rot=sorted(CON_ROT)) == primero  # fmt: skip
    repartos = {json.dumps(repartir_lechugas(VARIEDADES, 5, s, con_rot=CON_ROT))
                for s in range(10)}  # fmt: skip
    assert len(repartos) > 1


def test_sin_lechugas_con_rot_el_reparto_no_cambia():
    for semilla in range(10):
        assert repartir_lechugas(VARIEDADES, 5, semilla, con_rot=()) == repartir_lechugas(
            VARIEDADES, 5, semilla)  # fmt: skip


def test_con_rot_de_la_misma_variedad_tambien_se_separan():
    con_rot = {"LI-001", "LI-002", "LI-003"}
    for semilla in range(20):
        pliegues = repartir_lechugas(VARIEDADES, 5, semilla, con_rot=con_rot)
        assert max(_rot_por_pliegue(pliegues, con_rot)) == 1
        for pliegue in pliegues:
            assert sorted(VARIEDADES[x] for x in pliegue) == ["batavia", "iceberg"]


def test_folds_guarda_las_lechugas_con_rot_decay_y_no_avisa_si_se_cumple():
    folds = crear_folds(VARIEDADES, 5, 42, con_rot=CON_ROT | {"LX-999"})  # una que no es de la CV
    assert folds["lechugas_rot_decay"] == ["LB-005", "LI-005"]
    assert folds["avisos"] == []
    assert crear_folds(VARIEDADES, 5, 42)["lechugas_rot_decay"] == []


def test_mas_lechugas_con_rot_que_pliegues_da_aviso_en_folds():
    con_rot = {"LI-001", "LI-002", "LB-001"}
    folds = crear_folds(VARIEDADES, 2, 42, con_rot=con_rot)

    assert folds["lechugas_rot_decay"] == sorted(con_rot)
    assert any("ROT_DECAY" in aviso and "3" in aviso for aviso in folds["avisos"])
    # Aun así se reparten lo mejor posible: 2 en un pliegue y 1 en el otro.
    pliegues = [p["prueba"] for p in folds["pliegues"]]
    assert sorted(_rot_por_pliegue(pliegues, con_rot)) == [1, 2]
    validar_folds(folds)


def test_validar_folds_detecta_lechuga_repetida_o_que_falta():
    folds = crear_folds(VARIEDADES, 5, 42)
    folds["pliegues"][1]["prueba"].append(folds["pliegues"][0]["prueba"][0])
    with pytest.raises(ValueError, match="dos pliegues|repetida"):
        validar_folds(folds)

    folds = crear_folds(VARIEDADES, 5, 42)
    folds["pliegues"][0]["prueba"].pop()
    with pytest.raises(ValueError, match="ningún pliegue|falta"):
        validar_folds(folds)


# --- Tabla de un pliegue y fuga -----------------------------------------------------------


def _tabla() -> pd.DataFrame:
    filas = []
    for lechuga in sorted(VARIEDADES):
        for letra in "CB":
            filas.append({"recorte_id": f"propio_{len(filas) + 1:06d}", "fuente": "propio",
                          "imagen_origen": f"{lechuga}_0_{letra}.jpg", "lechuga_id": lechuga,
                          "particion": "cv"})  # fmt: skip
    for particion in ("train", "valid", "test"):
        for n in range(2):
            filas.append({
                "recorte_id": f"yssp_{len(filas) + 1:06d}", "fuente": "yssp",
                "imagen_origen": f"y_{particion}_{n}.jpg", "lechuga_id": f"yssp_{particion}_{n}",
                "particion": particion,
            })  # fmt: skip
    return pd.DataFrame(filas)


def test_un_pliegue_nunca_entrena_con_sus_lechugas_de_prueba():
    tabla = _tabla()
    for pliegue in crear_folds(VARIEDADES, 5, 42)["pliegues"]:
        entrenamiento, prueba = tabla_pliegue(tabla, pliegue["prueba"], "propio")

        propias = entrenamiento[entrenamiento["fuente"] == "propio"]
        assert not set(propias["lechuga_id"]) & set(pliegue["prueba"])
        assert set(propias["lechuga_id"]) == set(pliegue["train"])
        assert set(propias["particion"]) == {"train"}
        assert set(prueba["lechuga_id"]) == set(pliegue["prueba"])
        assert "cv" not in set(entrenamiento["particion"])


def test_las_publicas_conservan_su_particion_y_la_tabla_no_cambia():
    tabla = _tabla()
    copia = tabla.copy()
    entrenamiento, _ = tabla_pliegue(tabla, ["LI-001", "LB-002"], "propio")

    publicas = entrenamiento[entrenamiento["fuente"] == "yssp"].set_index("recorte_id")
    originales = tabla[tabla["fuente"] == "yssp"].set_index("recorte_id")
    assert publicas["particion"].to_dict() == originales["particion"].to_dict()
    pd.testing.assert_frame_equal(tabla, copia)


def test_tabla_pliegue_con_lechuga_de_prueba_sin_recortes_da_error():
    with pytest.raises(ValueError, match="LI-009"):
        tabla_pliegue(_tabla(), ["LI-009"], "propio")


def test_tabla_pliegue_con_propias_que_no_son_cv_da_error():
    tabla = _tabla()
    tabla.loc[0, "particion"] = "train"
    with pytest.raises(ValueError, match="cv"):
        tabla_pliegue(tabla, ["LI-001"], "propio")


def test_comprobar_sin_fuga_contra_el_train_del_pliegue():
    entrenamiento, prueba = tabla_pliegue(_tabla(), ["LI-001"], "propio")
    fotos = ["LI-001_0_C", "LI-001_0_B"]

    fuga = comprobar_sin_fuga(entrenamiento, "propio", fotos, ["LI-001"])
    assert fuga == {"contra": "train del pliegue",
                    "fotos_en_train": {"n": 0, "ids": []},
                    "lechugas_en_train": {"n": 0, "ids": []}}  # fmt: skip

    with pytest.raises(ValueError, match="LB-001"):
        comprobar_sin_fuga(entrenamiento, "propio", ["LB-001_0_C"], ["LB-001"])
    with pytest.raises(ValueError, match="LB-001_0_C"):
        comprobar_sin_fuga(entrenamiento, "propio", ["LB-001_0_C"], ["LI-001"])


# --- Huellas, estado y reanudación --------------------------------------------------------


@pytest.fixture
def recortes(tmp_path) -> Path:
    ruta = tmp_path / "dataset" / "recortes.csv"
    ruta.parent.mkdir()
    _tabla().to_csv(ruta, index=False, encoding="utf-8")
    return ruta


def _preparar(estado: Path, recortes: Path, config=CONFIG, k=5) -> dict:
    return preparar_estado(estado, config=config, k=k, semilla=42, variedades=VARIEDADES,
                           recortes=recortes)  # fmt: skip


def test_huella_config_no_depende_del_orden_de_las_claves():
    assert huella_config({"a": 1, "b": {"c": 2, "d": 3}}) == huella_config(
        {"b": {"d": 3, "c": 2}, "a": 1}
    )
    assert huella_config({"a": 1}) != huella_config({"a": 2})


def test_preparar_estado_pasa_las_lechugas_con_rot_al_reparto(tmp_path, recortes):
    folds = preparar_estado(tmp_path / "estado", config=CONFIG, k=5, semilla=42,
                            variedades=VARIEDADES, recortes=recortes, con_rot=CON_ROT)  # fmt: skip
    assert folds["lechugas_rot_decay"] == ["LB-005", "LI-005"]
    assert max(_rot_por_pliegue([p["prueba"] for p in folds["pliegues"]], CON_ROT)) == 1


def test_al_empezar_se_escriben_folds_y_huellas(tmp_path, recortes):
    estado = tmp_path / "estado"
    folds = _preparar(estado, recortes)

    guardado = json.loads((estado / PLIEGUES_JSON).read_text(encoding="utf-8"))
    assert guardado == folds
    huellas = json.loads((estado / HUELLAS_JSON).read_text(encoding="utf-8"))
    assert huellas["folds"] == huella_archivo(estado / PLIEGUES_JSON)
    assert huellas["recortes"] == huella_archivo(recortes)
    assert huellas["config"] == huella_config({**CONFIG, "k": 5})


def test_al_reanudar_folds_se_lee_y_no_se_recalcula(tmp_path, recortes, monkeypatch):
    estado = tmp_path / "estado"
    primero = _preparar(estado, recortes)

    def prohibido(*args, **kwargs):
        raise AssertionError("al reanudar no se reparte de nuevo")

    monkeypatch.setattr(cv, "repartir_lechugas", prohibido)
    assert _preparar(estado, recortes) == primero


@pytest.mark.parametrize("que", ["config", "folds", "recortes"])
def test_una_huella_distinta_da_error_que_dice_cual(tmp_path, recortes, que):
    estado = tmp_path / "estado"
    _preparar(estado, recortes)
    config = CONFIG
    if que == "config":
        config = {**CONFIG, "semilla": 7}
    elif que == "folds":
        folds = json.loads((estado / PLIEGUES_JSON).read_text(encoding="utf-8"))
        folds["pliegues"][0]["prueba"], folds["pliegues"][1]["prueba"] = (
            folds["pliegues"][1]["prueba"], folds["pliegues"][0]["prueba"])  # fmt: skip
        (estado / PLIEGUES_JSON).write_text(json.dumps(folds), encoding="utf-8")
    else:
        recortes.write_text(recortes.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    nombres = {"config": "config", "folds": PLIEGUES_JSON, "recortes": "recortes.csv"}
    with pytest.raises(ValueError, match=nombres[que]):
        _preparar(estado, recortes, config=config)


def test_otro_k_al_reanudar_da_error(tmp_path, recortes):
    estado = tmp_path / "estado"
    _preparar(estado, recortes)
    with pytest.raises(ValueError, match="K"):
        _preparar(estado, recortes, k=4)


def _otro_reparto() -> dict:
    """Un folds.json válido pero distinto del que da la semilla 42 (dos pliegues intercambiados)."""
    folds = crear_folds(VARIEDADES, 5, 42)
    primero, segundo = folds["pliegues"][0], folds["pliegues"][1]
    primero["prueba"], segundo["prueba"] = segundo["prueba"], primero["prueba"]
    primero["train"], segundo["train"] = segundo["train"], primero["train"]
    return folds


def test_con_folds_dados_se_usa_ese_reparto_y_no_se_reparte(tmp_path, recortes, monkeypatch):
    dados = _otro_reparto()

    def prohibido(*args, **kwargs):
        raise AssertionError("con folds dados no se reparte")

    monkeypatch.setattr(cv, "repartir_lechugas", prohibido)
    estado = tmp_path / "estado"
    folds = preparar_estado(estado, config=CONFIG, k=5, semilla=42, variedades=VARIEDADES,
                            recortes=recortes, folds_dados=dados)  # fmt: skip
    assert folds == dados
    assert json.loads((estado / PLIEGUES_JSON).read_text(encoding="utf-8")) == dados
    # Al reanudar con los mismos folds dados, se lee el guardado.
    assert preparar_estado(estado, config=CONFIG, k=5, semilla=42, variedades=VARIEDADES,
                           recortes=recortes, folds_dados=dados) == dados  # fmt: skip


def test_folds_dados_con_otras_lechugas_o_variedades_dan_error(tmp_path, recortes):
    sin_una = dict(VARIEDADES)
    del sin_una["LB-005"]
    with pytest.raises(ValueError, match="LB-005"):
        cv.comprobar_folds_dados(crear_folds(VARIEDADES, 5, 42), sin_una, 5)
    cambiada = {**VARIEDADES, "LI-001": "batavia"}
    with pytest.raises(ValueError, match="LI-001"):
        cv.comprobar_folds_dados(crear_folds(VARIEDADES, 5, 42), cambiada, 5)
    with pytest.raises(ValueError, match="K"):
        cv.comprobar_folds_dados(crear_folds(VARIEDADES, 5, 42), VARIEDADES, 4)
    with pytest.raises(ValueError, match="LB-005"):
        preparar_estado(tmp_path / "estado", config=CONFIG, k=5, semilla=42, variedades=sin_una,
                        recortes=recortes, folds_dados=crear_folds(VARIEDADES, 5, 42))  # fmt: skip
    assert not (tmp_path / "estado" / PLIEGUES_JSON).exists()


def test_al_reanudar_con_otros_folds_dados_da_error(tmp_path, recortes):
    estado = tmp_path / "estado"
    _preparar(estado, recortes)  # repartido con la semilla
    with pytest.raises(ValueError, match="folds"):
        preparar_estado(estado, config=CONFIG, k=5, semilla=42, variedades=VARIEDADES,
                        recortes=recortes, folds_dados=_otro_reparto())  # fmt: skip


def test_folds_sin_huellas_da_error(tmp_path, recortes):
    estado = tmp_path / "estado"
    _preparar(estado, recortes)
    (estado / HUELLAS_JSON).unlink()
    with pytest.raises(ValueError, match=HUELLAS_JSON):
        _preparar(estado, recortes)


def _pliegue_local(carpeta: Path) -> Path:
    (carpeta / "pesos").mkdir(parents=True)
    (carpeta / "pesos" / "ultimo.pt").write_bytes(b"pesos del pliegue")
    (carpeta / "predicciones_toma.csv").write_text("lechuga_id\nLI-001\n", encoding="utf-8")
    (carpeta / "resumen.json").write_text("{}", encoding="utf-8")
    return carpeta


HUELLAS = {"config": "a", "folds": "b", "recortes": "c"}


def test_un_pliegue_copiado_queda_hecho_con_el_marcador_al_final(tmp_path):
    origen = _pliegue_local(tmp_path / "local" / "pliegue_1")
    destino = tmp_path / "drive" / "pliegue_1"

    assert not pliegue_hecho(destino)
    copiar_pliegue(origen, destino, pliegue=1, huellas=HUELLAS)

    assert pliegue_hecho(destino)
    marcador = json.loads((destino / MARCADOR).read_text(encoding="utf-8"))
    assert marcador["pliegue"] == 1 and marcador["huellas"] == HUELLAS
    assert set(marcador["archivos"]) == {"pesos/ultimo.pt", "predicciones_toma.csv",
                                         "resumen.json"}  # fmt: skip
    assert (destino / "pesos" / "ultimo.pt").read_bytes() == b"pesos del pliegue"


def test_sin_carpeta_de_destino_aparte_el_marcador_va_en_la_misma(tmp_path):
    carpeta = _pliegue_local(tmp_path / "pliegue_1")
    copiar_pliegue(carpeta, carpeta, pliegue=1, huellas=HUELLAS)
    assert pliegue_hecho(carpeta)


def test_un_pliegue_sin_marcador_o_con_un_archivo_cambiado_no_esta_hecho(tmp_path):
    origen = _pliegue_local(tmp_path / "local" / "pliegue_1")
    destino = tmp_path / "drive" / "pliegue_1"
    copiar_pliegue(origen, destino, pliegue=1, huellas=HUELLAS)

    (destino / "pesos" / "ultimo.pt").write_bytes(b"cortado")
    assert not pliegue_hecho(destino)
    (destino / MARCADOR).unlink()
    assert not pliegue_hecho(destino)
    (destino / MARCADOR).write_text("no es json", encoding="utf-8")
    assert not pliegue_hecho(destino)


def test_si_la_copia_falla_a_mitad_no_hay_marcador(tmp_path, monkeypatch):
    origen = _pliegue_local(tmp_path / "local" / "pliegue_1")
    destino = tmp_path / "drive" / "pliegue_1"
    copia_real = shutil.copy2
    llamadas = []

    def copia_que_falla(src, dst, *args, **kwargs):
        llamadas.append(src)
        if len(llamadas) == 2:
            raise OSError("Drive desconectado")
        return copia_real(src, dst, *args, **kwargs)

    monkeypatch.setattr(cv.shutil, "copy2", copia_que_falla)
    with pytest.raises(OSError, match="Drive"):
        copiar_pliegue(origen, destino, pliegue=1, huellas=HUELLAS)

    assert not (destino / MARCADOR).exists()
    assert not pliegue_hecho(destino)


def test_un_destino_a_medias_se_renombra_antes_de_copiar(tmp_path):
    origen = _pliegue_local(tmp_path / "local" / "pliegue_1")
    destino = tmp_path / "drive" / "pliegue_1"
    destino.mkdir(parents=True)
    (destino / "resto_de_otro_intento.csv").write_text("viejo", encoding="utf-8")

    copiar_pliegue(origen, destino, pliegue=1, huellas=HUELLAS)

    assert pliegue_hecho(destino)
    assert not (destino / "resto_de_otro_intento.csv").exists()  # la copia nueva queda limpia
    apartada = tmp_path / "drive" / "pliegue_1.descartado-1"
    assert (apartada / "resto_de_otro_intento.csv").read_text(encoding="utf-8") == "viejo"


def test_apartar_no_pisa_otro_descartado(tmp_path):
    for _ in range(2):
        (tmp_path / "pliegue_2").mkdir()
        apartar(tmp_path / "pliegue_2")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pliegue_2.descartado-1",
                                                          "pliegue_2.descartado-2"]  # fmt: skip
