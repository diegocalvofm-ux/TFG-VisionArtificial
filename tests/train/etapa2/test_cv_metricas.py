"""Pruebas de src/train/etapa2/cv_metricas.py: unión de los pliegues y métricas de la CV.

Sin torch ni modelos: las predicciones de cada pliegue se escriben a mano como CSV, con la misma
forma que los de ``src/pipeline/prueba_cv.py`` (solo las columnas que usan las métricas).
"""

import math
from pathlib import Path

import pandas as pd
import pytest

from src.data.schema import GROUPS, NO_VISIBLE
from src.pipeline.metricas_lechuga import metricas_global, metricas_grupos
from src.train.etapa2.cv_metricas import (
    calcular_resumen_cv,
    errores_gravedad,
    generar_tabla_cv_md,
    juntar_pliegues,
    resumen_daño_bio,
    resumen_por_lechuga,
)

# Pliegue 1: LI-001 (piloto) y LB-003 (tanda1); pliegue 2: LI-003 (tanda1) y LB-001 (piloto).
FOLDS = {
    "k": 2,
    "semilla": 42,
    "variedad_por_lechuga": {"LB-001": "batavia", "LB-003": "batavia", "LI-001": "iceberg",
                             "LI-003": "iceberg"},  # fmt: skip
    "pliegues": [
        {"pliegue": 1, "prueba": ["LB-003", "LI-001"], "train": ["LB-001", "LI-003"]},
        {"pliegue": 2, "prueba": ["LB-001", "LI-003"], "train": ["LB-003", "LI-001"]},
    ],
}
SESION = {"LI-001": "piloto", "LB-001": "piloto", "LI-003": "tanda1", "LB-003": "tanda1"}

# (lechuga, estado) -> (referencia global, predicción global, daño_bio ref, daño_bio pred)
TOMAS = {
    ("LI-001", "0"): ("ACCEPT", "ACCEPT", "BIO_OK", "BIO_OK"),
    ("LI-001", "48h"): ("NON-CONFORMING", "REVIEW", "ROT_DECAY", "BIO_OK"),  # rebaja
    ("LB-003", "0"): ("REVIEW", "ACCEPT", "BIO_OK", "BIO_OK"),  # rebaja
    ("LB-003", "4"): ("ACCEPT", "REVIEW", "BIO_OK", "BIO_OK"),  # sube
    ("LI-003", "0"): ("REVIEW", "REVIEW", "BIO_OK", "BIO_OK"),
    ("LB-001", "4"): ("REVIEW", "NON-CONFORMING", "BIO_OK", "ROT_DECAY"),  # sube; sin cenital
}
PLIEGUE_DE = {"LI-001": 1, "LB-003": 1, "LI-003": 2, "LB-001": 2}


def _ok() -> dict:
    return {g: e[0] for g, e in GROUPS.items()}


def _fila_toma(lechuga, estado) -> dict:
    ref_global, pred_global, bio_ref, bio_pred = TOMAS[(lechuga, estado)]
    fila = {"pliegue": PLIEGUE_DE[lechuga], "lechuga_id": lechuga, "estado": estado,
            "vistas": "FGB" if lechuga == "LB-001" else "CFGB"}  # fmt: skip
    for grupo, etiqueta in _ok().items():
        fila[grupo], fila[f"{grupo}_ref"] = etiqueta, etiqueta
    fila["daño_bio"], fila["daño_bio_ref"] = bio_pred, bio_ref
    fila["salida_global"], fila["salida_global_ref"] = pred_global, ref_global
    return fila


def _filas_foto(lechuga, estado) -> list[dict]:
    _, _, bio_ref, bio_pred = TOMAS[(lechuga, estado)]
    filas = []
    for letra in ("FGB" if lechuga == "LB-001" else "CFGB"):
        fila = {"pliegue": PLIEGUE_DE[lechuga], "image_id": f"{lechuga}_{estado}_{letra}",
                "lechuga_id": lechuga, "estado": estado}  # fmt: skip
        for grupo, etiqueta in _ok().items():
            fila[grupo], fila[f"{grupo}_ref"] = etiqueta, etiqueta
        if letra != "B":  # el corte solo se ve en la base
            fila["corte"], fila["corte_ref"] = NO_VISIBLE, NO_VISIBLE
        fila["daño_bio"], fila["daño_bio_ref"] = bio_pred, bio_ref
        filas.append(fila)
    return filas


def _escribir_pliegues(estado: Path, tomas=TOMAS, pliegue_de=PLIEGUE_DE) -> None:
    for numero in (1, 2):
        carpeta = estado / f"pliegue_{numero}"
        carpeta.mkdir(parents=True, exist_ok=True)
        claves = [t for t in tomas if pliegue_de[t[0]] == numero]
        filas_toma = [{**_fila_toma(*t), "pliegue": numero} for t in claves]
        filas_foto = [{**f, "pliegue": numero} for t in claves for f in _filas_foto(*t)]
        pd.DataFrame(filas_toma).to_csv(carpeta / "predicciones_toma.csv", index=False,
                                        encoding="utf-8")  # fmt: skip
        pd.DataFrame(filas_foto).to_csv(carpeta / "predicciones_foto.csv", index=False,
                                        encoding="utf-8")  # fmt: skip


def _metadata() -> pd.DataFrame:
    filas = []
    for lechuga, estado in TOMAS:
        for f in _filas_foto(lechuga, estado):
            filas.append({"image_id": f["image_id"], "lechuga_id": lechuga,
                          "sesion": SESION[lechuga],
                          "variedad": FOLDS["variedad_por_lechuga"][lechuga]})  # fmt: skip
    return pd.DataFrame(filas)


RESUMENES = {
    1: {"test": {"grupos": {"daño_bio": {"modelo": {"n": 10, "exactitud_equilibrada": 0.6}}}}},
    2: {"test": {"grupos": {"daño_bio": {"modelo": {"n": 10, "exactitud_equilibrada": 0.8}}}}},
}


# --- Unión ----------------------------------------------------------------------------------


def test_juntar_da_cada_lechuga_una_vez_con_su_pliegue(tmp_path):
    _escribir_pliegues(tmp_path)
    fotos, tomas = juntar_pliegues(tmp_path, FOLDS)

    assert len(tomas) == len(TOMAS)
    assert sorted(set(tomas["lechuga_id"])) == sorted(PLIEGUE_DE)
    assert {r.lechuga_id: int(r.pliegue) for r in tomas.itertuples()} == PLIEGUE_DE
    assert len(fotos) == sum(len(_filas_foto(*t)) for t in TOMAS)


def test_juntar_con_una_lechuga_predicha_por_el_pliegue_equivocado_da_error(tmp_path):
    _escribir_pliegues(tmp_path, pliegue_de={**PLIEGUE_DE, "LB-001": 1})
    with pytest.raises(ValueError, match="LB-001"):
        juntar_pliegues(tmp_path, FOLDS)


def test_juntar_con_una_lechuga_que_falta_da_error(tmp_path):
    sin_li003 = {t: v for t, v in TOMAS.items() if t[0] != "LI-003"}
    _escribir_pliegues(tmp_path, tomas=sin_li003)
    with pytest.raises(ValueError, match="LI-003"):
        juntar_pliegues(tmp_path, FOLDS)


def test_juntar_con_una_toma_repetida_da_error(tmp_path):
    _escribir_pliegues(tmp_path)
    ruta = tmp_path / "pliegue_1" / "predicciones_toma.csv"
    tabla = pd.read_csv(ruta, dtype=str, keep_default_na=False, encoding="utf-8")
    pd.concat([tabla, tabla.iloc[:1]]).to_csv(ruta, index=False, encoding="utf-8")
    with pytest.raises(ValueError, match="repetid"):
        juntar_pliegues(tmp_path, FOLDS)


def test_juntar_sin_el_csv_de_un_pliegue_da_error_salvo_en_parcial(tmp_path):
    _escribir_pliegues(tmp_path)
    for nombre in ("predicciones_toma.csv", "predicciones_foto.csv"):
        (tmp_path / "pliegue_2" / nombre).unlink()
    with pytest.raises(ValueError, match="pliegue 2"):
        juntar_pliegues(tmp_path, FOLDS)

    _, tomas = juntar_pliegues(tmp_path, FOLDS, parcial=True)
    assert set(tomas["pliegue"].astype(int)) == {1}


# --- Gravedad, lechugas y daño_bio ------------------------------------------------------------


def test_errores_gravedad_cuenta_rebajas_subidas_y_aciertos():
    ref = ["ACCEPT", "NON-CONFORMING", "REVIEW", "ACCEPT", "REVIEW", "REVIEW"]
    pred = ["ACCEPT", "REVIEW", "ACCEPT", "REVIEW", "REVIEW", "NON-CONFORMING"]
    assert errores_gravedad(ref, pred) == {"n": 6, "aciertos": 2, "rebajan": 2, "suben": 2}


def test_resumen_por_lechuga(tmp_path):
    _escribir_pliegues(tmp_path)
    _, tomas = juntar_pliegues(tmp_path, FOLDS)

    por_lechuga = resumen_por_lechuga(tomas)
    assert por_lechuga["LI-001"] == {"pliegue": 1, "tomas": 2, "aciertos": 1, "rebajan": 1,
                                     "suben": 0}  # fmt: skip
    assert por_lechuga["LB-001"] == {"pliegue": 2, "tomas": 1, "aciertos": 0, "rebajan": 0,
                                     "suben": 1}  # fmt: skip


def test_daño_bio_es_la_media_de_los_pliegues():
    resumen = resumen_daño_bio(RESUMENES)
    assert resumen["por_pliegue"] == {"1": 0.6, "2": 0.8}
    assert resumen["media"] == pytest.approx(0.7)
    assert resumen["desviacion"] == pytest.approx(math.sqrt(0.02))  # muestral (n - 1)


def test_daño_bio_sin_test_en_algun_pliegue():
    resumen = resumen_daño_bio({1: RESUMENES[1], 2: {"test": None}})
    assert resumen["por_pliegue"] == {"1": 0.6, "2": None}
    assert resumen["media"] == pytest.approx(0.6) and resumen["desviacion"] is None


# --- Resumen de la CV por subconjuntos ----------------------------------------------------------


def _pares(tomas: pd.DataFrame, columna: str) -> tuple[list, list]:
    return list(tomas[f"{columna}_ref"]), list(tomas[columna])


def _esperado(fotos: pd.DataFrame, tomas: pd.DataFrame) -> dict:
    def filas(tabla):
        return ([{g: r[f"{g}_ref"] for g in GROUPS} for _, r in tabla.iterrows()],
                [{g: r[g] for g in GROUPS} for _, r in tabla.iterrows()])  # fmt: skip

    return {
        "por_foto": metricas_grupos(*filas(fotos)),
        "por_toma": metricas_grupos(*filas(tomas)),
        "salida_global_toma": metricas_global(*_pares(tomas, "salida_global")),
    }


def test_resumen_por_subconjuntos_coincide_con_las_metricas_calculadas_a_mano(tmp_path):
    _escribir_pliegues(tmp_path)
    fotos, tomas = juntar_pliegues(tmp_path, FOLDS)
    resumen = calcular_resumen_cv(fotos, tomas, _metadata(), FOLDS, RESUMENES)

    subconjuntos = {
        "todas": (lambda t: t["lechuga_id"].notna()),
        "tanda1": (lambda t: t["lechuga_id"].isin(["LI-003", "LB-003"])),
        "piloto": (lambda t: t["lechuga_id"].isin(["LI-001", "LB-001"])),
        "iceberg": (lambda t: t["lechuga_id"].str.startswith("LI")),
        "batavia": (lambda t: t["lechuga_id"].str.startswith("LB")),
    }
    donde = {"todas": resumen["todas"], **resumen["sesiones"], **resumen["variedades"]}
    for nombre, filtro in subconjuntos.items():
        esperado = _esperado(fotos[filtro(fotos)], tomas[filtro(tomas)])
        obtenido = donde[nombre]
        for clave in ("por_foto", "por_toma", "salida_global_toma"):
            assert obtenido[clave] == esperado[clave], (nombre, clave)
        assert obtenido["tomas"] == int(filtro(tomas).sum())
        assert obtenido["lechugas"] == sorted(set(tomas[filtro(tomas)]["lechuga_id"]))

    assert resumen["todas"]["gravedad"] == {"n": 6, "aciertos": 2, "rebajan": 2, "suben": 2}
    assert resumen["sesiones"]["tanda1"]["gravedad"] == {"n": 3, "aciertos": 1, "rebajan": 1,
                                                         "suben": 1}  # fmt: skip
    assert resumen["por_lechuga"]["LB-003"]["rebajan"] == 1
    assert resumen["daño_bio_test"]["media"] == pytest.approx(0.7)
    assert resumen["pliegues"] == FOLDS["pliegues"]


def test_una_toma_con_fotos_de_dos_sesiones_da_error(tmp_path):
    _escribir_pliegues(tmp_path)
    fotos, tomas = juntar_pliegues(tmp_path, FOLDS)
    metadata = _metadata()
    metadata.loc[metadata["image_id"] == "LI-001_0_C", "sesion"] = "tanda1"
    with pytest.raises(ValueError, match="LI-001"):
        calcular_resumen_cv(fotos, tomas, metadata, FOLDS, RESUMENES)


def test_la_tabla_md_lleva_los_subconjuntos_y_coma_decimal(tmp_path):
    _escribir_pliegues(tmp_path)
    fotos, tomas = juntar_pliegues(tmp_path, FOLDS)
    texto = generar_tabla_cv_md(calcular_resumen_cv(fotos, tomas, _metadata(), FOLDS, RESUMENES))

    for nombre in ("todas", "tanda1", "piloto", "iceberg", "batavia", "daño_bio", "LB-003"):
        assert nombre in texto
    assert "0,700" in texto  # media de daño_bio con coma decimal
    assert "rebajan" in texto.lower()
