"""Pruebas del análisis OK / defecto sin reentrenar (src/eval/ok_defecto.py).

Todo con CSV sintéticos en una carpeta temporal: nada lee runs/ ni data/.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.schema import GROUPS, NO_VISIBLE
from src.eval.ok_defecto import (
    ETIQ_ASPECTO,
    ETIQ_GRUPO,
    agrupar,
    agrupar_tabla,
    azar,
    binaria,
    cargar_config,
    comprobar_coincidencia,
    comprobar_multiclase,
    defecto_aspecto,
    global_binaria,
    main,
    rot_decay,
    salida_binaria,
)
from src.experimentos.privacidad import contiene_ruta_absoluta
from src.train.etapa2.cv_metricas import calcular_resumen_cv

OK = {g: e[0] for g, e in GROUPS.items()}

# --- Agrupación -----------------------------------------------------------------------------


def test_agrupar_ok_de_cada_grupo_incluidos_corte_y_recorte():
    for grupo, etiquetas in GROUPS.items():
        assert agrupar(grupo, etiquetas[0]) == "OK"
    assert agrupar("corte", "CUT_OK") == "OK"
    assert agrupar("recorte", "TRIM_OK") == "OK"


def test_agrupar_cualquier_defecto_es_defecto():
    for grupo, etiquetas in GROUPS.items():
        for etiqueta in etiquetas[1:]:
            assert agrupar(grupo, etiqueta) == "DEFECTO"


def test_agrupar_deja_no_visible_y_vacio():
    assert agrupar("daño_fisico", NO_VISIBLE) == NO_VISIBLE
    assert agrupar("corte", "") == ""


def test_agrupar_etiqueta_de_otro_grupo_da_error():
    with pytest.raises(ValueError, match="color"):
        agrupar("color", "BIO_OK")


def test_agrupar_tabla_cambia_prediccion_y_referencia_igual():
    tabla = pd.DataFrame([{**{g: OK[g] for g in GROUPS}, **{f"{g}_ref": OK[g] for g in GROUPS},
                           "otra": "x"}])  # fmt: skip
    tabla.loc[0, "color"] = "WILTING"
    tabla.loc[0, "color_ref"] = "YELLOW_BROWN_LIGHT"
    tabla.loc[0, "corte_ref"] = NO_VISIBLE
    agrupada = agrupar_tabla(tabla)
    assert agrupada.loc[0, "color"] == "DEFECTO"
    assert agrupada.loc[0, "color_ref"] == "DEFECTO"
    assert agrupada.loc[0, "corte_ref"] == NO_VISIBLE
    assert agrupada.loc[0, "daño_bio"] == "OK"
    assert agrupada.loc[0, "otra"] == "x"
    assert tabla.loc[0, "color"] == "WILTING"  # la original no se toca


# --- Métricas binarias ----------------------------------------------------------------------


def test_azar_es_uno_entre_clases_con_soporte():
    assert azar({"A": 3, "B": 0, "C": 2}) == pytest.approx(0.5)
    assert azar({"A": 3, "B": 1, "C": 2, "D": 1}) == pytest.approx(0.25)
    assert azar({"A": 0}) is None


def test_azar_no_aplica_con_una_sola_clase():
    assert azar({"A": 5, "B": 0, "C": 0}) is None


def test_binaria_con_una_sola_clase_no_compara_con_el_azar():
    m = binaria(["DEFECTO", "DEFECTO"], ["DEFECTO", "OK"], ETIQ_GRUPO)
    assert m["exactitud_equilibrada"] == pytest.approx(0.5)  # acierto de la única clase
    assert m["azar"] is None
    assert m["ee_menos_azar"] is None


def test_binaria_con_numeros_a_mano():
    # 3 con defecto (2 detectados) y 4 OK (3 bien dados).
    ref = ["DEFECTO"] * 3 + ["OK"] * 4
    pred = ["DEFECTO", "DEFECTO", "OK", "OK", "OK", "OK", "DEFECTO"]
    m = binaria(ref, pred, ETIQ_GRUPO)
    assert m["n"] == 7
    assert m["matriz_2x2"] == {"vp": 2, "fn": 1, "fp": 1, "vn": 3}
    assert m["sensibilidad"] == pytest.approx(2 / 3)
    assert m["especificidad"] == pytest.approx(3 / 4)
    assert m["exactitud_equilibrada"] == pytest.approx(17 / 24)
    assert m["azar"] == pytest.approx(0.5)
    assert m["ee_menos_azar"] == pytest.approx(17 / 24 - 0.5)
    assert m["soporte"] == {"OK": 4, "DEFECTO": 3}


def test_binaria_referencia_no_visible_fuera_y_prediccion_no_visible_es_fallo():
    ref = ["DEFECTO", "OK", NO_VISIBLE, ""]
    pred = [NO_VISIBLE, NO_VISIBLE, "DEFECTO", "OK"]
    m = binaria(ref, pred, ETIQ_GRUPO)
    assert m["n"] == 2
    assert m["matriz_2x2"] == {"vp": 0, "fn": 1, "fp": 1, "vn": 0}
    assert m["pred_no_visible"] == 2
    assert m["sensibilidad"] == 0 and m["especificidad"] == 0


def test_binaria_sin_positivos_no_define_sensibilidad():
    m = binaria(["OK", "OK"], ["OK", "DEFECTO"], ETIQ_GRUPO)
    assert m["sensibilidad"] is None
    assert m["especificidad"] == pytest.approx(0.5)
    assert m["azar"] is None  # una sola clase presente: no aplica
    assert m["ee_menos_azar"] is None


def test_dos_defectos_confundidos_aciertan_en_binaria():
    ref = ["YELLOW_BROWN_LIGHT", "WILTING", "COLOR_FRESH_OK"]
    pred = ["WILTING", "YELLOW_BROWN_MAJOR", "COLOR_FRESH_OK"]
    m = binaria([agrupar("color", r) for r in ref], [agrupar("color", p) for p in pred],
                ETIQ_GRUPO)  # fmt: skip
    assert m["exactitud_equilibrada"] == pytest.approx(1.0)


# --- Salida global binaria ------------------------------------------------------------------


def test_salida_binaria():
    assert salida_binaria(["ACCEPT", "REVIEW", "NON-CONFORMING"]) == [
        "ACEPTABLE", "NO_ACEPTABLE", "NO_ACEPTABLE"]  # fmt: skip
    with pytest.raises(ValueError):
        salida_binaria(["MAL"])


def test_global_binaria_y_no_aceptables_que_salen_aceptables():
    ref = ["ACCEPT", "ACCEPT", "REVIEW", "REVIEW", "NON-CONFORMING", "NON-CONFORMING", "REVIEW"]
    pred = ["ACCEPT", "REVIEW", "ACCEPT", "NON-CONFORMING", "ACCEPT", "REVIEW", "REVIEW"]
    m = global_binaria(ref, pred)
    assert m["matriz_2x2"] == {"vp": 3, "fn": 2, "fp": 1, "vn": 1}
    assert m["no_aceptables_aceptadas"] == {"total": 2, "REVIEW": 1, "NON-CONFORMING": 1}
    assert m["sensibilidad"] == pytest.approx(3 / 5)  # REVIEW predicho NC cuenta como acierto
    assert m["especificidad"] == pytest.approx(1 / 2)


def test_global_binaria_ignora_tomas_sin_referencia():
    m = global_binaria(["ACCEPT", ""], ["ACCEPT", "REVIEW"])
    assert m["n"] == 1


# --- Defecto de aspecto ---------------------------------------------------------------------


def _toma(lechuga="LI-001", estado="0", pliegue="1", pred=None, ref=None,
          salida="ACCEPT", salida_ref="ACCEPT") -> dict:  # fmt: skip
    pred = {**OK, **(pred or {})}
    ref = {**OK, **(ref or {})}
    fila = {"pliegue": pliegue, "lechuga_id": lechuga, "estado": estado}
    for g in GROUPS:
        fila[g] = pred[g]
        fila[f"{g}_ref"] = ref[g]
    return {**fila, "salida_global": salida, "salida_global_ref": salida_ref}


def test_defecto_aspecto_de_referencia_y_prediccion():
    tomas = pd.DataFrame([
        _toma(ref={"color": "WILTING"}),
        _toma(ref={"corte": "ROOT_REMAINS", "recorte": "UNDER_TRIMMED"}),  # no cuentan
        _toma(ref={"daño_fisico": NO_VISIBLE}, pred={"daño_bio": "ROT_DECAY"}),  # NO_VISIBLE = sana
    ])  # fmt: skip
    assert defecto_aspecto(tomas, "_ref") == ["DEFECTO", "SANA", "SANA"]
    assert defecto_aspecto(tomas, "") == ["SANA", "SANA", "DEFECTO"]
    assert ETIQ_ASPECTO == ("SANA", "DEFECTO")


# --- Datos sintéticos completos -------------------------------------------------------------

# (lechuga, estado, sesión, pliegue)
TOMAS = [("LI-001", "0", "piloto", "1"), ("LI-001", "48h", "tanda1", "1"),
         ("LB-001", "0", "piloto", "2"), ("LB-001", "48h", "tanda1", "2")]  # fmt: skip
VARIEDAD = {"LI-001": "iceberg", "LB-001": "batavia"}
VISTAS = {"C": "cenital", "F": "lateral_a"}


def _folds() -> dict:
    return {"semilla": 0, "k": 2, "variedad_por_lechuga": VARIEDAD, "lechugas_rot_decay": [],
            "pliegues": [{"pliegue": 1, "prueba": ["LI-001"], "train": ["LB-001"]},
                         {"pliegue": 2, "prueba": ["LB-001"], "train": ["LI-001"]}],
            "avisos": []}  # fmt: skip


def _metadata() -> pd.DataFrame:
    return pd.DataFrame([{"image_id": f"{lech}_{e}_{v}", "sesion": s}
                         for lech, e, s, _ in TOMAS for v in VISTAS])  # fmt: skip


def _clasificador(variante: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fotos y tomas de un clasificador; ``variante`` cambia algunas predicciones."""
    refs = [{}, {"color": "YELLOW_BROWN_LIGHT"}, {}, {"daño_bio": "ROT_DECAY"}]
    salidas_ref = ["ACCEPT", "REVIEW", "ACCEPT", "NON-CONFORMING"]
    preds = [{}, {"color": "WILTING"}, {"hojas_ext": "OUTER_DAMAGE_LIGHT"},
             {"daño_bio": "ROT_DECAY" if variante == 0 else "BIO_OK"}]
    salidas = ["ACCEPT", "REVIEW", "REVIEW", "NON-CONFORMING" if variante == 0 else "ACCEPT"]
    tomas, fotos = [], []
    for (lechuga, estado, _, pliegue), ref, pred, s, sr in zip(TOMAS, refs, preds, salidas,
                                                               salidas_ref, strict=True):
        toma = _toma(lechuga, estado, pliegue, pred, ref, s, sr)
        tomas.append(toma)
        for letra, vista in VISTAS.items():
            foto = {k: v for k, v in toma.items() if not k.startswith("salida")}
            foto_ref = {**{f"{g}_ref": toma[f"{g}_ref"] for g in GROUPS}, "corte_ref": NO_VISIBLE}
            fotos.append({**foto, **foto_ref, "image_id": f"{lechuga}_{estado}_{letra}",
                          "vista": vista})  # fmt: skip
    return pd.DataFrame(fotos), pd.DataFrame(tomas)


def _revisor(anomalas: list[int], salidas_exp008: list[str]) -> pd.DataFrame:
    filas = []
    defectos = [0, 1, 0, 1]
    refs = ["ACCEPT", "REVIEW", "ACCEPT", "NON-CONFORMING"]
    for (lechuga, estado, sesion, pliegue), a, d, r, s in zip(TOMAS, anomalas, defectos, refs,
                                                              salidas_exp008, strict=True):
        combinada = "REVIEW" if a and s == "ACCEPT" else s
        filas.append({"pliegue": pliegue, "lechuga_id": lechuga, "estado": estado,
                      "anomala": str(a), "defecto_ref": str(d), "defectos_ref": "",
                      "salida_exp008": s, "salida_combinada": combinada,
                      "salida_global_ref": r, "sesion": sesion})  # fmt: skip
    return pd.DataFrame(filas)


def _escribir(carpeta: Path, **csvs) -> None:
    carpeta.mkdir(parents=True, exist_ok=True)
    for nombre, tabla in csvs.items():
        tabla.to_csv(carpeta / f"{nombre}.csv", index=False, encoding="utf-8")


@pytest.fixture
def raiz(tmp_path: Path) -> Path:
    """Repositorio falso: metadata, dos clasificadores, un revisor B y el YAML."""
    (tmp_path / "data").mkdir()
    _metadata().to_csv(tmp_path / "data" / "metadata.csv", index=False, encoding="utf-8")
    for nombre, variante in (("expA", 0), ("expB", 1)):
        fotos, tomas = _clasificador(variante)
        carpeta = tmp_path / "runs" / nombre
        _escribir(carpeta, predicciones_foto=fotos, predicciones_toma=tomas)
        resumen = calcular_resumen_cv(fotos.astype(str), tomas.astype(str), _metadata(), _folds(),
                                      {})  # fmt: skip
        (carpeta / "resumen_cv.json").write_text(json.dumps(resumen, ensure_ascii=False),
                                                 encoding="utf-8")  # fmt: skip
        (carpeta / "folds.json").write_text(json.dumps(_folds()), encoding="utf-8")
    _, tomas_a = _clasificador(0)
    carpeta = tmp_path / "runs" / "revB"
    _escribir(carpeta, predicciones_toma=_revisor([0, 1, 1, 0], list(tomas_a["salida_global"])))
    (carpeta / "resumen_cv.json").write_text(
        json.dumps({"combinacion": {"exp008_carpeta": "runs/expA"}}), encoding="utf-8")
    (carpeta / "folds.json").write_text(json.dumps(_folds()), encoding="utf-8")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "ok.yaml").write_text(
        "metadata: data/metadata.csv\n"
        "clasificadores:\n  A: runs/expA\n  B: runs/expB\n"
        "revisor_b:\n  RB: runs/revB\n", encoding="utf-8")  # fmt: skip
    return tmp_path


# --- Podredumbre ----------------------------------------------------------------------------


def test_rot_decay_solo_las_tomas_con_rot_y_lo_que_dice_cada_ejecucion():
    _, tomas_a = _clasificador(0)
    _, tomas_b = _clasificador(1)
    revisor = _revisor([0, 1, 1, 0], list(tomas_a["salida_global"]))
    filas = rot_decay({"A": tomas_a, "B": tomas_b}, {"RB": revisor})
    assert len(filas) == 1
    fila = filas[0]
    assert (fila["lechuga_id"], fila["estado"]) == ("LB-001", "48h")
    assert fila["clasificadores"]["A"] == {"etiqueta": "ROT_DECAY", "agrupada": "DEFECTO"}
    assert fila["clasificadores"]["B"] == {"etiqueta": "BIO_OK", "agrupada": "OK"}
    assert fila["revisor_b"] == {"RB": False}


# --- Comprobaciones -------------------------------------------------------------------------


def _ejecuciones():
    clasificadores = {"A": _clasificador(0), "B": _clasificador(1)}
    _, tomas_a = clasificadores["A"]
    revisores = {"RB": _revisor([0, 1, 1, 0], list(tomas_a["salida_global"]))}
    folds = {"A": _folds(), "B": _folds(), "RB": _folds()}
    return clasificadores, revisores, folds


def test_comprobar_coincidencia_pasa_con_las_mismas_tomas():
    comprobar_coincidencia(*_ejecuciones())


def test_comprobar_coincidencia_falta_una_toma():
    clasificadores, revisores, folds = _ejecuciones()
    fotos, tomas = clasificadores["B"]
    clasificadores["B"] = (fotos, tomas.iloc[:-1])
    with pytest.raises(ValueError, match="B.*LB-001 48h"):
        comprobar_coincidencia(clasificadores, revisores, folds)


def test_comprobar_coincidencia_toma_repetida():
    clasificadores, revisores, folds = _ejecuciones()
    revisores["RB"] = pd.concat([revisores["RB"], revisores["RB"].iloc[:1]])
    with pytest.raises(ValueError, match="repetida"):
        comprobar_coincidencia(clasificadores, revisores, folds)


def test_comprobar_coincidencia_referencia_distinta():
    clasificadores, revisores, folds = _ejecuciones()
    fotos, tomas = clasificadores["B"]
    tomas = tomas.copy()
    tomas.loc[0, "color_ref"] = "WILTING"
    clasificadores["B"] = (fotos, tomas)
    with pytest.raises(ValueError, match="referencia"):
        comprobar_coincidencia(clasificadores, revisores, folds)


def test_comprobar_coincidencia_defecto_ref_del_revisor_b_no_cuadra():
    clasificadores, revisores, folds = _ejecuciones()
    revisores["RB"].loc[0, "defecto_ref"] = "1"
    with pytest.raises(ValueError, match="defecto_ref"):
        comprobar_coincidencia(clasificadores, revisores, folds)


def test_comprobar_coincidencia_variedades_distintas():
    clasificadores, revisores, folds = _ejecuciones()
    folds["B"] = {**_folds(), "variedad_por_lechuga": {"LI-001": "iceberg", "LB-001": "otra"}}
    with pytest.raises(ValueError, match="variedad"):
        comprobar_coincidencia(clasificadores, revisores, folds)


def test_comprobar_multiclase_coincide_y_falla_si_difiere():
    fotos, tomas = _clasificador(0)
    recalculado = calcular_resumen_cv(fotos, tomas, _metadata(), _folds(), {})
    guardado = json.loads(json.dumps(recalculado, ensure_ascii=False))
    comprobar_multiclase("A", recalculado, guardado)
    guardado["sesiones"]["tanda1"]["por_toma"]["color"]["exactitud_equilibrada"] = 0.123
    with pytest.raises(ValueError, match="A.*tanda1.*color"):
        comprobar_multiclase("A", recalculado, guardado)


# --- Configuración --------------------------------------------------------------------------


def test_config_valida(raiz):
    config = cargar_config(raiz / "configs" / "ok.yaml")
    assert config.clasificadores == {"A": "runs/expA", "B": "runs/expB"}
    assert config.revisor_b == {"RB": "runs/revB"}


def test_config_real_se_carga():
    config = cargar_config(Path(__file__).resolve().parents[2] / "configs/eval/ok_defecto.yaml")
    assert list(config.clasificadores) == ["exp008", "revA-dinov2", "revA-siglip2"]
    assert list(config.revisor_b) == ["revB-wrn50", "revB-dinov2"]
    assert config.clasificadores["exp008"] == "runs/exp008-repeticion"


@pytest.mark.parametrize("texto, error", [
    ("clasificadores:\n  A: runs/a\nrevisor_b: {}\n", "metadata"),
    ("metadata: m.csv\nclasificadores:\n  A: runs/a\nrevisor_b: {}\nerrata: 1\n", "errata"),
    ("metadata: m.csv\nclasificadores:\n  A: C:/runs/a\nrevisor_b: {}\n", "relativa"),
    ("metadata: m.csv\nclasificadores:\n  A: runs/a\nrevisor_b:\n  A: runs/b\n", "repetido"),
    ("metadata: m.csv\nclasificadores: {}\nrevisor_b: {}\n", "clasificador"),
])  # fmt: skip
def test_config_mal_escrita(tmp_path, texto, error):
    ruta = tmp_path / "c.yaml"
    ruta.write_text(texto, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        cargar_config(ruta)


def resumen_piloto_sin_azar(texto_json: str) -> bool:
    piloto = json.loads(texto_json)["salida_global"]["A"]["piloto"]
    return all(piloto[t]["azar"] is None and piloto[t]["ee_menos_azar"] is None
               for t in ("binaria", "multiclase"))


# --- De extremo a extremo -------------------------------------------------------------------


def test_main_escribe_tabla_y_resumen_sin_rutas_absolutas(raiz):
    codigo = main(["--config", str(raiz / "configs" / "ok.yaml"), "--salida", "runs/analisis",
                   "--raiz", str(raiz)])  # fmt: skip
    assert codigo == 0
    tabla = (raiz / "runs" / "analisis" / "tabla.md").read_text(encoding="utf-8")
    texto_json = (raiz / "runs" / "analisis" / "resumen.json").read_text(encoding="utf-8")
    for texto in (tabla, texto_json):
        assert not contiene_ruta_absoluta(texto)
        assert str(raiz) not in texto and raiz.as_posix() not in texto
    assert "mantecosa (batavia en el código)" in tabla
    assert "La EE binaria sube casi siempre" in tabla
    assert "Con una sola clase presente, la EE es el acierto de esa clase" in tabla
    # piloto: la salida global solo tiene ACCEPT en la referencia -> azar «no aplica».
    assert resumen_piloto_sin_azar(texto_json)
    assert "no aplica" in tabla
    resumen = json.loads(texto_json)
    assert set(resumen["subconjuntos"]) == {"todas", "piloto", "tanda1", "batavia", "iceberg"}
    # Clasificador B: la toma NON-CONFORMING (LB-001 48h) sale ACCEPT.
    global_b = resumen["salida_global"]["B"]["todas"]
    assert global_b["binaria"]["no_aceptables_aceptadas"]["total"] == 1
    assert "ee_menos_azar" in global_b["multiclase"]
    assert "A + RB" in resumen["salida_global"]
    # Defecto de aspecto: referencias iguales en clasificador y revisor B.
    asp_a = resumen["aspecto"]["A"]["todas"]
    asp_rb = resumen["aspecto"]["RB"]["todas"]
    assert asp_a["soporte"] == asp_rb["soporte"] == {"SANA": 2, "DEFECTO": 2}
    assert asp_rb["matriz_2x2"] == {"vp": 1, "fn": 1, "fp": 1, "vn": 1}
    color = resumen["grupos"]["A"]["todas"]["por_toma"]["color"]
    assert color["multiclase"]["azar"] == pytest.approx(0.5)
    assert color["binaria"]["exactitud_equilibrada"] == pytest.approx(1.0)
    assert len(resumen["rot_decay"]) == 1


def test_main_error_si_las_tomas_no_coinciden(raiz, capsys):
    ruta = raiz / "runs" / "expB" / "predicciones_toma.csv"
    tabla = pd.read_csv(ruta, dtype=str, keep_default_na=False, encoding="utf-8")
    tabla.iloc[:-1].to_csv(ruta, index=False, encoding="utf-8")
    codigo = main(["--config", str(raiz / "configs" / "ok.yaml"), "--salida", "runs/analisis",
                   "--raiz", str(raiz)])  # fmt: skip
    assert codigo == 1
    assert "ERROR" in capsys.readouterr().err
    assert not (raiz / "runs" / "analisis" / "tabla.md").exists()
