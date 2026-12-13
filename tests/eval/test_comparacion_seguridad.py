"""Pruebas de src/eval/comparacion_seguridad.py: (a) clasificador solo, (b) + daño_bio del revisor A
y (c) + revisor B, sobre las mismas tomas y pliegues.

Datos sintéticos (CSV y JSON escritos en tmp_path), seis tomas con el resultado calculado a mano:

| Toma        | Ref | (a) clasif. | daño_bio rev. A | anómala | (b)    | (c)    |
|-------------|-----|-------------|-----------------|---------|--------|--------|
| LI-001 0    | ACC | ACC         | BIO_OK          | 0       | ACC    | ACC    |
| LI-001 48h  | REV | ACC         | ROT_DECAY       | 1       | REV    | REV    |
| LB-001 0    | ACC | ACC         | DISEASE_VISIBLE | 0       | REV    | ACC    |
| LB-002 0    | NC  | ACC         | BIO_OK          | 1       | ACC    | REV    |
| LI-002 0    | ACC | REV         | NO_VISIBLE      | 1       | REV    | REV    |
| LI-002 96h  | NC  | NC          | ROT_DECAY       | 0       | NC     | NC     |

(a): 3 aciertos, 2 rebajas, 1 subida; EE = (2/3 + 0 + 1/2) / 3.
(b): 3 aciertos, 1 rebaja, 2 subidas; EE = (1/3 + 1 + 1/2) / 3.
(c): 4 aciertos, 1 rebaja, 1 subida; EE = (2/3 + 1 + 1/2) / 3.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.eval import comparacion_seguridad as cs
from src.experimentos.privacidad import contiene_ruta_absoluta

RAIZ_REPO = Path(__file__).resolve().parents[2]
ACC, REV, NC = "ACCEPT", "REVIEW", "NON-CONFORMING"

# (pliegue, lechuga, estado, ref, salida clasificador, daño_bio revisor A, anómala)
TOMAS = [
    ("1", "LI-001", "0", ACC, ACC, "BIO_OK", 0),
    ("1", "LI-001", "48h", REV, ACC, "ROT_DECAY", 1),
    ("1", "LB-001", "0", ACC, ACC, "DISEASE_VISIBLE", 0),
    ("2", "LB-002", "0", NC, ACC, "BIO_OK", 1),
    ("2", "LI-002", "0", ACC, REV, "NO_VISIBLE", 1),
    ("2", "LI-002", "96h", NC, NC, "ROT_DECAY", 0),
]
VARIEDAD = {"LI-001": "iceberg", "LI-002": "iceberg", "LB-001": "batavia", "LB-002": "batavia"}
SESION = {"LI-001": "piloto", "LB-001": "piloto", "LI-002": "tanda1", "LB-002": "tanda1"}
FOLDS = {
    "semilla": 42, "k": 2, "variedad_por_lechuga": VARIEDAD, "lechugas_rot_decay": ["LI-001"],
    "pliegues": [
        {"pliegue": 1, "prueba": ["LB-001", "LI-001"], "train": ["LB-002", "LI-002"]},
        {"pliegue": 2, "prueba": ["LB-002", "LI-002"], "train": ["LB-001", "LI-001"]},
    ],
    "avisos": [],
}  # fmt: skip


def _combinar(salida: str, anomala: int) -> str:
    return REV if anomala and salida == ACC else salida


def _tomas_clasificador(bio_de_a: bool) -> pd.DataFrame:
    """predicciones_toma.csv de un clasificador (solo las columnas que se leen y alguna más)."""
    filas = []
    for pliegue, lechuga, estado, ref, salida, bio, _ in TOMAS:
        filas.append({"pliegue": pliegue, "lechuga_id": lechuga, "estado": estado,
                      "corte": "CUT_OK", "corte_ref": "CUT_OK",
                      "daño_bio": bio if bio_de_a else "BIO_OK", "daño_bio_ref": "BIO_OK",
                      "salida_global": salida if not bio_de_a else NC,
                      "salida_global_ref": ref})  # fmt: skip
    return pd.DataFrame(filas)


def _escribir(raiz: Path) -> Path:
    """Las tres carpetas de runs/, metadata.csv y el YAML; devuelve la ruta del YAML."""
    a, ra, rb = raiz / "runs" / "a", raiz / "runs" / "ra", raiz / "runs" / "rb"
    for carpeta in (a, ra, rb):
        carpeta.mkdir(parents=True)
        (carpeta / "folds.json").write_text(json.dumps(FOLDS), encoding="utf-8")
    _tomas_clasificador(False).to_csv(a / "predicciones_toma.csv", index=False)
    _tomas_clasificador(True).to_csv(ra / "predicciones_toma.csv", index=False)
    fotos = pd.DataFrame([{"image_id": f"{lechuga}_{estado}_{v}", "lechuga_id": lechuga,
                           "estado": estado} for _, lechuga, estado, *_ in TOMAS
                          for v in "CF"])  # fmt: skip
    fotos.to_csv(a / "predicciones_foto.csv", index=False)
    (a / "resumen_cv.json").write_text(json.dumps({"smoke": False}), encoding="utf-8")
    (ra / "resumen_cv.json").write_text(json.dumps({"smoke": False}), encoding="utf-8")
    rb_tomas = pd.DataFrame([{
        "pliegue": p, "lechuga_id": lechuga, "estado": estado, "anomala": anomala,
        "salida_exp008": salida, "salida_combinada": _combinar(salida, anomala),
        "salida_global_ref": ref,
    } for p, lechuga, estado, ref, salida, _, anomala in TOMAS])  # fmt: skip
    rb_tomas.to_csv(rb / "predicciones_toma.csv", index=False)
    (rb / "resumen_cv.json").write_text(json.dumps(
        {"smoke": False, "combinacion": {"exp008_carpeta": "runs/a"}}), encoding="utf-8")
    metadata = pd.DataFrame([{"image_id": f, "sesion": SESION[f.split("_")[0]]}
                             for f in fotos["image_id"]])  # fmt: skip
    (raiz / "data").mkdir()
    metadata.to_csv(raiz / "data" / "metadata.csv", index=False)
    ruta = raiz / "comparacion.yaml"
    ruta.write_text("metadata: data/metadata.csv\nclasificador: runs/a\nrevisor_a: runs/ra\n"
                    "revisor_b: runs/rb\n", encoding="utf-8")  # fmt: skip
    return ruta


def _calcular(raiz: Path) -> dict:
    return cs.comparar(cs.cargar_config(raiz / "comparacion.yaml"), raiz)


# --- Regla (b) ----------------------------------------------------------------------------


@pytest.mark.parametrize("salida, bio, esperada", [
    (ACC, "ROT_DECAY", REV), (ACC, "DISEASE_VISIBLE", REV), (ACC, "VISIBLE_PEST", REV),
    (ACC, "PEST_DAMAGE", REV), (ACC, "BIO_OK", ACC), (ACC, "NO_VISIBLE", ACC),
    (REV, "ROT_DECAY", REV), (NC, "ROT_DECAY", NC), (NC, "BIO_OK", NC), (REV, "BIO_OK", REV),
])  # fmt: skip
def test_regla_dano_bio_solo_sube_accept_a_review(salida, bio, esperada):
    assert cs.regla_dano_bio(salida, bio) == esperada


@pytest.mark.parametrize("salida, bio", [(ACC, "CUT_OK"), (ACC, ""), ("OK", "BIO_OK")])
def test_regla_dano_bio_con_valores_no_validos_da_error(salida, bio):
    with pytest.raises(ValueError):
        cs.regla_dano_bio(salida, bio)


# --- Cálculo ------------------------------------------------------------------------------


def test_los_tres_sistemas_con_los_numeros_calculados_a_mano(tmp_path):
    _escribir(tmp_path)
    resumen = _calcular(tmp_path)

    todas = resumen["sistemas"]
    assert list(todas) == ["a", "b", "c"]
    esperados = {"a": (3, 2, 1, (2 / 3 + 0 + 1 / 2) / 3),
                 "b": (3, 1, 2, (1 / 3 + 1 + 1 / 2) / 3),
                 "c": (4, 1, 1, (2 / 3 + 1 + 1 / 2) / 3)}  # fmt: skip
    for clave, (aciertos, rebajan, suben, ee) in esperados.items():
        m = todas[clave]["subconjuntos"]["todas"]
        assert (m["n"], m["aciertos"], m["rebajan"], m["suben"]) == (6, aciertos, rebajan, suben)
        assert m["exactitud_equilibrada"] == pytest.approx(ee)
        assert len(m["matriz"]) == 3


def test_subconjuntos_por_sesion_y_variedad(tmp_path):
    _escribir(tmp_path)
    resumen = _calcular(tmp_path)

    assert resumen["subconjuntos"] == {"todas": 6, "piloto": 3, "tanda1": 3, "batavia": 2,
                                       "iceberg": 4}  # fmt: skip
    piloto = resumen["sistemas"]["b"]["subconjuntos"]["piloto"]
    assert (piloto["n"], piloto["aciertos"], piloto["rebajan"], piloto["suben"]) == (3, 2, 0, 1)


def test_el_resumen_dice_que_regla_se_uso_y_cuantas_tomas_cambia(tmp_path):
    _escribir(tmp_path)
    resumen = _calcular(tmp_path)
    assert resumen["sistemas"]["b"]["cambiadas_respecto_a_a"] == 2
    assert resumen["sistemas"]["c"]["cambiadas_respecto_a_a"] == 2
    assert resumen["sistemas"]["b"]["dano_bio_no_visible"] == 1
    assert "BIO_OK" in resumen["sistemas"]["b"]["regla"]
    assert resumen["comprobaciones"]["tomas"] == 6


def test_main_escribe_la_tabla_con_las_tres_filas_juntas(tmp_path, capsys):
    _escribir(tmp_path)
    salida = tmp_path / "runs" / "comparacion"

    codigo = cs.main(["--config", "comparacion.yaml", "--salida", "runs/comparacion",
                      "--raiz", str(tmp_path)])  # fmt: skip

    assert codigo == 0, capsys.readouterr().err
    tabla = (salida / "tabla.md").read_text(encoding="utf-8")
    texto = (salida / "resumen.json").read_text(encoding="utf-8")
    assert not contiene_ruta_absoluta(tabla) and not contiene_ruta_absoluta(texto)
    lineas = tabla.splitlines()
    inicio = next(i for i, x in enumerate(lineas) if x.startswith("| Sistema"))
    filas = lineas[inicio + 2: inicio + 5]
    assert [f.split("|")[1].strip()[:3] for f in filas] == ["(a)", "(b)", "(c)"]
    assert "| 6 | 0,389 | 3 | 2 | 1 |" in filas[0]
    assert "| 6 | 0,611 | 3 | 1 | 2 |" in filas[1]
    assert "| 6 | 0,722 | 4 | 1 | 1 |" in filas[2]


# --- Comprobaciones ------------------------------------------------------------------------


def _cambiar_csv(ruta: Path, fila: int, columna: str, valor) -> None:
    tabla = pd.read_csv(ruta, dtype=str, keep_default_na=False)
    tabla.loc[fila, columna] = valor
    tabla.to_csv(ruta, index=False)


@pytest.mark.parametrize("archivo, fila, columna, valor, mensaje", [
    ("ra/predicciones_toma.csv", 0, "estado", "24h", "tomas"),
    ("rb/predicciones_toma.csv", 2, "pliegue", "2", "pliegue"),
    ("ra/predicciones_toma.csv", 1, "salida_global_ref", NC, "referencia"),
    ("ra/predicciones_toma.csv", 1, "daño_bio_ref", "ROT_DECAY", "daño_bio_ref"),
    ("rb/predicciones_toma.csv", 0, "salida_exp008", REV, "salida_exp008"),
    ("rb/predicciones_toma.csv", 0, "salida_combinada", REV, "salida_combinada"),
    ("ra/predicciones_toma.csv", 0, "daño_bio", "CUT_OK", "CUT_OK"),
])  # fmt: skip
def test_si_no_miden_lo_mismo_para_con_un_error_claro(tmp_path, archivo, fila, columna, valor,
                                                      mensaje):  # fmt: skip
    _escribir(tmp_path)
    _cambiar_csv(tmp_path / "runs" / archivo, fila, columna, valor)
    with pytest.raises(ValueError, match=mensaje):
        _calcular(tmp_path)


def test_una_toma_repetida_da_error(tmp_path):
    _escribir(tmp_path)
    _cambiar_csv(tmp_path / "runs" / "a" / "predicciones_toma.csv", 1, "estado", "0")
    with pytest.raises(ValueError, match="repetida"):
        _calcular(tmp_path)


def test_otro_folds_json_da_error(tmp_path):
    _escribir(tmp_path)
    otro = json.loads(json.dumps(FOLDS))
    otro["pliegues"][0]["prueba"], otro["pliegues"][1]["prueba"] = (
        otro["pliegues"][1]["prueba"], otro["pliegues"][0]["prueba"])
    (tmp_path / "runs" / "ra" / "folds.json").write_text(json.dumps(otro), encoding="utf-8")
    with pytest.raises(ValueError, match="folds.json"):
        _calcular(tmp_path)


def test_revisor_b_combinado_con_otro_clasificador_da_error(tmp_path):
    _escribir(tmp_path)
    (tmp_path / "runs" / "rb" / "resumen_cv.json").write_text(json.dumps(
        {"smoke": False, "combinacion": {"exp008_carpeta": "runs/exp008-repeticion"}}),
        encoding="utf-8")  # fmt: skip
    with pytest.raises(ValueError, match="exp008-repeticion"):
        _calcular(tmp_path)


def test_una_ejecucion_smoke_se_avisa_en_la_tabla(tmp_path):
    _escribir(tmp_path)
    (tmp_path / "runs" / "ra" / "resumen_cv.json").write_text(json.dumps({"smoke": True}),
                                                              encoding="utf-8")  # fmt: skip
    resumen = _calcular(tmp_path)
    assert resumen["smoke"] == ["runs/ra"]
    assert "smoke" in cs.generar_tabla_md(resumen)


def test_main_con_un_error_sale_con_1(tmp_path, capsys):
    _escribir(tmp_path)
    (tmp_path / "runs" / "rb" / "predicciones_toma.csv").unlink()
    codigo = cs.main(["--config", "comparacion.yaml", "--salida", "runs/c",
                      "--raiz", str(tmp_path)])  # fmt: skip
    assert codigo == 1
    error = capsys.readouterr().err
    assert "ERROR" in error and not contiene_ruta_absoluta(error)


# --- Configuración ------------------------------------------------------------------------


@pytest.mark.parametrize("texto, error", [
    ("clasificador: runs/a\nrevisor_a: runs/ra\nrevisor_b: runs/rb\n", "metadata"),
    ("metadata: m.csv\nclasificador: runs/a\nrevisor_a: runs/ra\nrevisor_b: runs/rb\nx: 1\n",
     "x"),
    ("metadata: m.csv\nclasificador: C:/runs/a\nrevisor_a: runs/ra\nrevisor_b: runs/rb\n",
     "relativa"),
])  # fmt: skip
def test_config_mal_escrita(tmp_path, texto, error):
    ruta = tmp_path / "c.yaml"
    ruta.write_text(texto, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        cs.cargar_config(ruta)


def test_config_real_v3_se_carga():
    config = cs.cargar_config(RAIZ_REPO / "configs" / "eval" / "comparacion_v3.yaml")
    assert config.clasificador == "runs/exp013-repeticion-v3"
    assert config.revisor_a == "runs/exp014-revA-dinov2-v3"
    assert config.revisor_b == "runs/exp015-revB-dinov2-v3"
    assert config.metadata == "data/metadata.csv"
