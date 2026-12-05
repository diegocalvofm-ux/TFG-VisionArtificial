"""Pruebas de src/train/revisor_a/clasificador.py: el clasificador de cada grupo en un pliegue.

Los vectores son números inventados (sin extractor ni imágenes). Lo que se comprueba: NO_VISIBLE
no llega al ajuste, la estandarización sale solo del train, las propias pesan x5 como en la
v2-04, los pesos de clase son los mismos que en la v2-04 y una clase sin ejemplos sale con
probabilidad 0 y el mismo aviso.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from src.data.schema import GROUPS, NO_VISIBLE  # noqa: E402
from src.train.etapa2.datos import codificar  # noqa: E402
from src.train.revisor_a import clasificador as modulo  # noqa: E402
from src.train.revisor_a.clasificador import (  # noqa: E402
    ajustar_grupo,
    ajustar_pliegue,
    pesos_de_clase,
    predecir_grupos,
    predecir_indices,
)
from src.train.revisor_a.config import OpcionesClasificador  # noqa: E402

OPCIONES = OpcionesClasificador(
    tipo="logistica", estandarizar=True, pesos_clase="inv_raiz", C=1.0, max_iter=500,
    k_vecinos=3, pesos_knn="uniforme", semilla=42,
)
GRUPO = "recorte"  # TRIM_OK, UNDER_TRIMMED, OVER_TRIMMED


def _opciones(**cambios) -> OpcionesClasificador:
    return OpcionesClasificador(**{**OPCIONES.__dict__, **cambios})


def _tabla(filas: list[tuple[str, dict]]) -> pd.DataFrame:
    """Tabla de train con ``fuente`` y las seis columnas (NO_VISIBLE por defecto)."""
    registros = []
    for fuente, etiquetas in filas:
        registros.append({"fuente": fuente, "particion": "train",
                          **{g: etiquetas.get(g, NO_VISIBLE) for g in GROUPS}})  # fmt: skip
    return pd.DataFrame(registros)


# --- Pesos de clase -------------------------------------------------------------------------


def test_pesos_de_clase_con_numeros_conocidos():
    # inv_raiz: 1/raíz(n), reescalados para que el peso medio por muestra sea 1.
    cuentas = [4, 1, 0]
    crudos = [0.5, 1.0, 0.0]
    escala = 5 / (4 * 0.5 + 1 * 1.0)
    assert pesos_de_clase(cuentas, "inv_raiz") == pytest.approx([c * escala for c in crudos])
    assert pesos_de_clase(cuentas, "ninguno") == [1.0, 1.0, 1.0]
    # balanced (sklearn): n / (clases presentes * n_c); la ausente, 0.
    assert pesos_de_clase(cuentas, "balanced") == pytest.approx([5 / 8, 5 / 2, 0.0])
    # balanced es "inverso" con el mismo reescalado.
    assert pesos_de_clase(cuentas, "balanced") == pytest.approx(pesos_de_clase(cuentas, "inverso"))


def test_balanced_coincide_con_compute_class_weight_de_sklearn():
    from sklearn.utils.class_weight import compute_class_weight

    y = np.array([0] * 7 + [1] * 2 + [2] * 1)
    esperado = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y)
    assert pesos_de_clase([7, 2, 1], "balanced") == pytest.approx(list(esperado))


def test_los_pesos_coinciden_con_los_de_la_v2_04_en_una_tabla_sintetica(tmp_path, sinteticos):
    """Mismos pesos que ``preparar_desde_tabla`` (exp008): misma función y tras el x5."""
    pytest.importorskip("torch")
    from src.train.etapa2.config import cargar_config_etapa2
    from src.train.etapa2.datos import leer_recortes
    from src.train.etapa2.entrenar import preparar_desde_tabla

    sinteticos.escribir_dataset(tmp_path / "data" / "processed" / "etapa2_v1")
    for modo in ("inv_raiz", "inverso", "ninguno"):
        cambios = {"datos.sobremuestreo_propio": 5, "perdida.pesos_clase": modo}
        ruta = sinteticos.escribir_config_etapa2(tmp_path, cambios)
        config = cargar_config_etapa2(ruta)
        tabla, sin_etiquetas = leer_recortes(tmp_path / config.dataset)
        v204 = preparar_desde_tabla(config, tabla, sin_etiquetas, smoke=False, cv=True)
        train = v204["tablas"]["train"]

        x = np.random.default_rng(0).normal(size=(len(train), 4))
        _, resumen = ajustar_pliegue(x, train, _opciones(pesos_clase=modo), fuente="propio",
                                     factor=5)  # fmt: skip

        for grupo in GROUPS:
            assert resumen["pesos_clase"][grupo] == pytest.approx(
                v204["resumen"]["pesos_clase"][grupo]), (modo, grupo)
        assert resumen["clases_sin_muestras_train"] == v204["resumen"]["clases_sin_muestras_train"]
        assert resumen["muestras_por_ajuste"] == v204["resumen"]["muestras_por_epoca"]
        assert resumen["clases_mayoritarias"] == v204["resumen"]["clases_mayoritarias"]


# --- Un grupo -------------------------------------------------------------------------------


def test_no_visible_no_llega_al_ajuste(monkeypatch):
    vistos = []
    real = modulo._crear_estimador

    def espia(opciones, presentes, pesos):
        estimador = real(opciones, presentes, pesos)
        ajuste = estimador.fit

        def fit(x, y, *args, **kwargs):
            vistos.append((len(x), sorted(set(y.tolist()))))
            return ajuste(x, y, *args, **kwargs)

        estimador.fit = fit
        return estimador

    monkeypatch.setattr(modulo, "_crear_estimador", espia)
    x = np.arange(12, dtype=float).reshape(6, 2)
    y = np.array([0, -1, 1, -1, 0, 1])  # -1 = NO_VISIBLE
    ajustar_grupo(x, y, [1.0, 1.0, 1.0], OPCIONES, GRUPO)
    assert vistos == [(4, [0, 1])]


def test_la_estandarizacion_sale_solo_de_las_filas_de_train_visibles():
    x = np.array([[0.0, 10.0], [2.0, 10.0], [4.0, 40.0], [100.0, 100.0]])
    y = np.array([0, 1, 0, -1])  # la última no es visible: no cuenta en la media
    modelo, _ = ajustar_grupo(x, y, [1.0, 1.0, 1.0], OPCIONES, GRUPO)
    np.testing.assert_allclose(modelo.escalador.mean_, [2.0, 20.0])
    np.testing.assert_allclose(modelo.escalador.scale_, np.std(x[:3], axis=0))
    antes = modelo.escalador.mean_.copy()
    modelo.probabilidades(np.array([[1000.0, -1000.0]]))  # predecir no reajusta nada
    np.testing.assert_array_equal(modelo.escalador.mean_, antes)


def test_sin_estandarizar_no_hay_escalador():
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    modelo, _ = ajustar_grupo(x, np.array([0, 0, 1, 1]), [1.0] * 3, _opciones(estandarizar=False),
                              GRUPO)  # fmt: skip
    assert modelo.escalador is None


def test_una_clase_sin_ejemplos_sale_con_probabilidad_0_en_su_columna():
    x = np.array([[0.0], [0.1], [5.0], [5.1]])
    modelo, _ = ajustar_grupo(x, np.array([0, 0, 1, 1]), [1.0, 1.0, 0.0], OPCIONES, GRUPO)
    probabilidades = modelo.probabilidades(np.array([[0.05], [5.05]]))
    assert probabilidades.shape == (2, 3)
    np.testing.assert_array_equal(probabilidades[:, 2], [0.0, 0.0])
    np.testing.assert_allclose(probabilidades.sum(axis=1), 1.0)
    assert probabilidades[0].argmax() == 0 and probabilidades[1].argmax() == 1


def test_una_sola_clase_da_un_clasificador_constante_y_un_aviso():
    x = np.array([[0.0], [1.0]])
    modelo, avisos = ajustar_grupo(x, np.array([2, 2]), [0.0, 0.0, 1.0], OPCIONES, GRUPO)
    np.testing.assert_array_equal(modelo.probabilidades(np.array([[9.0]])), [[0.0, 0.0, 1.0]])
    assert avisos and "OVER_TRIMMED" in avisos[0] and GRUPO in avisos[0]


def test_un_grupo_sin_filas_visibles_da_error():
    with pytest.raises(ValueError, match=GRUPO):
        ajustar_grupo(np.zeros((2, 1)), np.array([-1, -1]), [1.0] * 3, OPCIONES, GRUPO)


def test_los_pesos_de_clase_llegan_a_la_logistica_como_diccionario():
    x = np.array([[0.0], [0.2], [5.0], [5.2]])
    modelo, _ = ajustar_grupo(x, np.array([0, 0, 1, 1]), [0.7, 1.3, 0.0], OPCIONES, GRUPO)
    assert modelo.estimador.class_weight == {0: 0.7, 1: 1.3}


def test_knn_coseno_elige_al_vecino_de_la_misma_direccion():
    # Con coseno solo cuenta la dirección: (10, 0.1) se parece a (1, 0), no a (0, 1).
    x = np.array([[1.0, 0.0], [2.0, 0.1], [0.0, 1.0], [0.1, 3.0]])
    opciones = _opciones(tipo="knn", k_vecinos=1, estandarizar=False)
    modelo, _ = ajustar_grupo(x, np.array([0, 0, 1, 1]), [1.0] * 3, opciones, GRUPO)
    probabilidades = modelo.probabilidades(np.array([[10.0, 0.1], [0.2, 5.0]]))
    assert probabilidades.argmax(axis=1).tolist() == [0, 1]
    assert modelo.estimador.metric == "cosine"


def test_knn_con_mas_vecinos_que_muestras_usa_todas():
    opciones = _opciones(tipo="knn", k_vecinos=50, estandarizar=False)
    modelo, _ = ajustar_grupo(np.eye(3), np.array([0, 1, 1]), [1.0] * 3, opciones, GRUPO)
    assert modelo.estimador.n_neighbors == 3


# --- Un pliegue -----------------------------------------------------------------------------


def test_las_propias_entran_5_veces_y_las_publicas_1(monkeypatch):
    tabla = _tabla([("propio", {GRUPO: "TRIM_OK"}), ("yssp", {"daño_bio": "BIO_OK"}),
                    ("propio", {GRUPO: "UNDER_TRIMMED"}),
                    ("phs", {"daño_bio": "ROT_DECAY"})])  # fmt: skip
    x = np.arange(8, dtype=float).reshape(4, 2)
    filas = {}
    real = modulo.ajustar_grupo

    def espia(xs, ys, pesos, opciones, grupo):
        filas[grupo] = [tuple(f) for f in xs[ys >= 0]]
        return real(xs, ys, pesos, opciones, grupo)

    monkeypatch.setattr(modulo, "ajustar_grupo", espia)
    _, resumen = ajustar_pliegue(x, tabla, OPCIONES, fuente="propio", factor=5,
                                 grupos=(GRUPO, "daño_bio"))  # fmt: skip
    assert filas[GRUPO].count((0.0, 1.0)) == 5 and filas[GRUPO].count((4.0, 5.0)) == 5
    assert filas["daño_bio"].count((2.0, 3.0)) == 1 and filas["daño_bio"].count((6.0, 7.0)) == 1
    assert resumen["muestras_train"] == 4 and resumen["muestras_por_ajuste"] == 12
    # Los pesos se cuentan con las repeticiones, como en la v2-04: 5 y 5 -> iguales.
    assert resumen["pesos_clase"][GRUPO]["TRIM_OK"] == pytest.approx(
        resumen["pesos_clase"][GRUPO]["UNDER_TRIMMED"])


def test_una_clase_sin_muestras_en_train_da_el_aviso_de_la_v2_04():
    tabla = _tabla([("propio", {GRUPO: "TRIM_OK"}), ("propio", {GRUPO: "UNDER_TRIMMED"})])
    _, resumen = ajustar_pliegue(np.eye(2), tabla, OPCIONES, fuente="propio", factor=5,
                                 grupos=(GRUPO,))  # fmt: skip
    assert resumen["clases_sin_muestras_train"][GRUPO] == ["OVER_TRIMMED"]
    assert resumen["pesos_clase"][GRUPO]["OVER_TRIMMED"] == 0
    assert ("clases sin muestras en train (peso 0: el modelo no puede aprenderlas): "
            "recorte (OVER_TRIMMED)") in resumen["avisos"]


def test_ajustar_pliegue_solo_admite_filas_de_train():
    tabla = _tabla([("propio", {GRUPO: "TRIM_OK"}), ("propio", {GRUPO: "UNDER_TRIMMED"})])
    tabla.loc[1, "particion"] = "test"
    with pytest.raises(ValueError, match="train"):
        ajustar_pliegue(np.eye(2), tabla, OPCIONES, fuente="propio", factor=5)


def test_predecir_da_el_formato_de_la_etapa_2():
    filas = []
    for i in range(12):
        etiquetas = {g: e[i % 2] for g, e in GROUPS.items()}
        filas.append(("propio", etiquetas))
    tabla = _tabla(filas)
    x = np.array([[float(i % 2), 1.0 - i % 2] for i in range(12)])
    modelos, _ = ajustar_pliegue(x, tabla, OPCIONES, fuente="propio", factor=5)

    salida = predecir_grupos(modelos, np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert len(salida) == 2
    for prediccion in salida:
        assert list(prediccion) == list(GROUPS)
        for grupo, datos in prediccion.items():
            assert list(datos["probabilidades"]) == list(GROUPS[grupo])
            assert sum(datos["probabilidades"].values()) == pytest.approx(1.0)
            assert datos["etiqueta"] == max(datos["probabilidades"],
                                            key=datos["probabilidades"].get)  # fmt: skip
    assert salida[0]["corte"]["etiqueta"] == "STEM_TOO_LONG"  # x=(1,0) -> índice 1
    assert salida[1]["corte"]["etiqueta"] == "CUT_OK"
    indices = predecir_indices(modelos, np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert indices.shape == (2, len(GROUPS)) and indices[:, 0].tolist() == [1, 0]
    assert codificar(tabla).shape == (12, len(GROUPS))
