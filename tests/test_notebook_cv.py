"""Pruebas del notebook de la validación cruzada por lechuga (notebooks/04_cv_etapa2.ipynb).

Mismo patrón que tests/test_notebook_etapa2.py: se comprueba la estructura (sin salidas ni datos
personales, sin instalar torch) y se ejecutan sus celdas con Drive y los comandos simulados para
ver qué órdenes lanzan. La reanudación no está en el notebook: la hace ``src.train.etapa2`` con
``--copiar-a`` (sus pruebas están en tests/train/etapa2/test_etapa2_cv_ejecutar.py).
"""

import ast
import json
import re
import sys
import types
import zipfile
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
RUTA_NOTEBOOK = RAIZ / "notebooks" / "04_cv_etapa2.ipynb"
REPO_URL = "https://github.com/diegocalvofm-ux/TFG-VisionArtificial.git"
PROHIBIDOS = (
    "C:\\Users", "C:\\\\Users", "C:/Users", "/Users/", "token", "secret", "password", "Bearer",
)  # fmt: skip

# Qué debe contener cada celda de código, en orden.
CLAVES_POR_CELDA = [
    "REPO_URL",  # a) parámetros
    "torch.cuda.is_available",  # b) GPU
    "drive.mount",  # c) Drive
    "git clone",  # d) repositorio
    "src.train.entorno",  # e) instalar sin tocar torch
    "ZIP_DATOS",  # f) descomprimir los recortes
    "ZIP_CRUDAS",  # g) fotos sin procesar y metadata.csv
    "MODO",  # h) smoke o completo
    "--cv-lechuga",  # i) los pliegues seguidos, con copia y reanudación
]


def fuente(celda: dict) -> str:
    texto = celda.get("source", "")
    return texto if isinstance(texto, str) else "".join(texto)


@pytest.fixture(scope="module")
def notebook() -> dict:
    if not RUTA_NOTEBOOK.is_file():
        pytest.fail(f"No existe el notebook: {RUTA_NOTEBOOK.relative_to(RAIZ).as_posix()}")
    return json.loads(RUTA_NOTEBOOK.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def codigo(notebook) -> list[str]:
    return [fuente(c) for c in notebook["cells"] if c.get("cell_type") == "code"]


# --- Estructura -------------------------------------------------------------------------


def test_el_notebook_es_nbformat_4_con_kernel_python3_y_pide_gpu(notebook):
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    assert notebook["metadata"].get("accelerator") == "GPU"


def test_el_notebook_no_tiene_salidas_ni_execution_count(notebook):
    for posicion, celda in enumerate(notebook["cells"]):
        if celda["cell_type"] == "code":
            assert celda.get("outputs") == [], f"celda {posicion}: tiene salidas"
            assert "execution_count" in celda and celda["execution_count"] is None, posicion
        else:
            assert "outputs" not in celda, posicion


def test_el_notebook_no_contiene_rutas_de_usuario_ni_credenciales(notebook):
    crudo = RUTA_NOTEBOOK.read_text(encoding="utf-8")
    texto = (crudo + "".join(fuente(c) for c in notebook["cells"])).lower()
    assert [p for p in PROHIBIDOS if p.lower() in texto] == []


def test_cada_celda_tiene_un_id_unico(notebook):
    ids = [c.get("id") for c in notebook["cells"]]
    assert all(ids) and len(set(ids)) == len(ids)


def test_el_notebook_pasa_la_validacion_oficial_de_nbformat(notebook):
    nbformat = pytest.importorskip("nbformat")
    nbformat.validate(nbformat.from_dict(notebook))


def test_las_celdas_de_codigo_van_en_el_orden_pedido(codigo):
    assert len(codigo) == len(CLAVES_POR_CELDA)
    for celda, clave in zip(codigo, CLAVES_POR_CELDA, strict=True):
        assert clave in celda, clave


def test_cada_celda_de_codigo_es_python_valido_y_solo_orquesta(codigo):
    for posicion, celda in enumerate(codigo):
        ast.parse(celda, filename=f"celda_{posicion}")
        assert not re.search(r"^\s*(from|import)\s+(src|timm)\b", celda, re.MULTILINE)
        assert not re.search(r"^\s*[!%]", celda, re.MULTILINE)


def test_ninguna_orden_de_pip_instala_torch_ni_torchvision(codigo):
    instalaciones = [x for c in codigo for x in c.splitlines() if "pip install" in x]
    assert instalaciones
    for linea in instalaciones:
        assert "torch" not in linea.lower(), linea


def test_el_texto_explica_la_reanudacion_y_el_registro(notebook):
    texto = "".join(fuente(c) for c in notebook["cells"] if c["cell_type"] == "markdown")
    for frase in ("HECHO.json", "folds.json", "resumen_cv.json", "/registrar-experimento"):
        assert frase in texto, frase


# --- Ejecución de celdas con Drive y comandos simulados --------------------------------


def _correr(texto: str, espacio: dict) -> None:
    exec(compile(texto, "<celda>", "exec"), espacio)  # noqa: S102


@pytest.fixture
def espacio(codigo, tmp_path) -> dict:
    ns = {"__name__": "notebook_colab"}
    _correr(codigo[0], ns)
    repo = tmp_path / "repo"
    drive = tmp_path / "drive"
    ns.update(
        CARPETA_DRIVE=str(drive),
        ZIP_DATOS=str(drive / "data" / "processed" / "etapa2_v2.zip"),
        ZIP_CRUDAS=str(drive / "data" / "raw" / "propio_crudas.zip"),
        METADATA_DRIVE=str(drive / "data" / "metadata.csv"),
        ESTADO=str(drive / "runs"),
        REPO=str(repo),
        RUNS=str(repo / "runs"),
        DATASET=str(repo / "data" / "processed" / "etapa2_v2"),
        CRUDAS=str(repo / "data" / "raw" / "propio"),
        METADATA=str(repo / "data" / "metadata.csv"),
    )
    return ns


class Ejecutor:
    def __init__(self):
        self.llamadas = []

    def __call__(self, comando, cwd=None, comprobar=True):
        self.llamadas.append((comando, cwd))
        return 0


@pytest.fixture
def colab_falso(monkeypatch):
    montajes = []
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=lambda ruta, **kw: montajes.append(ruta))
    google = types.ModuleType("google")
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    return montajes


def _zip_crudas(ruta: Path, con_tanda1: bool = True) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ruta, "w") as zf:
        zf.writestr("piloto/piloto_jpg/LB-001_0_C.jpg", b"jpg")
        if con_tanda1:
            zf.writestr("tanda1/LB-003_0_C.jpg", b"jpg")


def test_a_los_parametros_tienen_los_valores_pedidos(codigo):
    ns = {}
    _correr(codigo[0], ns)

    assert ns["REPO_URL"] == REPO_URL and ns["COMMIT"] == "main"
    assert ns["CONFIG"] == "configs/train/etapa2_effb0_cv.yaml"
    assert ns["K"] == 5
    drive = "/content/drive/MyDrive/tfg-lechugas"
    assert ns["ZIP_DATOS"] == f"{drive}/data/processed/etapa2_v2.zip"
    assert ns["ZIP_CRUDAS"] == f"{drive}/data/raw/propio_crudas.zip"
    assert ns["METADATA_DRIVE"] == f"{drive}/data/metadata.csv"
    assert ns["ESTADO"] == f"{drive}/runs"  # el estado de la CV vive en Drive
    assert ns["DATASET"] == "/content/TFG-VisionArtificial/data/processed/etapa2_v2"
    assert ns["CRUDAS"] == "/content/TFG-VisionArtificial/data/raw/propio"
    assert ns["EXP_ID"]


def test_c_para_si_falta_alguno_de_los_tres_archivos(codigo, espacio, colab_falso):
    Path(espacio["ZIP_DATOS"]).parent.mkdir(parents=True)
    Path(espacio["ZIP_DATOS"]).write_bytes(b"zip")
    with pytest.raises(FileNotFoundError, match="propio_crudas.zip"):
        _correr(codigo[2], espacio)
    assert colab_falso == ["/content/drive"]


def test_g_descomprime_las_fotos_y_copia_metadata(codigo, espacio, capsys):
    _zip_crudas(Path(espacio["ZIP_CRUDAS"]))
    Path(espacio["METADATA_DRIVE"]).write_text("image_id\nLB-001_0_C\n", encoding="utf-8")

    _correr(codigo[6], espacio)

    crudas = Path(espacio["CRUDAS"])
    assert (crudas / "piloto" / "piloto_jpg" / "LB-001_0_C.jpg").is_file()
    assert (crudas / "tanda1" / "LB-003_0_C.jpg").is_file()
    assert Path(espacio["METADATA"]).read_text(encoding="utf-8").startswith("image_id")
    assert "2 fotos" in capsys.readouterr().out


def test_g_un_zip_sin_tanda1_para_con_un_error_claro(codigo, espacio):
    _zip_crudas(Path(espacio["ZIP_CRUDAS"]), con_tanda1=False)
    Path(espacio["METADATA_DRIVE"]).write_text("image_id\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tanda1"):
        _correr(codigo[6], espacio)


@pytest.mark.parametrize("modo, smoke", [("smoke", True), ("completo", False)])
def test_i_lanza_la_cv_con_copia_a_drive(codigo, espacio, modo, smoke):
    ejecutor = espacio["ejecutar"] = Ejecutor()
    espacio["MODO"] = modo

    _correr(codigo[8], espacio)

    ((comando, cwd),) = ejecutor.llamadas
    assert cwd == espacio["REPO"]
    assert "-m src.train.etapa2 " in comando
    assert f"--config {espacio['CONFIG']}" in comando
    assert f"--cv-lechuga {espacio['K']}" in comando
    assert f"--copiar-a {espacio['ESTADO']}" in comando
    assert comando.endswith(" --smoke") is smoke
    # El smoke va a otra carpeta: nunca se mezcla con la ejecución completa.
    exp_id = comando.split("--exp-id ")[1].split()[0]
    assert (exp_id == espacio["EXP_ID"]) is not smoke


def test_i_un_modo_desconocido_para_sin_entrenar(codigo, espacio):
    ejecutor = espacio["ejecutar"] = Ejecutor()
    espacio["MODO"] = "rapido"
    with pytest.raises(ValueError, match="smoke"):
        _correr(codigo[8], espacio)
    assert ejecutor.llamadas == []
