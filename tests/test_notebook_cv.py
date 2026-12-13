"""Pruebas del notebook de la validación cruzada por lechuga (notebooks/04_cv_etapa2.ipynb).

Mismo patrón que tests/test_notebook_etapa2.py: se comprueba la estructura (sin salidas ni datos
personales, sin instalar torch) y se ejecutan sus celdas con Drive y los comandos simulados para
ver qué órdenes lanzan. La reanudación no está en el notebook: la hace ``src.train.etapa2`` con
``--copiar-a`` (sus pruebas están en tests/train/etapa2/test_etapa2_cv_ejecutar.py).
"""

import ast
import json
import re
import shlex
import sys
import types
import zipfile
from pathlib import Path

import pytest

from src.utils import zips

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
    "ZIP_CRUDAS",  # g) fotos sin procesar, metadata.csv y pesos de exp002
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


def _p(ruta: Path) -> str:
    """La ruta con '/': ``ejecutar`` parte la orden con shlex, que en Windows se comería las '\\'
    (en Colab las rutas ya son así)."""
    return ruta.as_posix()


@pytest.fixture
def espacio(codigo, tmp_path) -> dict:
    ns = {"__name__": "notebook_colab"}
    _correr(codigo[0], ns)
    repo = tmp_path / "repo"
    drive = tmp_path / "drive"
    pesos = "exp002-etapa1-rfdert-n/pesos/checkpoint_best_total.pth"
    ns.update(
        CARPETA_DRIVE=_p(drive),
        ZIP_DATOS=_p(drive / "data" / "processed" / "etapa2_v3.zip"),
        ZIP_CRUDAS=_p(drive / "data" / "raw" / "propio_crudas_v3.zip"),
        METADATA_DRIVE=_p(drive / "data" / "metadata.csv"),
        PESOS_EXP002_DRIVE=_p(drive / "runs" / pesos),
        ESTADO=_p(drive / "runs"),
        REPO=_p(repo),
        RUNS=_p(repo / "runs"),
        DATASET=_p(repo / "data" / "processed" / "etapa2_v3"),
        CRUDAS=_p(repo / "data" / "raw" / "propio"),
        METADATA=_p(repo / "data" / "metadata.csv"),
        PESOS_EXP002=_p(repo / "runs" / pesos),
    )
    return ns


class Ejecutor:
    """Sustituye a ``ejecutar``: apunta cada orden. Las de ``src.utils.zips`` las ejecuta de verdad
    (en el mismo proceso) y, como la función real, lanza RuntimeError si fallan."""

    def __init__(self):
        self.llamadas = []

    def __call__(self, comando, cwd=None, comprobar=True):
        self.llamadas.append((comando, cwd))
        partes = shlex.split(comando)
        if partes[1:3] == ["-m", "src.utils.zips"]:
            codigo = zips.main(partes[3:])
            if comprobar and codigo != 0:
                raise RuntimeError(f"El comando terminó con código {codigo}: {comando}")
            return codigo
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


def _zip(ruta: Path, nombres: dict[str, bytes]) -> None:
    """Un ZIP con los nombres tal cual, también con '\\' (como uno hecho en Windows)."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ruta, "w") as zf:
        for nombre, contenido in nombres.items():
            info = zipfile.ZipInfo("x")
            info.filename = nombre  # después: ZipInfo("a\\b") ya lo cambiaría en Windows
            zf.writestr(info, contenido)


def _zip_crudas(ruta: Path, sin: str = "") -> None:
    fotos = {"piloto\\piloto_jpg\\LB-001_0_C.jpg": b"jpg", "tanda1/LB-003_0_C.jpg": b"jpg",
             "tanda2\\LB-006_0_C.jpg": b"jpg"}  # fmt: skip
    _zip(ruta, {n: c for n, c in fotos.items() if not (sin and n.startswith(sin))})


def _zip_datos(ruta: Path, prefijo: str = "", con_csv: bool = True) -> None:
    nombres = {f"{prefijo}imagenes\\yssp_000001.jpg": b"jpg",
               f"{prefijo}imagenes/propio_000001.jpg": b"jpg"}  # fmt: skip
    if con_csv:
        nombres[f"{prefijo}recortes.csv"] = b"recorte_id\nyssp_000001\n"
    _zip(ruta, nombres)


def _drive_completo(espacio: dict) -> None:
    _zip_datos(Path(espacio["ZIP_DATOS"]))
    _zip_crudas(Path(espacio["ZIP_CRUDAS"]))
    Path(espacio["METADATA_DRIVE"]).write_text("image_id\nLB-001_0_C\n", encoding="utf-8")
    Path(espacio["PESOS_EXP002_DRIVE"]).parent.mkdir(parents=True)
    Path(espacio["PESOS_EXP002_DRIVE"]).write_bytes(b"pesos")


def test_a_los_parametros_tienen_los_valores_pedidos(codigo):
    ns = {}
    _correr(codigo[0], ns)

    assert ns["REPO_URL"] == REPO_URL and ns["COMMIT"] == "main"
    assert ns["CONFIG"] == "configs/train/etapa2_effb0_cv_v3.yaml"
    assert ns["K"] == 7
    assert ns["DATASET_NOMBRE"] == "etapa2_v3"
    assert ns["EXP_ID"] == "exp013-repeticion-v3"
    drive = "/content/drive/MyDrive/TFG-VisionArtificial"
    assert ns["CARPETA_DRIVE"] == drive
    assert ns["ZIP_DATOS"] == f"{drive}/data/processed/etapa2_v3.zip"
    assert ns["ZIP_CRUDAS"] == f"{drive}/data/raw/propio_crudas_v3.zip"
    assert ns["CARPETAS_CRUDAS"] == ("piloto/piloto_jpg", "tanda1", "tanda2")
    assert ns["METADATA_DRIVE"] == f"{drive}/data/metadata.csv"
    pesos = "runs/exp002-etapa1-rfdert-n/pesos/checkpoint_best_total.pth"
    assert ns["PESOS_EXP002_DRIVE"] == f"{drive}/{pesos}"
    assert ns["ESTADO"] == f"{drive}/runs"  # el estado de la CV vive en Drive
    assert ns["DATASET"] == "/content/TFG-VisionArtificial/data/processed/etapa2_v3"
    assert ns["CRUDAS"] == "/content/TFG-VisionArtificial/data/raw/propio"
    assert ns["PESOS_EXP002"] == f"/content/TFG-VisionArtificial/{pesos}"


def test_a_los_parametros_casan_con_la_config_y_el_pipeline(codigo):
    # El dataset, K y las carpetas de crudas son los de la config; los pesos, los del pipeline.
    from src.config import load_config

    ns = {}
    _correr(codigo[0], ns)
    config = load_config(RAIZ / ns["CONFIG"])
    assert config["datos"]["dataset"] == f"data/processed/{ns['DATASET_NOMBRE']}"
    assert config["validacion_cruzada"]["k"] == ns["K"]
    assert config["validacion_cruzada"]["entradas"] == [
        f"data/raw/propio/{c}" for c in ns["CARPETAS_CRUDAS"]]
    pipeline = load_config(RAIZ / config["validacion_cruzada"]["pipeline"])
    assert ns["PESOS_EXP002"] == f"{ns['REPO']}/{pipeline['detector']['pesos']}"


@pytest.mark.parametrize("falta", ["ZIP_DATOS", "ZIP_CRUDAS", "METADATA_DRIVE",
                                   "PESOS_EXP002_DRIVE"])  # fmt: skip
def test_c_para_si_falta_alguno_de_los_cuatro_archivos(codigo, espacio, colab_falso, falta):
    _drive_completo(espacio)
    Path(espacio[falta]).unlink()
    with pytest.raises(FileNotFoundError, match=Path(espacio[falta]).name):
        _correr(codigo[2], espacio)
    assert colab_falso == ["/content/drive"]


@pytest.mark.parametrize("prefijo", ["", "etapa2_v3\\", "etapa2_v3/"])
def test_f_descomprime_los_recortes_normalizando_las_barras(codigo, espacio, prefijo, capsys):
    _zip_datos(Path(espacio["ZIP_DATOS"]), prefijo)
    espacio["ejecutar"] = Ejecutor()

    _correr(codigo[5], espacio)

    dataset = Path(espacio["DATASET"])
    assert (dataset / "recortes.csv").is_file()
    assert sorted(p.name for p in (dataset / "imagenes").iterdir()) == [
        "propio_000001.jpg", "yssp_000001.jpg"]
    assert not (dataset / "etapa2_v3").exists()  # nunca una carpeta de más
    assert not [p for p in dataset.rglob("*") if "\\" in p.name]
    assert "2 imágenes" in capsys.readouterr().out


def test_f_un_zip_sin_recortes_csv_para_sin_escribir_nada(codigo, espacio, capsys):
    _zip_datos(Path(espacio["ZIP_DATOS"]), con_csv=False)
    espacio["ejecutar"] = Ejecutor()
    with pytest.raises(RuntimeError):
        _correr(codigo[5], espacio)
    assert "recortes.csv" in capsys.readouterr().err
    assert not Path(espacio["DATASET"]).exists()


def test_f_si_ya_esta_descomprimido_no_lo_repite(codigo, espacio, capsys):
    _zip_datos(Path(espacio["ZIP_DATOS"]))
    espacio["ejecutar"] = ejecutor = Ejecutor()
    _correr(codigo[5], espacio)
    _correr(codigo[5], espacio)
    assert len(ejecutor.llamadas) == 1
    assert "ya está descomprimido" in capsys.readouterr().out


def test_g_descomprime_las_fotos_y_copia_metadata_y_pesos(codigo, espacio, capsys):
    _drive_completo(espacio)
    espacio["ejecutar"] = Ejecutor()

    _correr(codigo[6], espacio)

    crudas = Path(espacio["CRUDAS"])
    assert (crudas / "piloto" / "piloto_jpg" / "LB-001_0_C.jpg").is_file()
    assert (crudas / "tanda1" / "LB-003_0_C.jpg").is_file()
    assert (crudas / "tanda2" / "LB-006_0_C.jpg").is_file()
    assert Path(espacio["METADATA"]).read_text(encoding="utf-8").startswith("image_id")
    assert Path(espacio["PESOS_EXP002"]).read_bytes() == b"pesos"
    assert "3 fotos" in capsys.readouterr().out


@pytest.mark.parametrize("sin", ["tanda1", "tanda2"])
def test_g_un_zip_sin_una_sesion_para_con_un_error_claro(codigo, espacio, capsys, sin):
    _drive_completo(espacio)
    _zip_crudas(Path(espacio["ZIP_CRUDAS"]), sin=sin)
    espacio["ejecutar"] = Ejecutor()
    with pytest.raises(RuntimeError):
        _correr(codigo[6], espacio)
    assert f"{sin}/" in capsys.readouterr().err
    assert not Path(espacio["PESOS_EXP002"]).exists()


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
