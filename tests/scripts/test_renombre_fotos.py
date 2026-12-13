"""Pruebas del modo de envejecimiento (--estado <N>h) de scripts/renombreFotos.py.

Todas usan imágenes sintéticas (JPEG pequeños de un color) creadas en una carpeta temporal:
nunca se leen fotos reales.
"""
import csv
import hashlib
from datetime import datetime, timedelta

import pytest
from PIL import Image

from scripts import renombreFotos as rf

NOMBRES_72H = [
    "LI-005_72h_C.jpg", "LI-005_72h_F.jpg", "LI-005_72h_G.jpg", "LI-005_72h_B.jpg",
    "LB-005_72h_C.jpg", "LB-005_72h_F.jpg", "LB-005_72h_G.jpg", "LB-005_72h_B.jpg",
]


def _foto(ruta, color=(0, 128, 0), fecha=None):
    """Crea un JPEG de 32x32; si se da ``fecha``, la guarda en el EXIF (etiqueta DateTime)."""
    img = Image.new("RGB", (32, 32), color)
    exif = Image.Exif()
    if fecha is not None:
        exif[306] = fecha.strftime("%Y:%m:%d %H:%M:%S")
    img.save(ruta, exif=exif)
    return ruta


def _tomas(carpeta, numeros, con_fecha=True, tono=0):
    """Crea una foto IMG_<n>.JPG por número. Con fecha, la primera de la lista es la más
    reciente: así el orden por EXIF es el inverso al del número del nombre. ``tono`` cambia el
    color de todas: dos llamadas con tonos distintos dan fotos distintas (dos días distintos)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    base = datetime(2026, 11, 26, 10, 0, 0)
    rutas = []
    for i, n in enumerate(numeros):
        fecha = base - timedelta(minutes=i) if con_fecha else None
        color = (i * 15, 100, 50 + tono)  # hasta 17 fotos distintas sin pasar de 255
        rutas.append(_foto(carpeta / f"IMG_{n}.JPG", color=color, fecha=fecha))
    return rutas


def _bytes(rutas):
    return {r: r.read_bytes() for r in rutas}


def _md5(ruta):
    return hashlib.md5(ruta.read_bytes()).hexdigest()


def _plan(destino, estado):
    with open(destino / "_revision" / estado / "plan.csv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_secuencia_envejecimiento_da_las_8_vistas_en_orden(tmp_path):
    fotos = _tomas(tmp_path / "origen", range(1, 9), con_fecha=False)
    plan = rf.planificar(fotos, rf.secuencia_envejecimiento("72h"))
    assert [n for _, n, _, _ in plan] == NOMBRES_72H
    assert [r for r, _, _, _ in plan] == fotos
    assert {e for _, _, _, e in plan} == {"72h"}


@pytest.mark.parametrize("estado", ["72", "0h", "072h", "abc", "72H"])
def test_estado_invalido_no_hace_nada(tmp_path, estado):
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    _tomas(origen, range(1, 9))
    with pytest.raises(SystemExit):
        rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", estado])
    assert not destino.exists()


def test_sin_aplicar_solo_crea_la_revision_del_estado(tmp_path):
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    fotos = _tomas(origen, range(1, 9))
    originales = _bytes(fotos)
    # Revisión previa de la tanda 1, que no se debe pisar.
    (destino / "_revision").mkdir(parents=True)
    plan_tanda1 = destino / "_revision" / "plan.csv"
    plan_tanda1.write_text("tanda1\n", encoding="utf-8")

    rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "72h"])

    revision = destino / "_revision" / "72h"
    assert sorted(p.name for p in revision.iterdir()) == [
        "01_LI-005_72h.jpg", "02_LB-005_72h.jpg", "plan.csv",
    ]
    with open(revision / "plan.csv", encoding="utf-8", newline="") as fh:
        filas = list(csv.DictReader(fh))
    assert [f["nuevo"] for f in filas] == NOMBRES_72H
    assert list(destino.glob("*.jpg")) == []
    assert plan_tanda1.read_text(encoding="utf-8") == "tanda1\n"
    assert _bytes(fotos) == originales


def test_aplicar_ordena_por_exif(tmp_path):
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    fotos = _tomas(origen, range(1, 9))  # IMG_8 es la más antigua
    originales = _bytes(fotos)
    (origen / "IMG_1.MOV").write_bytes(b"video")  # se ignora y no cuenta

    rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "72h", "--aplicar"])

    assert sorted(p.name for p in destino.glob("*.jpg")) == sorted(NOMBRES_72H)
    for nuevo, original in zip(NOMBRES_72H, reversed(fotos)):
        assert (destino / nuevo).read_bytes() == originales[original]
    assert _bytes(fotos) == originales


def test_aplicar_sin_exif_ordena_por_numero(tmp_path):
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    fotos = _tomas(origen, range(9, 17), con_fecha=False)  # IMG_9 va antes que IMG_10

    rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "96h", "--aplicar"])

    nombres = [n.replace("72h", "96h") for n in NOMBRES_72H]
    for nuevo, original in zip(nombres, fotos):
        assert (destino / nuevo).read_bytes() == original.read_bytes()


@pytest.mark.parametrize("cuantas", [7, 9])
def test_exige_exactamente_8_fotos(tmp_path, cuantas):
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    _tomas(origen, range(1, cuantas + 1))
    (origen / "IMG_1.MOV").write_bytes(b"video")
    with pytest.raises(SystemExit):
        rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "72h"])
    assert not destino.exists()


def test_no_sobrescribe_y_no_copia_ninguna(tmp_path):
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    fotos = _tomas(origen, range(1, 9))
    originales = _bytes(fotos)
    destino.mkdir()
    ocupado = destino / "LB-005_72h_B.jpg"
    ocupado.write_bytes(b"previa")

    with pytest.raises(SystemExit):
        rf.main(["--origen", str(origen), "--destino", str(destino),
                 "--estado", "72h", "--aplicar"])

    assert [p.name for p in destino.glob("*.jpg")] == ["LB-005_72h_B.jpg"]
    assert ocupado.read_bytes() == b"previa"
    assert _bytes(fotos) == originales


def test_convierte_heic_a_jpg(tmp_path):
    pytest.importorskip("pillow_heif")
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    _tomas(origen, range(1, 8), con_fecha=False)
    heic = origen / "IMG_8.HEIC"
    Image.new("RGB", (32, 32), (200, 0, 0)).save(heic, format="HEIF")
    original = heic.read_bytes()

    rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "72h", "--aplicar"])

    salida = destino / "LB-005_72h_B.jpg"  # IMG_8 es la última por número
    with Image.open(salida) as img:
        assert img.format == "JPEG"
    assert heic.read_bytes() == original


# --- Fotos repetidas (incidente de la tanda 1: 96h y 168h copiadas desde la carpeta 48h) -----


@pytest.mark.parametrize("carpeta, estado", [("48h", "96h"), ("96h", "48h"), ("48h", None)])
def test_carpeta_de_otro_estado_da_error(tmp_path, carpeta, estado):
    origen, destino = tmp_path / "diarias" / carpeta, tmp_path / "destino"
    _tomas(origen, range(1, 9))
    argumentos = ["--origen", str(origen), "--destino", str(destino), "--aplicar"]
    if estado:
        argumentos += ["--estado", estado]

    with pytest.raises(SystemExit, match=f"se llama {carpeta}"):
        rf.main(argumentos)

    assert not destino.exists()


@pytest.mark.parametrize("carpeta", ["96h", "fotos"])
def test_carpeta_del_mismo_estado_o_sin_codigo_funciona(tmp_path, carpeta):
    origen, destino = tmp_path / carpeta, tmp_path / "destino"
    _tomas(origen, range(1, 9))

    rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "96h", "--aplicar"])

    assert len(list(destino.glob("*_96h_*.jpg"))) == 8


@pytest.mark.parametrize("aplicar", [True, False])
def test_mismo_origen_en_otro_estado_da_error_y_no_copia(tmp_path, aplicar):
    # Lo que pasó en la tanda 1: se cambia --estado pero no --origen.
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    fotos = _tomas(origen, range(1, 9))
    originales = _bytes(fotos)
    rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "48h", "--aplicar"])
    argumentos = ["--origen", str(origen), "--destino", str(destino), "--estado", "96h"]

    with pytest.raises(SystemExit) as error:
        rf.main(argumentos + (["--aplicar"] if aplicar else []))

    mensaje = str(error.value)
    for vista in "CFGB":
        for lechuga in ("LI-005", "LB-005"):
            assert f"{lechuga}_96h_{vista}.jpg" in mensaje
            assert f"{lechuga}_48h_{vista}.jpg" in mensaje
    assert list(destino.glob("*_96h_*.jpg")) == []
    assert not (destino / "_revision" / "96h").exists()
    assert _bytes(fotos) == originales


def test_dos_originales_identicos_da_error(tmp_path):
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    fotos = _tomas(origen, range(1, 9), con_fecha=False)
    fotos[5].write_bytes(fotos[2].read_bytes())  # IMG_6 es una copia de IMG_3

    with pytest.raises(SystemExit, match=r"(?s)IMG_3\.JPG.*IMG_6\.JPG"):
        rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "72h"])

    assert not destino.exists()


def test_estado_con_subcarpetas_da_error(tmp_path):
    # Con --estado solo se leen las fotos sueltas de --origen: nunca se mezclan subcarpetas.
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    _tomas(origen, range(1, 5))
    _tomas(origen / "otra_toma", range(5, 9), tono=100)

    with pytest.raises(SystemExit, match="otra_toma"):
        rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "72h"])

    assert not destino.exists()


def test_estados_con_origen_distinto_no_repiten_hash_y_plan_lleva_md5(tmp_path):
    destino = tmp_path / "destino"
    for estado, tono in (("24h", 0), ("48h", 100)):
        _tomas(tmp_path / estado, range(1, 9), tono=tono)
        rf.main(["--origen", str(tmp_path / estado), "--destino", str(destino),
                 "--estado", estado, "--aplicar"])

    huellas = [_md5(p) for p in destino.glob("*.jpg")]
    assert len(huellas) == 16 and len(set(huellas)) == 16
    for estado in ("24h", "48h"):
        for fila in _plan(destino, estado):
            assert fila["md5"] == _md5(destino / fila["nuevo"])


def test_revisar_un_estado_ya_copiado_lo_da_por_identico(tmp_path, capsys):
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    _tomas(origen, range(1, 9))
    rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "72h", "--aplicar"])
    capsys.readouterr()

    rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "72h"])

    assert "8 de 8 ya copiadas e idénticas" in capsys.readouterr().out


# --- --lechugas: lista y orden de lechugas de cada toma (tanda 2: 4 lechugas, 16 fotos) -------

LECHUGAS_TANDA2 = "LI-006,LI-007,LB-006,LB-007"


def _nombres(estado, lechugas=LECHUGAS_TANDA2):
    """Nombres esperados de una toma: cada lechuga en orden y, dentro, las vistas C, F, G, B."""
    return [f"{lch}_{estado}_{v}.jpg" for lch in lechugas.split(",") for v in "CFGB"]


def test_secuencia_con_lechugas_da_16_vistas_en_orden(tmp_path):
    fotos = _tomas(tmp_path / "origen", range(1, 17), con_fecha=False)
    secuencia = rf.secuencia_envejecimiento("48h", ["LI-006", "LI-007", "LB-006", "LB-007"])
    plan = rf.planificar(fotos, secuencia)
    assert [n for _, n, _, _ in plan] == _nombres("48h")
    assert [r for r, _, _, _ in plan] == fotos


def test_aplicar_con_lechugas_ordena_por_exif_y_copia_16(tmp_path):
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    fotos = _tomas(origen, range(1, 17))  # IMG_16 es la más antigua
    originales = _bytes(fotos)

    rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "48h",
             "--lechugas", LECHUGAS_TANDA2, "--aplicar"])

    assert sorted(p.name for p in destino.glob("*.jpg")) == sorted(_nombres("48h"))
    for nuevo, original in zip(_nombres("48h"), reversed(fotos)):
        assert (destino / nuevo).read_bytes() == originales[original]
    assert _bytes(fotos) == originales
    assert len(list((destino / "_revision" / "48h").glob("0*_*.jpg"))) == 4


@pytest.mark.parametrize("cuantas", [15, 17])
def test_con_lechugas_exige_4_fotos_por_lechuga(tmp_path, cuantas):
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    _tomas(origen, range(1, cuantas + 1))
    with pytest.raises(SystemExit, match="se esperan 16"):
        rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "48h",
                 "--lechugas", LECHUGAS_TANDA2])
    assert not destino.exists()


@pytest.mark.parametrize("lechugas", [
    "li-006,LI-007", "LI-6,LI-007", "LI-006,LI-006", "LI-006,,LB-006", "", "LI-006;LB-006",
])
def test_lechugas_invalidas_no_hacen_nada(tmp_path, lechugas):
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    _tomas(origen, range(1, 9))
    with pytest.raises(SystemExit, match="--lechugas"):
        rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "48h",
                 "--lechugas", lechugas])
    assert not destino.exists()


def test_lechugas_sin_estado_da_error(tmp_path):
    origen, destino = tmp_path / "origen", tmp_path / "destino"
    _tomas(origen, range(1, 9))
    with pytest.raises(SystemExit, match="--lechugas"):
        rf.main(["--origen", str(origen), "--destino", str(destino),
                 "--lechugas", "LI-006,LB-006"])
    assert not destino.exists()


def test_estado_0_con_lechugas(tmp_path):
    # Estado 0 de la tanda 2: originales en estado0/, nombres <ID>_0_<vista>.jpg como en tanda 1.
    origen, destino = tmp_path / "estado0", tmp_path / "destino"
    _tomas(origen, range(1, 17), con_fecha=False)

    rf.main(["--origen", str(origen), "--destino", str(destino), "--estado", "0",
             "--lechugas", LECHUGAS_TANDA2, "--aplicar"])

    assert sorted(p.name for p in destino.glob("*.jpg")) == sorted(_nombres("0"))
    assert [f["nuevo"] for f in _plan(destino, "0")] == _nombres("0")


@pytest.mark.parametrize("carpeta, estado", [
    ("estado0", "48h"), ("48h", "0"), ("estado0", None),
])
def test_carpeta_estado0_y_estado_distinto_da_error(tmp_path, carpeta, estado):
    origen, destino = tmp_path / carpeta, tmp_path / "destino"
    _tomas(origen, range(1, 9))
    argumentos = ["--origen", str(origen), "--destino", str(destino), "--aplicar"]
    if estado:
        argumentos += ["--estado", estado]

    with pytest.raises(SystemExit, match=f"se llama {carpeta}"):
        rf.main(argumentos)

    assert not destino.exists()
