"""Pruebas del modo de envejecimiento (--estado <N>h) de scripts/renombreFotos.py.

Todas usan imágenes sintéticas (JPEG pequeños de un color) creadas en una carpeta temporal:
nunca se leen fotos reales.
"""
import csv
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


def _tomas(carpeta, numeros, con_fecha=True):
    """Crea una foto IMG_<n>.JPG por número. Con fecha, la primera de la lista es la más
    reciente: así el orden por EXIF es el inverso al del número del nombre."""
    carpeta.mkdir(parents=True, exist_ok=True)
    base = datetime(2026, 11, 26, 10, 0, 0)
    rutas = []
    for i, n in enumerate(numeros):
        fecha = base - timedelta(minutes=i) if con_fecha else None
        rutas.append(_foto(carpeta / f"IMG_{n}.JPG", color=(i * 30, 100, 50), fecha=fecha))
    return rutas


def _bytes(rutas):
    return {r: r.read_bytes() for r in rutas}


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
