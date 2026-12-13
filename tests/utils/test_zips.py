"""Pruebas de src/utils/zips.py: comprimir con rutas '/' y extraer normalizando '\\'.

Todo con archivos pequeños en tmp_path (nunca imágenes reales).
"""

import zipfile
from pathlib import Path

import pytest

from src.utils import zips


def _carpeta(raiz: Path) -> Path:
    """Una carpeta como data/processed/etapa2_v3: recortes.csv, imagenes/ y una _xxx."""
    carpeta = raiz / "etapa2_v3"
    (carpeta / "imagenes").mkdir(parents=True)
    (carpeta / "recortes.csv").write_text("recorte_id\npropio_000001\n", encoding="utf-8")
    (carpeta / "imagenes" / "propio_000001.jpg").write_bytes(b"jpg1")
    (carpeta / "imagenes" / "yssp_000002.jpg").write_bytes(b"jpg2")
    (carpeta / "_revision").mkdir()
    (carpeta / "_revision" / "plan.csv").write_text("x\n", encoding="utf-8")
    return carpeta


def _zip_a_mano(ruta: Path, nombres: dict[str, bytes]) -> Path:
    """Un ZIP con los nombres tal cual (p. ej. con '\\', como Compress-Archive de PowerShell 5.1).

    En Windows, ``ZipInfo("a\\b")`` ya cambia '\\' por '/': por eso el nombre se pone DESPUÉS de
    crear el ZipInfo, para que el ZIP lleve de verdad la barra invertida en cualquier sistema.
    """
    with zipfile.ZipFile(ruta, "w") as zf:
        for nombre, contenido in nombres.items():
            info = zipfile.ZipInfo("x")
            info.filename = nombre
            zf.writestr(info, contenido)
    # Comprobación de la propia prueba: los bytes del ZIP llevan el nombre tal cual. (En Windows,
    # zipfile también cambia '\\' por '/' al LEER, así que namelist() no lo mostraría.)
    crudo = ruta.read_bytes()
    assert all(nombre.encode("utf-8") in crudo for nombre in nombres)
    return ruta


# --- nombre_seguro ------------------------------------------------------------------------


@pytest.mark.parametrize("entrada, esperado", [
    ("etapa2_v3\\imagenes\\a.jpg", "etapa2_v3/imagenes/a.jpg"),
    ("etapa2_v3/imagenes/a.jpg", "etapa2_v3/imagenes/a.jpg"),
    ("./recortes.csv", "recortes.csv"),
    ("imagenes\\", "imagenes/"),
])  # fmt: skip
def test_nombre_seguro_normaliza_las_barras(entrada, esperado):
    assert zips.nombre_seguro(entrada) == esperado


@pytest.mark.parametrize("malo", [
    "../fuera.txt", "imagenes/../../fuera.txt", "..\\fuera.txt", "/etc/passwd", "\\raiz.txt",
    "C:/Users/x.txt", "C:\\x.txt", "", "./",
])  # fmt: skip
def test_nombre_seguro_rechaza_rutas_que_salen_del_destino(malo):
    with pytest.raises(ValueError):
        zips.nombre_seguro(malo)


# --- comprimir ----------------------------------------------------------------------------


def test_comprimir_usa_barras_normales_y_la_carpeta_raiz(tmp_path):
    carpeta = _carpeta(tmp_path / "datos")
    salida = tmp_path / "fuera" / "etapa2_v3.zip"

    n = zips.comprimir_carpeta(carpeta, salida, nombre_raiz="etapa2_v3", repo=tmp_path / "repo")

    assert n == 3
    with zipfile.ZipFile(salida) as zf:
        nombres = zf.namelist()
        assert nombres == sorted(nombres)
        assert nombres == ["etapa2_v3/imagenes/propio_000001.jpg",
                           "etapa2_v3/imagenes/yssp_000002.jpg", "etapa2_v3/recortes.csv"]
        assert all("\\" not in n for n in nombres)
        # Los JPG ya van comprimidos: se guardan sin volver a comprimir.
        assert zf.getinfo("etapa2_v3/imagenes/yssp_000002.jpg").compress_type == zipfile.ZIP_STORED
        assert zf.getinfo("etapa2_v3/recortes.csv").compress_type == zipfile.ZIP_DEFLATED
        assert zf.read("etapa2_v3/recortes.csv") == (carpeta / "recortes.csv").read_bytes()


def test_comprimir_sin_carpeta_raiz_y_solo_algunas_subcarpetas(tmp_path):
    propio = tmp_path / "propio"
    for sub, nombre in (("piloto/piloto_jpg", "LB-001_0_C.jpg"), ("tanda1", "LB-003_0_C.jpg"),
                        ("tanda2", "LB-006_0_C.jpg"), ("originales_tanda1", "IMG_1.HEIC")):
        (propio / sub).mkdir(parents=True)
        (propio / sub / nombre).write_bytes(b"x")
    (propio / "hoja_captura_tanda1.xlsx").write_bytes(b"x")
    (propio / "tanda1" / "_revision").mkdir()
    (propio / "tanda1" / "_revision" / "plan.csv").write_bytes(b"x")
    salida = tmp_path / "fuera" / "propio_crudas_v3.zip"

    n = zips.comprimir_carpeta(propio, salida, solo=["piloto/piloto_jpg", "tanda1", "tanda2"],
                               repo=tmp_path / "repo")  # fmt: skip

    assert n == 3
    with zipfile.ZipFile(salida) as zf:
        assert zf.namelist() == ["piloto/piloto_jpg/LB-001_0_C.jpg", "tanda1/LB-003_0_C.jpg",
                                 "tanda2/LB-006_0_C.jpg"]  # fmt: skip


def test_comprimir_puede_incluir_las_subcarpetas_con_guion_bajo(tmp_path):
    carpeta = _carpeta(tmp_path)
    salida = tmp_path / "fuera" / "x.zip"
    n = zips.comprimir_carpeta(carpeta, salida, repo=tmp_path / "repo", saltar_guion_bajo=False)
    assert n == 4
    assert "_revision/plan.csv" in zipfile.ZipFile(salida).namelist()


def test_comprimir_no_sobrescribe_sin_permiso(tmp_path):
    carpeta = _carpeta(tmp_path)
    salida = tmp_path / "fuera" / "x.zip"
    zips.comprimir_carpeta(carpeta, salida, repo=tmp_path / "repo")
    with pytest.raises(FileExistsError):
        zips.comprimir_carpeta(carpeta, salida, repo=tmp_path / "repo")
    assert zips.comprimir_carpeta(carpeta, salida, repo=tmp_path / "repo", sobrescribir=True) == 3


def test_comprimir_se_niega_a_escribir_dentro_del_repositorio(tmp_path):
    carpeta = _carpeta(tmp_path / "repo" / "data")
    salida = tmp_path / "repo" / "etapa2_v3.zip"
    with pytest.raises(ValueError, match="fuera del repositorio"):
        zips.comprimir_carpeta(carpeta, salida, repo=tmp_path / "repo")
    assert not salida.exists()


def test_comprimir_errores_claros_si_falta_la_carpeta_o_una_subcarpeta(tmp_path):
    with pytest.raises(FileNotFoundError):
        zips.comprimir_carpeta(tmp_path / "no", tmp_path / "x.zip", repo=tmp_path / "repo")
    carpeta = _carpeta(tmp_path)
    with pytest.raises(FileNotFoundError, match="tanda9"):
        zips.comprimir_carpeta(carpeta, tmp_path / "x.zip", solo=["tanda9"],
                               repo=tmp_path / "repo")  # fmt: skip
    with pytest.raises(ValueError):
        zips.comprimir_carpeta(carpeta, tmp_path / "x.zip", solo=["../fuera"],
                               repo=tmp_path / "repo")  # fmt: skip


# --- extraer ------------------------------------------------------------------------------


def test_extraer_normaliza_las_barras_invertidas(tmp_path):
    ruta = _zip_a_mano(tmp_path / "w.zip", {
        "etapa2_v3\\recortes.csv": b"csv", "etapa2_v3\\imagenes\\a.jpg": b"a",
        "etapa2_v3\\imagenes\\": b"",
    })  # fmt: skip
    destino = tmp_path / "data" / "processed"

    n = zips.extraer_zip(ruta, destino)

    assert n == 2
    assert (destino / "etapa2_v3" / "recortes.csv").read_bytes() == b"csv"
    assert (destino / "etapa2_v3" / "imagenes" / "a.jpg").read_bytes() == b"a"
    # Nada con '\' en el nombre (lo que haría zipfile.extractall en Linux).
    assert not [p for p in destino.rglob("*") if "\\" in p.name]


def test_extraer_quita_la_carpeta_raiz_si_la_trae(tmp_path):
    ruta = _zip_a_mano(tmp_path / "w.zip", {
        "etapa2_v3\\recortes.csv": b"csv", "etapa2_v3/imagenes/a.jpg": b"a"})
    destino = tmp_path / "repo" / "data" / "processed" / "etapa2_v3"

    zips.extraer_zip(ruta, destino, quitar_carpeta="etapa2_v3")

    assert (destino / "recortes.csv").is_file()
    assert (destino / "imagenes" / "a.jpg").is_file()


def test_extraer_con_quitar_carpeta_vale_un_zip_sin_ella(tmp_path):
    ruta = _zip_a_mano(tmp_path / "w.zip", {"recortes.csv": b"csv", "imagenes/a.jpg": b"a"})
    destino = tmp_path / "etapa2_v3"
    zips.extraer_zip(ruta, destino, quitar_carpeta="etapa2_v3")
    assert (destino / "recortes.csv").is_file() and (destino / "imagenes" / "a.jpg").is_file()


def test_extraer_mezcla_de_raices_es_un_error(tmp_path):
    ruta = _zip_a_mano(tmp_path / "w.zip", {"etapa2_v3/recortes.csv": b"c", "otra/x.jpg": b"x"})
    with pytest.raises(ValueError, match="etapa2_v3"):
        zips.extraer_zip(ruta, tmp_path / "d", quitar_carpeta="etapa2_v3")


def test_extraer_un_nombre_peligroso_para_sin_escribir_nada(tmp_path):
    ruta = _zip_a_mano(tmp_path / "w.zip", {"bien.txt": b"x", "..\\fuera.txt": b"x"})
    destino = tmp_path / "d"
    with pytest.raises(ValueError):
        zips.extraer_zip(ruta, destino)
    assert not destino.exists() and not (tmp_path / "fuera.txt").exists()


@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_extraer_dos_nombres_iguales_tras_normalizar_es_un_error(tmp_path):
    ruta = _zip_a_mano(tmp_path / "w.zip", {"a\\b.txt": b"1", "a/b.txt": b"2"})
    with pytest.raises(ValueError, match="a/b.txt"):
        zips.extraer_zip(ruta, tmp_path / "d")


def test_extraer_con_exigir_para_sin_escribir_si_falta_un_archivo(tmp_path):
    ruta = _zip_a_mano(tmp_path / "w.zip", {"etapa2_v3\\imagenes\\a.jpg": b"a"})
    destino = tmp_path / "etapa2_v3"
    with pytest.raises(ValueError, match="recortes.csv"):
        zips.extraer_zip(ruta, destino, quitar_carpeta="etapa2_v3", exigir=["recortes.csv"])
    assert not destino.exists()


def test_extraer_con_exigir_acepta_carpetas_y_archivos(tmp_path):
    ruta = _zip_a_mano(tmp_path / "w.zip",
                       {"piloto\\piloto_jpg\\a.jpg": b"a", "tanda1/b.jpg": b"b"})
    destino = tmp_path / "propio"
    assert zips.extraer_zip(ruta, destino, exigir=["piloto/piloto_jpg/", "tanda1/"]) == 2
    with pytest.raises(ValueError, match="tanda2/"):
        zips.extraer_zip(ruta, tmp_path / "otro", exigir=["tanda1/", "tanda2/"])


def test_ida_y_vuelta(tmp_path):
    carpeta = _carpeta(tmp_path / "datos")
    salida = tmp_path / "fuera" / "etapa2_v3.zip"
    zips.comprimir_carpeta(carpeta, salida, nombre_raiz="etapa2_v3", repo=tmp_path / "repo")
    destino = tmp_path / "colab" / "etapa2_v3"

    zips.extraer_zip(salida, destino, quitar_carpeta="etapa2_v3")

    for nombre in ("recortes.csv", "imagenes/propio_000001.jpg", "imagenes/yssp_000002.jpg"):
        assert (destino / nombre).read_bytes() == (carpeta / nombre).read_bytes()


# --- CLI ----------------------------------------------------------------------------------


def test_cli_comprimir_y_extraer(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(zips, "RAIZ", tmp_path / "repo")
    carpeta = _carpeta(tmp_path / "datos")
    salida = tmp_path / "fuera" / "etapa2_v3.zip"

    assert zips.main(["comprimir", "--carpeta", str(carpeta), "--salida", str(salida),
                      "--nombre-raiz", "etapa2_v3"]) == 0  # fmt: skip
    assert "3 archivos" in capsys.readouterr().out

    destino = tmp_path / "colab" / "etapa2_v3"
    assert zips.main(["extraer", "--zip", str(salida), "--destino", str(destino),
                      "--quitar-carpeta", "etapa2_v3", "--exigir", "recortes.csv",
                      "imagenes/"]) == 0  # fmt: skip
    assert "3 archivos" in capsys.readouterr().out
    assert (destino / "recortes.csv").is_file()


def test_cli_un_error_sale_con_1_y_mensaje(tmp_path, capsys):
    assert zips.main(["extraer", "--zip", str(tmp_path / "no.zip"),
                      "--destino", str(tmp_path / "d")]) == 1  # fmt: skip
    assert "ERROR" in capsys.readouterr().err
