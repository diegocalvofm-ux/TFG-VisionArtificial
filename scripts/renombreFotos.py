"""Renombra fotos del móvil (sin claquetas) según el orden en que se hicieron.

Asigna los nombres <lechuga>_<estado>_<vista>.jpg (4 fotos por grupo, vistas siempre
C, F, G, B). Tiene dos modos:

- Tanda 1 (23 nov 2026, sin --estado): las 136 fotos de los 34 grupos de SECUENCIA_TANDA1.
- Envejecimiento (--estado <N>h, p. ej. 72h): la toma diaria de 8 fotos, primero
  LI-005 C,F,G,B y después LB-005 C,F,G,B, con nombres como LI-005_72h_C.jpg.
- Toma con otras lechugas (--estado y --lechugas, p. ej. la tanda 2): --lechugas da la lista y
  el orden de lechugas de la toma (4 fotos por lechuga). --estado 0 sirve para el estado inicial
  (nombres como LI-006_0_C.jpg); sus originales van en una carpeta estado0.

Uso (PowerShell, desde la carpeta del proyecto, con el .venv activo):
  1) Revisar (no copia nada):
       python scripts\\renombreFotos.py --origen "RUTA_FOTOS_DEL_MOVIL"
       python scripts\\renombreFotos.py --origen "RUTA_FOTOS_DEL_MOVIL" --estado 72h
       python scripts\\renombreFotos.py `
           --origen data\\raw\\propio\\originales_tanda2\\diarias\\48h `
           --destino data\\raw\\propio\\tanda2 --estado 48h --lechugas LI-006,LI-007,LB-006,LB-007
     Crea plan.csv y un mosaico por grupo (las 4 vistas con su nombre) para comprobarlo a ojo,
     en <destino>/_revision/ (tanda 1) o en <destino>/_revision/<estado>/ (envejecimiento), para
     que cada día no pise la revisión de la tanda 1 ni la de otro día.
  2) Si todo cuadra, repetir el mismo comando con --aplicar para copiar con los nombres nuevos.

Nunca modifica ni borra los originales ni sobrescribe fotos ya copiadas. Ignora vídeos (.MOV de
Live Photos) y todo lo que no sea foto. Las HEIC se convierten a JPG.

Defensas contra copiar el mismo original en dos estados (pasó en la tanda 1: se cambió --estado
pero no --origen, y 96h y 168h salieron de la carpeta 48h):
- si la carpeta de --origen se llama <N>h, tiene que coincidir con --estado, y si se llama
  estado0, --estado tiene que ser 0;
- con --estado solo se leen las fotos sueltas de --origen (no las de sus subcarpetas);
- antes de la revisión se calcula el MD5 de cada foto de salida y se para si dos originales dan
  la misma foto o si una salida ya está en el destino con otro nombre.
plan.csv guarda ese MD5 para comprobar después lo copiado.
Convertir HEIC necesita pillow-heif (python -m pip install pillow-heif), que no está en los
requirements.
"""
import argparse
import csv
import hashlib
import io
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIC_OK = True
except ImportError:
    HEIC_OK = False

VISTAS = ["C", "F", "G", "B"]
ICEBERG = ["0", "2", "3", "4", "5", "6", "7", "8"]
BATAVIA = ["0", "1", "3", "4", "5", "6", "7", "8"]
SECUENCIA_TANDA1 = (
    [("LI-005", "0"), ("LB-005", "0")]
    + [("LI-003", e) for e in ICEBERG]
    + [("LI-004", e) for e in ICEBERG]
    + [("LB-003", e) for e in BATAVIA]
    + [("LB-004", e) for e in BATAVIA]
)
# Lechugas que se fotografían cada día en el envejecimiento, en el orden de la toma.
LECHUGAS_ENVEJECIMIENTO = ["LI-005", "LB-005"]
# Código de estado de envejecimiento: horas sin ceros a la izquierda y "h" (72h). Es la misma
# forma que acepta la ingesta (_CODIGO_ENVEJECIMIENTO en src/data/propio.py).
_ESTADO_HORAS = re.compile(r"[1-9][0-9]*h")
# Estado inicial (recién comprada), con el mismo código que en la tanda 1 (LI-005_0_C.jpg), y
# nombre de la carpeta donde se guardan sus originales.
ESTADO_INICIAL = "0"
CARPETA_ESTADO_INICIAL = "estado0"
# Forma de un lechuga_id (LI-006, LB-007...): prefijo en mayúsculas, guion y 3 cifras. Es la
# forma que acepta la ingesta (patron_lechuga en src/data/propio.py).
_LECHUGA_ID = re.compile(r"[A-Z]+-[0-9]{3}")
EXT_IMAGEN = {".jpg", ".jpeg", ".heic", ".heif"}


def secuencia_envejecimiento(estado, lechugas=LECHUGAS_ENVEJECIMIENTO):
    """Grupos (lechuga, estado) de una toma: las lechugas en el orden dado (por defecto LI-005
    y después LB-005, como en la tanda 1)."""
    return [(lechuga, estado) for lechuga in lechugas]


def leer_lechugas(texto):
    """Convierte el valor de --lechugas ("LI-006,LI-007,...") en una lista, o da un error (texto).

    En lenguaje llano: separa por comas y comprueba que cada elemento es un lechuga_id válido
    (como LI-006) y que ninguno está vacío ni repetido. Devuelve (lista, None) si todo está bien
    o (None, mensaje de error) si no, para parar antes de escribir nada.
    """
    lechugas = [x.strip() for x in texto.split(",")]
    malas = [x for x in lechugas if not _LECHUGA_ID.fullmatch(x)]
    if malas:
        return None, (f"ERROR: --lechugas tiene elementos no válidos {malas}: cada uno debe ser "
                      "un lechuga_id como LI-006, separados por comas. No se ha hecho nada.")
    repetidas = sorted({x for x in lechugas if lechugas.count(x) > 1})
    if repetidas:
        return None, (f"ERROR: --lechugas repite {repetidas}. No se ha hecho nada.")
    return lechugas, None


def fecha_captura(ruta):
    """Fecha de la foto según su EXIF; si no tiene, None."""
    try:
        with Image.open(ruta) as img:
            exif = img.getexif()
            valor = exif.get_ifd(0x8769).get(36867) or exif.get(306)
        if valor:
            return datetime.strptime(str(valor).strip(), "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return None


def numero(ruta):
    """Número del nombre (IMG_3712 -> 3712) para ordenar de forma natural."""
    m = re.search(r"(\d+)", ruta.stem)
    return (int(m.group(1)) if m else -1, ruta.name)


def ordenar(fotos):
    """Ordena por fecha EXIF si TODAS la tienen; si a alguna le falta,
    ordena todas por el número del nombre (IMG_xxxx)."""
    fechas = {f: fecha_captura(f) for f in fotos}
    sin_fecha = [f.name for f, d in fechas.items() if d is None]
    if sin_fecha:
        print(f"AVISO: {len(sin_fecha)} fotos sin fecha interna; "
              "se ordenan TODAS por el número del nombre.")
        return sorted(fotos, key=numero)
    print("Ordenadas por la fecha interna de cada foto.")
    return sorted(fotos, key=lambda f: (fechas[f], numero(f)))


def planificar(fotos, secuencia):
    """Empareja las fotos ya ordenadas con los nombres nuevos: cada grupo de la secuencia
    se lleva 4 fotos seguidas, en el orden de VISTAS. Devuelve una lista de
    (foto original, nombre nuevo, lechuga, estado)."""
    plan = []
    for g, (lechuga, estado) in enumerate(secuencia):
        for v, vista in enumerate(VISTAS):
            original = fotos[g * len(VISTAS) + v]
            plan.append((original, f"{lechuga}_{estado}_{vista}.jpg", lechuga, estado))
    return plan


def carpeta_revision(destino, estado):
    """Dónde van plan.csv y los mosaicos: _revision en la tanda 1 y _revision/<N>h en el
    envejecimiento, para no pisar lo revisado otro día."""
    revision = destino / "_revision"
    return revision / estado if estado else revision


def mosaico(rutas, nombres, destino):
    """Junta las 4 vistas de un grupo en una imagen 2x2 con el nombre nuevo y el original."""
    lado = 400
    lienzo = Image.new("RGB", (lado * 2, lado * 2 + 30), "white")
    dib = ImageDraw.Draw(lienzo)
    for i, (r, n) in enumerate(zip(rutas, nombres)):
        with Image.open(r) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((lado, lado - 20))
        x, y = (i % 2) * lado, (i // 2) * lado
        lienzo.paste(img, (x + (lado - img.width) // 2, y + 20))
        dib.text((x + 5, y + 3), f"{n}  <-  {r.name}", fill="black")
    lienzo.save(destino, quality=85)


def _es_imagen(ruta):
    return ruta.is_file() and ruta.suffix.lower() in EXT_IMAGEN


def huella(datos):
    """MD5 de unos bytes, en hexadecimal. Es el mismo que da Get-FileHash -Algorithm MD5 en
    PowerShell. Solo sirve para encontrar copias exactas, no como medida de seguridad."""
    return hashlib.md5(datos).hexdigest()


def contenido_salida(original):
    """Bytes exactos que se escribirán para este original.

    En lenguaje llano: un JPG se copia tal cual, así que son sus propios bytes. Un HEIC se gira
    según su EXIF y se convierte a JPG (calidad 95) en memoria. Como se calcula antes de copiar
    nada, se puede comparar con lo que ya hay en el destino y después escribir esos mismos bytes.
    """
    if original.suffix.lower() in {".jpg", ".jpeg"}:
        return original.read_bytes()
    with Image.open(original) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        memoria = io.BytesIO()
        img.save(memoria, format="JPEG", quality=95)
    return memoria.getvalue()


def comprobar_carpeta_estado(origen, estado):
    """Error (texto) si la carpeta de origen se llama como un estado <N>h distinto de --estado.

    En lenguaje llano: las tomas diarias se guardan en carpetas 24h, 48h, 96h... y el estado
    inicial en estado0. Si se pasa --origen ...\\48h con --estado 96h (o sin --estado), o
    ...\\estado0 con algo que no sea --estado 0, casi seguro que se olvidó cambiar una de las
    dos. Si la carpeta tiene otro nombre (fotos, DCIM...), no se comprueba nada.
    Devuelve None si todo cuadra.
    """
    nombre = origen.resolve().name
    esperado = ESTADO_INICIAL if nombre == CARPETA_ESTADO_INICIAL else nombre
    es_carpeta_estado = nombre == CARPETA_ESTADO_INICIAL or _ESTADO_HORAS.fullmatch(nombre)
    if es_carpeta_estado and esperado != estado:
        pedido = f"--estado {estado}" if estado else "sin --estado (tanda 1)"
        return (f"ERROR: la carpeta de origen se llama {nombre} pero se ha pedido {pedido}. "
                "Revisa --origen y --estado; no se ha hecho nada.")
    return None


def subcarpetas_con_fotos(origen):
    """Subcarpetas de origen (salvo _revision) que tienen alguna imagen dentro, a cualquier
    profundidad. En modo --estado no se leen, así que su existencia es un error."""
    return sorted(
        d.name for d in origen.iterdir()
        if d.is_dir() and d.name != "_revision" and any(_es_imagen(f) for f in d.rglob("*"))
    )


def comprobar_repetidas(plan, huellas, destino):
    """Busca fotos repetidas antes de crear la revisión o copiar nada.

    En lenguaje llano, ``huellas`` es el MD5 de la salida de cada fila del plan. Devuelve
    (errores, identicas):
    - error si dos originales del lote dan la misma foto;
    - error si una salida ya está en el destino con OTRO nombre (p. ej. LI-005_96h_C.jpg sería
      igual que LI-005_48h_C.jpg: es el incidente de la tanda 1);
    - si está con el MISMO nombre no es error: se cuenta en ``identicas`` (la toma ya se copió
      y se puede revisar otra vez para comprobarlo).
    """
    errores, identicas = [], 0
    por_huella = {}
    for (original, nuevo, _, _), h in zip(plan, huellas):
        por_huella.setdefault(h, []).append(f"{original.name} -> {nuevo}")
    for grupo in por_huella.values():
        if len(grupo) > 1:
            errores.append(f"originales idénticos en el lote: {', '.join(grupo)}")

    existentes = {}
    if destino.is_dir():
        for ruta in sorted(destino.iterdir()):
            if ruta.is_file() and ruta.suffix.lower() in {".jpg", ".jpeg"}:
                existentes.setdefault(huella(ruta.read_bytes()), []).append(ruta.name)
    for (original, nuevo, _, _), h in zip(plan, huellas):
        iguales = existentes.get(h, [])
        otros = [n for n in iguales if n != nuevo]
        if otros:
            errores.append(f"{nuevo} (de {original.name}) sería idéntica a {', '.join(otros)}, "
                           "que ya está en el destino")
        elif iguales:
            identicas += 1
    return errores, identicas


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--origen", required=True,
                   help="Carpeta con las fotos tal cual salieron del móvil")
    p.add_argument("--destino", default="data/raw/propio/tanda1")
    p.add_argument("--estado",
                   help="Toma de envejecimiento, p. ej. 72h, o 0 para el estado inicial")
    p.add_argument("--lechugas",
                   help="Lechugas de la toma en el orden de las fotos, separadas por comas "
                        "(p. ej. LI-006,LI-007,LB-006,LB-007). Solo con --estado; "
                        "por defecto LI-005,LB-005")
    p.add_argument("--aplicar", action="store_true", help="Copiar con los nombres nuevos")
    a = p.parse_args(argv)

    if a.estado is not None and not (a.estado == ESTADO_INICIAL
                                     or _ESTADO_HORAS.fullmatch(a.estado)):
        sys.exit(f"ERROR: --estado debe ser 0 o <N>h con N >= 1 sin ceros delante (p. ej. 72h); "
                 f"se ha dado {a.estado!r}. No se ha hecho nada.")
    lechugas = LECHUGAS_ENVEJECIMIENTO
    if a.lechugas is not None:
        if a.estado is None:
            sys.exit("ERROR: --lechugas solo vale con --estado (sin --estado se usa la secuencia "
                     "fija de la tanda 1). No se ha hecho nada.")
        lechugas, error = leer_lechugas(a.lechugas)
        if error:
            sys.exit(error)
    secuencia = secuencia_envejecimiento(a.estado, lechugas) if a.estado else SECUENCIA_TANDA1

    origen, destino = Path(a.origen), Path(a.destino)
    if not origen.is_dir():
        sys.exit(f"ERROR: no existe la carpeta {origen}")
    error = comprobar_carpeta_estado(origen, a.estado)
    if error:
        sys.exit(error)
    if a.estado:
        # Toma diaria: solo las fotos sueltas de la carpeta, nunca las de sus subcarpetas.
        subcarpetas = subcarpetas_con_fotos(origen)
        if subcarpetas:
            sys.exit(f"ERROR: con --estado solo se leen las fotos sueltas de --origen, y hay "
                     f"subcarpetas con fotos: {', '.join(subcarpetas)}. Pasa la carpeta de "
                     "esa toma; no se ha hecho nada.")
        todos = list(origen.iterdir())
    else:
        todos = [f for f in origen.rglob("*") if "_revision" not in f.parts]
    fotos = [f for f in todos if _es_imagen(f)]
    ignorados = [f.name for f in todos if f.is_file() and not _es_imagen(f)]
    if ignorados:
        print(f"Ignorados {len(ignorados)} archivos que no son fotos (p. ej. {ignorados[:3]})")
    if any(f.suffix.lower() in {".heic", ".heif"} for f in fotos) and not HEIC_OK:
        sys.exit("ERROR: hay fotos HEIC. Instala pillow-heif: python -m pip install pillow-heif")

    esperadas = len(secuencia) * len(VISTAS)
    if len(fotos) != esperadas:
        sys.exit(
            f"ERROR: hay {len(fotos)} fotos y se esperan {esperadas} "
            f"({len(secuencia)} grupos x {len(VISTAS)}). "
            "Revisa si sobra o falta alguna; no se ha hecho nada."
        )

    plan = planificar(ordenar(fotos), secuencia)
    # Los bytes de cada salida se calculan una vez: sirven para comparar y para copiar.
    contenidos = [contenido_salida(r) for r, _, _, _ in plan]
    huellas = [huella(c) for c in contenidos]
    errores, identicas = comprobar_repetidas(plan, huellas, destino)
    if errores:
        sys.exit("ERROR: fotos repetidas; no se ha hecho nada.\n  - " + "\n  - ".join(errores))
    if identicas:
        print(f"{identicas} de {len(plan)} ya copiadas e idénticas en {destino}.")

    revision = carpeta_revision(destino, a.estado)
    revision.mkdir(parents=True, exist_ok=True)
    with open(revision / "plan.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["original", "nuevo", "lechuga", "estado", "md5"])
        for (r, n, lch, est), h in zip(plan, huellas):
            w.writerow([r.name, n, lch, est, h])
    n_vistas = len(VISTAS)
    for g in range(len(secuencia)):
        grupo = plan[g * n_vistas:(g + 1) * n_vistas]
        mosaico([x[0] for x in grupo], [x[1] for x in grupo],
                revision / f"{g + 1:02d}_{grupo[0][2]}_{grupo[0][3]}.jpg")
    print(f"Plan y {len(secuencia)} mosaicos en {revision}")

    if not a.aplicar:
        print("Revisa los mosaicos. Si todo cuadra, repite el comando con --aplicar.")
        return
    # Se comprueba todo antes de copiar nada: o se copian todas o ninguna.
    for r, n, _, _ in plan:
        salida = destino / n
        if salida.exists():
            sys.exit(f"ERROR: {salida} ya existe; no se sobrescribe. Bórrala o usa otro destino.")
    for (r, n, _, _), contenido in zip(plan, contenidos):
        salida = destino / n
        salida.write_bytes(contenido)
        if r.suffix.lower() in {".jpg", ".jpeg"}:
            shutil.copystat(r, salida)  # como antes con copy2: conserva la fecha del archivo
    print(f"Copiadas {len(plan)} fotos a {destino} (originales intactos).")


if __name__ == "__main__":
    main()
