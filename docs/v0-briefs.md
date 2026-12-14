# Versión 0: briefs y prompts para Claude Code

Guardar este archivo en `docs/v0-briefs.md` del repositorio. Claude Code lo lee al empezar cada tarea, así que los prompts son cortos y el detalle vive aquí.

## Qué es la versión 0

Un programa que se ejecuta de extremo a extremo con modelos genéricos y sin datos propios. Valida la estructura del código, las pruebas y la medición de consumo. No evalúa calidad real: todavía no hay un modelo entrenado.

**Prueba de la versión 0 (criterio de hecho)**

1. `pytest -q` pasa y `ruff check .` no da avisos.
2. `python -m src.pipeline.run --input data/v0_test --out runs/v0_local --detector whole` genera, para cada imagen, un JSON y una imagen anotada.
3. Lo mismo con `--detector owlvit` en el portátil (CPU) y en Colab (T4).
4. Cada ejecución guarda tiempo por imagen, memoria y versiones de Python y PyTorch.
5. La nota `exp001` de Obsidian está completa, con el commit usado y los resultados medidos.
6. El repositorio lleva la etiqueta `v0`.

**Lo que la v0 no hace.** No detecta defectos ni emite ACCEPT: sin modelo de calidad, los seis grupos salen NO_VISIBLE y la salida global es REVIEW. No hay métricas de precisión. El detector genérico puede fallar con lechugas, y eso es esperable.

## Decisiones previas, con su valor por defecto

| Tema | Valor en la v0 | Pendiente de |
| --- | --- | --- |
| Detector | Imagen completa como una sola lechuga, y OWL-ViT opcional (Apache-2.0, zero-shot, [ficha](https://huggingface.co/google/owlvit-base-patch32)). COCO no tiene clase lechuga | Elegir el detector real en la v1 |
| Licencia del repositorio | Sin definir. La v0 no usa Ultralytics | Decisión AGPL-3.0 o Apache-2.0 |
| Salida global por etiqueta | Solo las 6 explícitas del manual. Las demás, REVIEW y marcadas como provisionales | Validación del tutor y el experto |
| Etiquetas YELLOW_BROWN | Dos valores: `YELLOW_BROWN_LIGHT` y `YELLOW_BROWN_MAJOR` | Confirmar con el tutor |
| Varias etiquetas por grupo | Un valor por grupo | Confirmar si hace falta multietiqueta |
| Imágenes de prueba | 3 a 5 fotos propias de una lechuga del súper (cenital, lateral y base), en `data/v0_test/`, sin subir a Git | Sirve también de captura piloto |

## Estructura objetivo

```text
src/
  config.py
  data/        schema.py, split.py
  evaluation/  aggregate.py
  pipeline/    types.py, run.py, draw.py,
               detectors/ (whole.py, owlvit.py), assessors/ (null.py)
  utils/       env.py, profiling.py
configs/       v0.yaml, salida_global.yaml
tests/         una carpeta de pruebas por módulo
```

## Reglas comunes a todas las tareas

- Una tarea por sesión: `/clear` al empezar y una rama `v0/<tarea>`.
- Modo plan primero (`Shift + Tab`): propone archivos, funciones y pruebas, sin editar, y espera la aprobación.
- En lógica determinista, primero las pruebas y después el código.
- Al terminar: pytest y ruff con su salida pegada, y la lista de archivos creados o modificados.
- No hace commit. El autor revisa con `git status` y `git --no-pager diff`.
- No añade dependencias sin pedirlo. No inventa datos, métricas ni versiones. No guarda imágenes ni pesos en el repositorio.
- Comentarios y docstrings en español, y cada función no trivial con una explicación en lenguaje llano.

**Prompt base** (se cambia solo el número de tarea):

```text
Lee CLAUDE.md y docs/v0-briefs.md. Trabaja solo en la TAREA N y aplica las reglas comunes del documento.
Entra primero en modo plan: propón archivos, funciones y pruebas, sin editar nada, y espera mi aprobación.
```

---

## TAREA 0: pruebas, linter y configuración

**Rama:** `v0/setup`

**Entrega**
- `pyproject.toml` con la configuración de pytest (`pythonpath = ["."]`, `testpaths = ["tests"]`, marca `slow` excluida por defecto) y de ruff (longitud de línea 100).
- `requirements.txt` con numpy, opencv-python, matplotlib, pandas, pyyaml y psutil. `requirements-dev.txt` con pytest y ruff. `requirements-detector.txt` con transformers. Sin `torch`.
- `src/config.py`: `load_config(ruta)` lee un YAML y devuelve un diccionario, con error claro si falta el archivo.
- `configs/v0.yaml` con el detector por defecto, el umbral y la consulta de texto.
- Una prueba mínima de `load_config`.
- Añadir a `CLAUDE.md` una sección "Desarrollo" con las reglas comunes.

**Criterio:** `pytest -q` pasa, `ruff check .` limpio y `python -c "from src.config import load_config"` funciona.

## TAREA 1: esquema de metadatos y partición por lechuga

**Rama:** `v0/datos`

**Entrega**
- `src/data/schema.py` con los seis grupos y sus valores permitidos, más `NO_VISIBLE`:
  - `corte`: CUT_OK, STEM_TOO_LONG, UNCLEAN_CUT, ROOT_REMAINS
  - `recorte`: TRIM_OK, UNDER_TRIMMED, OVER_TRIMMED
  - `hojas_ext`: OUTER_LEAVES_OK, OUTER_DAMAGE_LIGHT, OUTER_DAMAGE_MAJOR
  - `color`: COLOR_FRESH_OK, YELLOW_BROWN_LIGHT, YELLOW_BROWN_MAJOR, WILTING
  - `daño_fisico`: PHYSICAL_OK, TORN_LEAF, BRUISE_CRUSH
  - `daño_bio`: BIO_OK, ROT_DECAY, VISIBLE_PEST, PEST_DAMAGE, DISEASE_VISIBLE
- `validate_metadata(df)`: devuelve la lista de errores, sin lanzar excepción. Comprueba columnas presentes, valores válidos, `image_id` único y `fuente` y `licencia` no vacías.
- `src/data/split.py`: `group_split(df, group_col="lechuga_id", fracciones=(0.7, 0.15, 0.15), seed=42)`, determinista. Las filas sin `lechuga_id` forman cada una su propio grupo y emiten un aviso, porque en datasets públicos no se puede garantizar que no haya fugas.
- Columnas de `metadata.csv`: `image_id, fuente, licencia, etiqueta_original, lechuga_id, vista, sesion, corte, recorte, hojas_ext, color, daño_fisico, daño_bio, salida_global`.

**Pruebas (primero):** ninguna lechuga en dos particiones, mismo resultado con la misma semilla, proporciones aproximadas, valor inválido detectado, licencia vacía detectada, id vacío con aviso.

## TAREA 2: regla de agregación de la salida global

**Rama:** `v0/agregacion`

**Entrega**
- `configs/salida_global.yaml`: tabla etiqueta → nivel. Etiquetas OK → ACCEPT. Explícitas del manual: ROOT_REMAINS y ROT_DECAY → NON-CONFORMING; OUTER_DAMAGE_LIGHT, STEM_TOO_LONG y TORN_LEAF → REVIEW. Todas las demás con valor `PENDIENTE`, incluida VISIBLE_PEST (el manual es ambiguo).
- `src/evaluation/aggregate.py` con `aggregate(grupos, tabla)`, que devuelve el nivel y la lista de etiquetas provisionales.

**Reglas**
1. Cada etiqueta visible da su nivel. Una etiqueta `PENDIENTE` cuenta como REVIEW y se anota como provisional.
2. El resultado es el peor nivel de los grupos visibles.
3. ACCEPT solo si los seis grupos son visibles. Si alguno es NO_VISIBLE, el resultado no es mejor que REVIEW. El texto "máximo REVIEW" del manual se lee así y hay que confirmarlo con el tutor.
4. Sin ningún grupo visible, el resultado es REVIEW.
5. Una etiqueta desconocida lanza `ValueError` con un mensaje claro.

**Pruebas (primero):** todo OK da ACCEPT; un NO_VISIBLE da REVIEW; ROOT_REMAINS da NON-CONFORMING aunque el resto sea NO_VISIBLE; ningún grupo visible da REVIEW; etiqueta pendiente da REVIEW provisional; etiqueta desconocida lanza error; sustituir una etiqueta por otra peor nunca mejora el resultado.

## TAREA 3: pipeline de extremo a extremo

**Rama:** `v0/pipeline`

**Entrega** (implementada)
- `src/pipeline/types.py`: `Detection(box, score, label="lettuce")` (dataclass inmutable; `box` = `(x1, y1, x2, y2)` en píxeles) y los protocolos `Detector.detect(imagen)` y `Assessor.assess(imagen, deteccion)`. Las imágenes son arrays BGR de OpenCV.
- `detectors/whole.py`: `WholeDetector` devuelve la imagen completa, `(0, 0, ancho, alto)`, como una sola lechuga con puntuación 1.0.
- `detectors/__init__.py`: **registro de detectores** (`DETECTORS`, `crear_detector(nombre, cfg)`, `nombres_detectores()`). Un nombre desconocido lanza `ValueError` que lista los disponibles. Hoy solo existe `whole`; OWL-ViT se añade en la tarea 4 registrando su fábrica, que recibe la configuración de `configs/v0.yaml`.
- `assessors/null.py`: `NullAssessor` devuelve los seis grupos de `GROUPS` como `NO_VISIBLE`.
- `src/pipeline/imagenes.py`: `leer_imagen` y `guardar_imagen` con `cv2.imdecode` + `np.fromfile` y `cv2.imencode` + `tofile`, para que funcionen rutas con tildes y eñes en Windows. Extensiones admitidas: jpg, jpeg, png, webp y bmp.
- `src/pipeline/draw.py`: `dibujar` devuelve una copia con la caja y el nivel (más la puntuación) de cada lechuga, con color por nivel (verde, naranja, rojo). El texto se pasa a ASCII porque las fuentes de OpenCV no pintan tildes.
- `src/pipeline/run.py`: `python -m src.pipeline.run --input DIR [--out DIR] [--detector NOMBRE] [--config YAML] [--tabla YAML]`. Por cada imagen genera `<nombre>.json` y `<nombre>_anotada.jpg`. Reutiliza `load_config`, `GROUPS`/`NO_VISIBLE` de `schema.py` y `aggregate` con `configs/salida_global.yaml`; no duplica sus listas ni su lógica.
  - `main(argv)` se puede llamar desde las pruebas sin `subprocess`, y devuelve el código de salida: `0` si se procesó alguna imagen, `1` si ninguna y `2` si hay un error de uso (carpeta o configuración inexistentes, detector desconocido), con el motivo por la salida de errores.
  - Valores por defecto (calculados desde la raíz del repositorio, no desde la carpeta de trabajo): salida en `runs/v0` (ya ignorada por `.gitignore`), `configs/v0.yaml` y `configs/salida_global.yaml`. Si no se indica `--detector`, se usa el de `v0.yaml`.
  - Recorre la carpeta por orden alfabético, sin entrar en subcarpetas. Una extensión no admitida, una imagen ilegible o un nombre repetido con otra extensión (`foto.jpg` y `foto.png`) se saltan con un `UserWarning` y el proceso continúa.

**Cambios sobre el brief**
- `--detector` acepta los nombres del registro (hoy solo `whole`), no `whole|owlvit` fijos.
- `env` del JSON lleva solo `python` y `opencv`; la tarea 5 lo amplía con PyTorch y el dispositivo.
- El JSON se escribe en UTF-8 con `ensure_ascii=False` porque hay claves con eñe (`daño_fisico`, `daño_bio`).
- `label` de `Detection` no se vuelca al JSON (no figura en el esquema).
- Los tiempos son milisegundos con `time.perf_counter`, sin redondear. `total` cubre detección y evaluación, no la lectura ni la escritura de archivos.
- Se añadieron `--config`, `--tabla`, los códigos de salida y el aviso por nombre repetido; no estaban en el brief.

**Estructura del JSON** (los valores son de ejemplo, no resultados)

```json
{
  "image": "foto01.jpg",
  "lettuces": [
    {"box": [0, 0, 640, 480], "score": 1.0, "groups": {"corte": "NO_VISIBLE"}, "global": "REVIEW", "provisional_labels": []}
  ],
  "timing_ms": {"detect": 0.0, "assess": 0.0, "total": 0.0},
  "env": {"python": "...", "opencv": "..."}
}
```

En `groups` aparecen los seis grupos, en el orden de `GROUPS`; el ejemplo muestra solo uno.

**Criterios:** una imagen sin detecciones da `"lettuces": []` sin fallar; una imagen ilegible se salta con un aviso; las pruebas usan imágenes sintéticas creadas con numpy, nunca imágenes reales en el repositorio.

## TAREA 4: detector genérico opcional (OWL-ViT)

**Rama:** `v0/owlvit`

**Entrega** (implementada)
- `src/pipeline/detectors/owlvit.py`: `OwlViTDetector` con `OwlViTProcessor` y `OwlViTForObjectDetection` de `transformers`, modelo `google/owlvit-base-patch32`, registrado en el registro de detectores con el nombre `owlvit` (`crear_owlvit` es su fábrica).
  - **Importación perezosa:** `transformers` y `torch` solo se importan al crear el detector. Sin ellos, el error dice `pip install -r requirements-detector.txt`. En `main` ese error y los de red (`OSError`) acaban con código 2 y el motivo por la salida de errores.
  - **El modelo se carga una sola vez**, al crear el detector, no por imagen. El tiempo de carga queda en `tiempo_carga_s`, separado de la inferencia (que mide el pipeline en `timing_ms.detect`), y `run.py` lo muestra como `Carga del modelo: X s`. No se añade al JSON.
  - **Dispositivo:** `auto` usa `cuda` si hay GPU y `cpu` si no; `cuda` sin GPU es un error, no cae a CPU en silencio.
  - **Postprocesado de la librería:** se usa `OwlViTProcessor.post_process_grounded_object_detection(outputs, threshold, target_sizes)`, comprobado en `transformers` 5.19.0. En esa versión el procesador ya no tiene `post_process_object_detection` (sigue en `OwlViTImageProcessor`). `target_sizes` se pasa como `[(alto, ancho)]` de la imagen original; la librería devuelve las cajas en píxeles y puede devolver cajas fuera de la imagen.
  - **Postprocesado propio** (`postprocesar`, en numpy): descarta valores no finitos y puntuaciones que no superan el umbral → recorta a la imagen y redondea a píxeles → descarta cajas degeneradas (sin ancho o alto, también las que el recorte deja sin área) → NMS → ordena de mayor a menor puntuación → aplica `max_detecciones`. El tope va después del NMS para que las cajas repetidas no ocupen sitio.
- `src/pipeline/nms.py`: `nms(cajas, puntuaciones, iou_umbral)`, NMS voraz por IoU en numpy, sin dependencias nuevas. Suprime solo si el IoU es **mayor** que el umbral. Se comprueba contra `torchvision.ops.nms` en las pruebas (si torchvision está instalado).
- `configs/v0.yaml`, bloque `owlvit`: `modelo`, `consulta` (`a photo of a lettuce`), `umbral` (0.1), `max_detecciones` (10), `nms_iou` (0.5) y `dispositivo` (`auto`). Todos son obligatorios: el YAML es la única fuente de valores y el código no tiene valores por defecto escondidos. `max_detecciones` es un tope elegido para la v0, no un resultado.
- `run.py`: `--umbral` y `--consulta` sustituyen esos valores en una ejecución sin editar el YAML (solo valen para `owlvit`; con otro detector se ignoran con un aviso).
- Una prueba `@pytest.mark.slow` con el modelo real y una imagen sintética: solo comprueba que se ejecuta y que las cajas son válidas, no que encuentre una lechuga. El resto de pruebas usan un procesador y un modelo falsos y no descargan nada.

**Cambios sobre el brief**
- Umbral estricto: se conservan las cajas con puntuación **mayor** que el umbral, igual que hace la librería ("por encima del umbral").
- Se añadieron `modelo`, `max_detecciones`, `nms_iou` y `dispositivo` a la configuración, el NMS y las opciones de línea de comandos, que no figuraban en el brief.

**Avisos:** la primera ejecución descarga el modelo desde Hugging Face y requiere conexión. Es un modelo genérico: puede dar falsos positivos y no detectar lechugas. En la v0 solo se mide, no se mejora.

**Datos medidos en esta tarea** (portátil, CPU, `transformers` 5.19.0, PyTorch 2.14.1+cpu; orientativos, la medición rigurosa es la tarea 5):
- Tamaño del modelo: `model.safetensors` 612 983 940 bytes; la caché de Hugging Face del modelo ocupa 587 MiB en disco.
- Carga con la caché ya descargada: 11,03 s y 13,46 s en dos ejecuciones. La prueba `slow` completa, con la primera descarga, tardó 40 s.
- Inferencia con una imagen sintética de 480×640: 511 ms la primera llamada y entre 349 y 362 ms las cuatro siguientes. Sin detecciones sobre esa imagen sintética.
- No se ha probado con fotos reales de lechuga: no hay ninguna en el repositorio.

## TAREA 5: medición de entorno y consumo

**Rama:** `v0/medicion`

**Entrega** (implementada)
- `src/utils/env.py`: `get_env(detector, dispositivo)` devuelve un diccionario con `python`, `opencv`, `torch` (`None` si no está instalado), `sistema` (sistema operativo y versión, sin nombre de equipo ni de usuario), `device` (`cpu` o `cuda`), `detector`, `commit` (`git rev-parse --short HEAD` en la raíz del repo) y `dirty` (`True` si `git status --porcelain -- src configs` devuelve algo). Fuera de un repo o sin git, `commit` y `dirty` son `None` sin error. Ningún valor lleva rutas absolutas ni el usuario del sistema: si alguno las llevase, se sustituye por `None`. `torch` se lee de los metadatos del paquete (`importlib.metadata`), no con `import torch`, porque importarlo tarda segundos y con `whole` no hace falta.
- `src/utils/profiling.py`: `medir(func, repeticiones=5, calentamiento=1)` ejecuta `func` `calentamiento` veces sin medir y `repeticiones` veces midiendo con `time.perf_counter`, y devuelve la **mediana en ms**; `mediana(valores)`; `validar_repeticiones`; y `rss_mb()`, la memoria residente **actual** con `psutil`, en MB (tras la inferencia, no el pico).
- `src/pipeline/run.py`: `--repeticiones` (5 por defecto) y `--calentamiento` (1 por defecto). Cada imagen se procesa como un ciclo (detección, evaluación y agregación) que se repite; `detect` y `assess` de `timing_ms` son las medianas de las pasadas medidas y `total` la mediana del ciclo completo. Con `--repeticiones 1 --calentamiento 0` el comportamiento es el de antes. Valores inválidos dan código de salida 2 antes de cargar el modelo. El entorno se calcula una vez por ejecución, no por imagen.
- `src/pipeline/detectors/owlvit.py`: `OwlViTDetector.dispositivo` (público) para que el pipeline sepa si corrió en `cpu` o `cuda`.

**Claves nuevas del JSON** (las anteriores no cambian): `image_size` (`[ancho, alto]`), `model_load_ms` (de `tiempo_carga_s`; `null` si el detector no carga modelo), `rss_mb`, `timing_ms.repeticiones` y `timing_ms.calentamiento`, y `env` ampliado (`torch`, `sistema`, `device`, `detector`, `commit`, `dirty`, además de `python` y `opencv`). Son los campos que ya lee el registro de experimentos.

**Cambios sobre el brief**
- `total` es la mediana del ciclo completo, no la suma de las medianas de `detect` y `assess`; con varias repeticiones, `total ≥ detect + assess` ya no tiene por qué cumplirse exactamente.
- Con los valores por defecto, `owlvit` hace `repeticiones + calentamiento` = 6 inferencias por imagen. Quien llame a `procesar_imagen` directamente conserva `repeticiones=1` y `calentamiento=0`; los 5 y 1 son los de la línea de comandos.
- `dirty` cuenta también los archivos nuevos sin seguir en `src` y `configs`.
- Las pruebas del pipeline que fijaban el JSON con igualdad exacta pasan a comprobar que contiene al menos las claves de antes.

**Pruebas:** que `env` devuelva las claves esperadas (con git, platform y psutil simulados), que la mediana se calcule bien con tiempos simulados, con número par e impar de repeticiones, que el calentamiento no cuente, que `commit` y `dirty` sean `None` fuera de un repo, que ningún valor de `env` lleve rutas absolutas ni el usuario, y que el JSON del pipeline traiga las claves nuevas y conserve las anteriores.

**Datos medidos en esta tarea** (portátil, CPU, `whole` y `owlvit` sobre dos imágenes sintéticas de 640×480; orientativos, no son lechugas):
- `whole`: una sola medida (`--repeticiones 1 --calentamiento 0`) dio 0,0100 ms de detección; con 5 repeticiones tras 1 de calentamiento, la mediana fue 0,0009 ms.
- `owlvit` con `--repeticiones 3 --calentamiento 1`: mediana de detección 333,6 ms, carga del modelo 11 102 ms y memoria residente 982 MB (con `whole`, 79 MB).

## TAREA 6: notebook de Colab

**Rama:** `v0/colab`

**Entrega** (implementada)
- `notebooks/01_v0_colab.ipynb` (nbformat 4.5, kernel `python3`, metadatos `accelerator: GPU` y `gpuType: T4`). Solo orquesta: no importa nada de `src/`, todo lo que hace es lanzar `python -m src.pipeline.run`. Es Python puro, sin `!` ni `%`, para que cada celda se pueda comprobar con `ast.parse`. Se entrega sin salidas ni `execution_count`.
- Celdas de código, en orden:
  - **a) Parámetros:** `REPO_URL`, `COMMIT = "main"`, `CARPETA_DRIVE = "/content/drive/MyDrive/tfg-lechugas"` e `IMAGENES = CARPETA_DRIVE + "/data/v0_test"`; derivados `REPO = "/content/TFG-VisionArtificial"`, `RUNS = "/content/runs"` y `PYTHON`. Define `ejecutar(comando, cwd=None, comprobar=True)`: lanza el comando, enseña su salida en directo y, si falla, lanza `RuntimeError` para que el notebook se pare en esa celda.
  - **b) Drive:** `drive.mount`; comprueba que `IMAGENES` existe y tiene al menos una imagen (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, sin distinguir mayúsculas; una carpeta con nombre de foto no cuenta). Si no, para con `FileNotFoundError` y dice que hay que subir las fotos a esa carpeta.
  - **c) Repositorio:** `git clone` (o `git fetch --all --tags` si ya está), `git checkout COMMIT`, `git pull --ff-only` solo si `COMMIT` es una rama, `os.chdir` al repo e impresión de `git rev-parse --short HEAD`.
  - **d) Dependencias:** `pip install -q -r requirements.txt -r requirements-detector.txt`, sin `torch` ni `torchvision` (Colab ya los trae).
  - **e) Entorno:** imprime `sys.version`, `torch.__version__`, si hay CUDA, el nombre de la GPU y `transformers.__version__`. Son los datos que hay que dar al registrar el experimento.
  - **f) Descarga del modelo:** pipeline con `--detector owlvit --repeticiones 1 --calentamiento 0` en `/content/runs/_descarga_owlvit`. Solo baja el modelo y calienta la caché; no se copia ni se registra.
  - **g) Medición válida:** pipeline con `--detector owlvit` (5 repeticiones y 1 de calentamiento, los valores por defecto) en `/content/runs/v0_colab_owlvit`.
  - **h) Copia:** `shutil.copytree` de esa carpeta a `MyDrive/tfg-lechugas/runs/v0_colab_owlvit` (`dirs_exist_ok=True`: repetirla sobrescribe) y lista de archivos copiados con su tamaño.
- Una celda de texto inicial (requisitos y qué produce) y otra final: descargar la carpeta a `runs/v0_colab_owlvit` del repo local y registrarla con `/registrar-experimento exp001 runs/v0_colab_owlvit`.
- `tests/test_notebook_colab.py`: ver Pruebas.

**Cambios sobre el brief**
- Solo se ejecuta `owlvit` en Colab, no «los dos detectores»: `whole` no usa GPU y ya está medido en local. La fila que falta de `exp001` es «owlvit / Colab T4».
- Se añade una ejecución previa de descarga (celda f) y la medición válida va en otra carpeta (celda g): así la carga del modelo y la caché no contaminan los tiempos y solo se registra la segunda.
- Los resultados van a `MyDrive/tfg-lechugas/runs/v0_colab_owlvit`, no a `.../runs/v0`, para que el nombre coincida con el de `runs/` en local y con la fila de la nota.
- `ejecutar()` sustituye a los comandos con `!`: es más largo, pero para en el primer fallo y se puede probar sin Colab.
- La copia a Drive incluye las fotos anotadas (`*_anotada.jpg`) además de los JSON; van a Drive, no al repositorio.
- `ejecutar()` trocea el comando como en Linux (`shlex`): está pensado para Colab, donde las rutas llevan `/` y no tienen espacios. En Windows habría que pasarle rutas con `/`.

**Pruebas** (`tests/test_notebook_colab.py`, 61 casos)
- Sobre el notebook real: `nbformat == 4` y kernel `python3`; ninguna celda de código con salidas ni `execution_count` (las de código llevan las dos claves y las de texto no llevan `outputs`); ningún texto con `C:\Users`, `C:/Users`, `/Users/`, `token`, `secret`, `password` ni `Bearer` (sin distinguir mayúsculas, en el JSON crudo y en el texto de las celdas); el código menciona `requirements.txt` y `--detector owlvit`; pide GPU; ids de celda únicos; pasa `nbformat.validate`; ocho celdas de código en el orden descrito; cada una es Python válido; no importa `src`; no hay magics; ningún `pip install` nombra torch.
- Con Drive, git y comandos simulados se **ejecutan** las celdas: parámetros, `ejecutar` (salida en directo, código de salida, error si falla), la comprobación de fotos (carpeta ausente, vacía, extensiones, mayúsculas), clonar o actualizar, hash frente a rama, las órdenes exactas de pip y del pipeline (`cwd` en la raíz del repo, `--repeticiones 1 --calentamiento 0` solo en la descarga, carpeta propia en la medición) y la copia a Drive (solo la medición válida; repetirla no falla).
- Comprobadores con notebooks de ejemplo: uno con salidas y `execution_count` falla y uno limpio pasa; cada texto prohibido, nbformat 3, otro kernel, y la falta de `requirements.txt` o de `--detector owlvit` se detectan.
- Orden seguido: sin notebook las pruebas del notebook fallaban con «No existe el notebook»; con un notebook de ejemplo con salidas fallaban solo las dos de salidas (16 problemas, 2 por cada celda de código); con el notebook limpio pasan. Además se mutaron 23 aspectos del notebook (descarga, orden de git, pip, copia, comprobaciones de fotos...) en copias fuera del repo y todas las mutaciones se detectaron.

**Lo que no se ha comprobado:** el notebook **no se ha ejecutado en Colab** (aquí no hay Colab ni GPU). Se han verificado su estructura, que el Python de cada celda es válido, que las órdenes coinciden con las del pipeline que sí se ejecuta en local y que las celdas a) y g), con el `ejecutar` real y el detector `whole` sobre fotos sintéticas, lanzan el pipeline y paran ante un fallo.

**Medición con CUDA (revisión, sin cambios en `src/`).** No hay `torch.cuda.synchronize()` en `src/`; los tiempos incluyen la espera a la GPU de forma implícita: dentro de `detect()` el postprocesado indexa con una máscara booleana y copia a CPU (`.cpu()`), y ambas operaciones bloquean hasta que la GPU termina, y el cronómetro envuelve `detect()` entero. Matices al leer los datos de Colab: `model_load_ms` incluye `import torch` y `transformers`, crear el contexto CUDA y mover el modelo, no solo leer pesos; `Memoria (MB)` es RAM del proceso, no VRAM; la primera inferencia en GPU incluye inicializaciones perezosas (el calentamiento por defecto las descarta). Una sincronización explícita sería una tarea aparte.

**Antes de hacer commit:** comprobar que el notebook sigue sin salidas ni rutas ni datos personales. Si se abre y se ejecuta en Colab y se vuelve a guardar, borrar las salidas (*Clear All Outputs*); la prueba lo comprueba.

## Tarea v1-06: ingesta de la tanda 1 real

**Rama:** `v1/06-ingesta-tanda1-real`

**Entrega** (implementada)
- La hoja real de la tanda 1 responde a «¿Se ve el daño en las fotos?» con los textos de un desplegable, que el lector no entendía. Por decisión del autor, la hoja no se toca: los textos van como alias en la clave opcional nueva `se_ve_dano` de `configs/datasets/propio_tanda1.yaml`. «Sí, bien» y «Solo en alguna vista» equivalen a sí, y «No se ve» a no.
- `src/data/hoja_captura.py`: `leer_se_ve(valor, alias=None)`. «no», «sí» y vacío valen siempre (`RESPUESTAS_SE_VE`). Los alias se comparan con `normalizar`, así que no importan mayúsculas, tildes ni signos. Un texto desconocido sigue siendo un error, y el mensaje lista los textos aceptados.
- `src/data/propio.py`: `_validar_se_ve` y el campo `Reglas.se_ve_alias`. Solo se admiten las claves «sí» (o «si») y «no», cada una con una lista de textos no vacíos. Es un error que un texto esté en las dos o que signifique lo contrario de una respuesta básica (por ejemplo, «No» en la lista de «sí»). Una clave `no` sin comillas también da error, porque YAML la lee como `False`. Sin la clave, el comportamiento es el de antes, y el piloto no cambia.
- El CSV de excepciones (`data/raw/propio/excepciones_tanda1.csv`, fuera del repositorio) lo ha sustituido el autor: el recuento de hojas amarillas tiene prioridad sobre `WILTING`, que solo queda en LI-005 48h, y `ROT_DECAY` va en 48h, 96h y 168h de LI-005 y LB-005.

**Limitación** (decisión del autor): «Solo en alguna vista» se lee como sí. La etiqueta de `daño_fisico` es por toma, así que en alguna de las vistas de esa toma el daño puede no verse aunque la foto lleve el defecto. Marcarlo vista a vista (con la columna `vista` del CSV de excepciones) queda como mejora futura.

**Resultado de la ingesta** (`--comprobar` y después la ingesta real)
- Sin errores: 168 fotos de 6 lechugas, 42 tomas completas de 4 vistas y 7 excepciones. Ninguna foto sin fila y ninguna fila sin fotos. La subcarpeta `_revision/` se ignora con un aviso.
- Salida global de referencia por toma (las vistas se combinan con `combinar_toma` y después se aplica `aggregate`, como en `src/pipeline/lechuga.py`): 8 ACCEPT, 24 REVIEW y 10 NON-CONFORMING. Las cuatro tomas con estado 4 salen ACCEPT. Por foto no sale ninguna ACCEPT, porque cada vista deja `corte` o `daño_fisico` en NO_VISIBLE.
- Idempotencia: una segunda ejecución de la ingesta real no cambia ni `data/metadata.csv` ni ninguno de los 169 archivos de `data/processed/propio_tanda1`. Las filas de otras fuentes y sesiones no cambian.

**Pruebas:** `leer_se_ve` con alias y sin ellos; los alias del YAML de la tanda 1 (el piloto no tiene ninguno); ocho formas no válidas de `se_ve_dano`; una ingesta sintética con los tres textos de la hoja real («No se ve» oculta `daño_fisico`, y «Solo en alguna vista» y «Sí, bien» lo dejan como está); y la misma hoja sin alias da error.

## Tarea v1-07: fotos repetidas en el envejecimiento

**Rama:** `v1/07-fotos-repetidas`

**Problema** (comprobado)
- En `data/raw/propio/tanda1`, las cuatro vistas de LI-005 y LB-005 son el mismo archivo en 48h, 96h y 168h: 8 grupos de 3 copias según el MD5.
- `_revision/96h/plan.csv` y `_revision/168h/plan.csv` apuntan a los originales de la carpeta 48h (`IMG_3928`–`IMG_3935`). En el historial de órdenes se ve que `renombreFotos.py` se ejecutó con `--origen ...\diarias\48h` y `--estado 96h` y `--estado 168h`.
- Al convertir en memoria los 32 HEIC salen 32 MD5 distintos. Las 24 fotos repetidas coinciden byte a byte con los de 48h. Las de 24h y 48h están bien. Hay que rehacer las 16 fotos de 96h y 168h.
- El script no lo frenó por tres motivos: no relacionaba `--origen` con `--estado`, buscaba con `rglob` y, antes de copiar, solo miraba si ya existía el nombre de salida, no el contenido.

**Entrega** (implementada)
- `scripts/renombreFotos.py`:
  - `huella` calcula el MD5 de unos bytes, el mismo que da `Get-FileHash -Algorithm MD5`.
  - `contenido_salida` devuelve los bytes que se escribirán. Un JPG va tal cual. Un HEIC se gira con `exif_transpose` y se convierte a JPEG con calidad 95 en memoria. La copia escribe esos mismos bytes; en los JPG se conserva la fecha del archivo con `copystat`, como antes con `copy2`.
  - `comprobar_carpeta_estado`: si la carpeta de `--origen` se llama `<N>h` y no coincide con `--estado` (o no hay `--estado`), da error y no hace nada. Con otro nombre de carpeta no comprueba nada.
  - En modo `--estado` solo se leen las fotos sueltas de `--origen`. Si alguna subcarpeta tiene imágenes, da error (`subcarpetas_con_fotos`). La tanda 1 sin `--estado` sigue buscando en subcarpetas, como antes.
  - `comprobar_repetidas` se ejecuta antes de crear `_revision`, así que también funciona sin `--aplicar`. Da error si dos originales del lote dan la misma foto, o si una salida ya está en el destino con otro nombre; el mensaje nombra cada pareja. Si coincide con el mismo nombre, solo informa («N de 8 ya copiadas e idénticas»): así se puede revisar otra vez una toma ya copiada para comprobarla.
  - `plan.csv` tiene una columna nueva, `md5`, con la huella de cada salida.
- `src/data/propio.py`: `fotos_repetidas(carpeta, fotos)`. Calcula el MD5 de cada archivo crudo y devuelve un error por cada grupo de archivos idénticos, con su lechuga, estado y vista. Dos `image_id` nunca pueden tener los mismos bytes, tampoco dos vistas de la misma toma (decisión del autor). Se llama en `ingerir()` justo después de `leer_fotos` y sigue el camino de error que ya existía: un único `ValueError`, sin escribir nada, también con `--comprobar`. Solo detecta copias exactas; las casi iguales las busca la etapa 2 con dHash.
- `tests/data/conftest.py`: el fixture `ingesta_sintetica` escribía todas las fotos con los mismos bytes. Ahora cada foto lleva su nombre en un comentario JPEG. Los píxeles no cambian, y la ingesta quita los comentarios, así que las fotos procesadas son iguales que antes.

**Resultado:** `python -m src.data.ingesta_propia --config configs/datasets/propio_tanda1.yaml --comprobar` sobre los datos actuales falla con los 8 grupos y no escribe nada.

**Pendiente** (lo hace el autor; nada de esto toca el código):
- apartar las 16 fotos malas sin borrarlas;
- rehacer 96h y 168h desde `originales_tanda1/diarias/<N>h`, revisando los mosaicos antes de `--aplicar`;
- regenerar la ingesta de la tanda 1, `data/processed/etapa2_v2` y los ZIP de Colab.

Las etiquetas de `metadata.csv` no cambian, porque salen de la hoja y de las excepciones, no de la imagen. Aun así, el autor debe confirmar, viendo las fotos buenas, las excepciones y los recuentos de 96h y 168h. exp005 y exp006 usaron los datos erróneos; las repeticiones serán exp007 (pipeline) y exp008 (CV).

**Pruebas:**
- script: carpeta de otro estado; carpeta del mismo estado o sin código; el incidente reproducido (misma carpeta con 48h y después con 96h da error, con `--aplicar` y sin él, y no se copia nada); originales idénticos; subcarpetas con `--estado`; dos estados desde carpetas distintas sin hashes repetidos y con `md5` correcto en `plan.csv`; revisar otra vez un estado ya copiado.
- ingesta: copia en otra toma y en la misma toma, con `--comprobar` y sin él (el error lista solo los archivos repetidos y no escribe nada), y `fotos_repetidas` hace un error por grupo.

## Tarea v2-04: validación cruzada por lechuga

**Rama:** `v2/04-validacion-cruzada`

**Objetivo.** Hay 10 lechugas propias (LI-001 a LI-005 y LB-001 a LB-005). Una partición fija deja muy pocas para medir, así que se usa validación cruzada por lechuga con K=5: cada pliegue deja fuera 1 iceberg y 1 batavia, se entrena con el resto y se predicen las que quedaron fuera. Así cada lechuga la predice un modelo que no la vio, y las 42 tomas de la tanda 1 se pueden comparar directamente con exp005.

**Dataset `etapa2_v2`** (`configs/datasets/etapa2_v2.yaml`, `src/data/dataset_etapa2.py`)
- Es igual que etapa2_v1 salvo en la fuente propia, que ahora tiene `sesiones: {piloto: ..., tanda1: ...}` y `particion: cv`. La forma v1 (`imagenes` + `sesion`, en `train`) sigue valiendo, pero mezclar las dos formas es un error. `particion` solo admite `train` o `cv`.
- `candidatos_propio` cruza cada sesión con sus filas de `metadata.csv`. Un `image_id` que aparece en dos sesiones es un error. Los `recorte_id` se numeran por `image_id`. La partición nueva `cv` (`PARTICION_CV`) la admite `validar_recortes`, y el informe solo la cuenta si alguna fuente la usa, así que el informe de v1 no cambia.
- **Duplicados** (propuesta aprobada por el autor). Una foto propia `cv` nunca se quita. Si una propia tiene copias públicas, se quitan las públicas, de cualquier partición. Cada una se apunta en `informe.json → duplicados.propias_con_publicas` y el informe da un aviso. Dos propias de **lechugas distintas** que son duplicadas dan **error** con sus `recorte_id` y sus lechugas, porque podrían caer en pliegues distintos. Entre propias de la misma lechuga solo se informa. Los grupos de etapa2_v1 (`propio_000057/61` y `59/63`) son de LI-001, en las vistas C y G de los estados 0 y 24h, así que no dan error. Fuera de `cv`, la regla de prioridad no cambia.
- `leer_recortes` da error con filas `cv` salvo que se le pase `admitir_cv=True`. El entrenamiento normal no las descarta en silencio, sino que pide `--cv-lechuga`.

**Entrenamiento** (`configs/train/etapa2_effb0_cv.yaml`, `src/train/etapa2/`)
- `python -m src.train.etapa2 --config configs/train/etapa2_effb0_cv.yaml --exp-id <id> --cv-lechuga [K] [--copiar-a DIR] [--smoke]`.
  - Sin número, K sale de `validacion_cruzada.k` (5).
  - El YAML es el de exp004 con `etapa2_v2`, 15 épocas fijas y la sección opcional `validacion_cruzada` (`k`, `metadata`, `valid_informativa`, `pipeline`, `entradas`, `smoke_pliegues` y `smoke_tomas`), validada con el mismo rigor que el resto. El YAML de v1 sigue valiendo.
- `cv.py` (sin torch):
  - `repartir_lechugas`: dentro de cada variedad baraja con la semilla y reparte una a una entre los pliegues, sin reiniciar entre variedades. Con 5 + 5 lechugas y K=5 sale 1 de cada variedad por pliegue.
  - **Estratificación por ROT_DECAY** (petición del autor, antes del commit): las lechugas con algún `ROT_DECAY` en `daño_bio` de `metadata.csv` (`lechugas_con_rot`, ahora LI-005 y LB-005) van a pliegues distintos.
    - Dentro de cada variedad se colocan primero en el hueco cuyo pliegue tenga menos ROT_DECAY; si hay empate, decide la semilla.
    - El resto va como antes. Sin lechugas con ROT_DECAY, el reparto es idéntico al anterior.
    - Se mantiene 1 iceberg + 1 batavia por pliegue, y el reparto es determinista.
    - `folds.json` guarda `lechugas_rot_decay`. Si hay más lechugas con ROT_DECAY que pliegues, avisa en `avisos`.
    - Con los datos reales y la semilla 42 quedan LI-005 con LB-004 y LB-005 con LI-004, sin avisos.
  - `crear_folds` y `validar_folds`.
  - `tabla_pliegue`: las propias de prueba salen del train, el resto de propias pasa a `train` y las públicas conservan su partición.
  - `comprobar_sin_fuga` compara contra **el train del pliegue**, por `image_id` y por lechuga, y una coincidencia da error.
  - `preparar_estado`:
    - escribe `folds.json` y `huellas.json` (sha256 de la config canónica con K y smoke, de `folds.json` y de `recortes.csv`);
    - al reanudar lee `folds.json` en vez de recalcularlo y para si K o alguna huella no coincide, diciendo cuál;
    - el marcador `HECHO.json` lleva el sha256 de cada archivo y se escribe lo último en `copiar_pliegue`;
    - `pliegue_hecho` comprueba esos sha;
    - `apartar` renombra a `.descartado-N` sin borrar.
- `entrenar.py`:
  - `preparar_datos` se parte en lectura y `preparar_desde_tabla`. En CV, el sobremuestreo x5 y los pesos de clase salen solo del train del pliegue, y valid no es obligatorio.
  - `ejecutar` usa `entrenar_en_carpeta`, que admite `seleccion="ultimo"`. En ese modo solo hay `ultimo.pt`, no se escribe `mejor.pt`, no se recarga nada y valid (yssp/phs) se calcula cada época solo para vigilar (`valid_informativa`). El scheduler es el coseno fijo de siempre, que no depende de valid.
  - El comportamiento v1 no cambia.
- `cv_ejecutar.py` (cambio sobre el brief: el plan ponía `ejecutar_cv` en `entrenar.py`; va en un módulo aparte para no alargarlo). Hace, en orden:
  1. Prepara el estado, en `--copiar-a/<exp-id>` o, sin esa opción, en `runs/<exp-id>`.
  2. **Comprobación previa**, sin modelos: las tomas de todas las lechugas de `folds.json` (62 con los datos actuales) tienen que estar en `entradas`, y sus fotos tener fila en `metadata.csv` y al revés. Si no, error.
  3. Para cada pliegue sin marcador:
     - datos del pliegue, fuga y entrenamiento con el último punto;
     - predicción de sus lechugas de prueba;
     - copia al estado y marcador. Un destino a medias se renombra antes de copiar.
  4. Unión.
  - El detector se carga una vez por proceso.
  - Un `exp-id` que ya existe se reanuda.
  - `--smoke` hace solo `smoke_pliegues` pliegues con `smoke_tomas` tomas, junta lo hecho y lo avisa.

**Predicción de las propias de prueba** (`src/pipeline/prueba_cv.py`)
- Reutiliza `procesar_toma` de la v2-03 sin cambios, con las mismas fotos sin procesar que exp005 (`data/raw/propio/piloto/piloto_jpg` y `data/raw/propio/tanda1`, decisión aprobada), `mejor_deteccion`, `recortar` y JPEG 95 en memoria.
- `config_para_pliegue` toma `configs/eval/pipeline_lechuga.yaml` y solo cambia los pesos (el `ultimo.pt` del pliegue), el dispositivo, la medición (1 pasada sin calentamiento) y `fuga_recortes=None`. La fuga contra `etapa2_v1` no aplica en CV, y el resumen lo dice: `"fuga": {"contra": "train del pliegue", ...}`.
- Las tomas con alguna vista menos (LB-001 estado 4, sin cenital) se combinan sin error.
- Escribe `predicciones_foto.csv` y `predicciones_toma.csv` con la columna `pliegue`, sin mosaicos.
- La prueba de recorte idéntico (`tests/pipeline/test_config_lechuga.py`) compara ahora el pipeline con etapa2_v1 y con etapa2_v2.

**Unión y métricas** (`src/train/etapa2/cv_metricas.py`)
- `juntar_pliegues` da error si una lechuga sale en un pliegue que no la tenía en prueba, si falta o si una toma está repetida.
- Con `metricas_grupos` y `metricas_global` de la v2-03 calcula, sobre **todas** las lechugas, **por sesión** (`tanda1`: 42 tomas, comparables con exp005) y **por variedad**:
  - las métricas por grupo, por foto y por toma;
  - la matriz 3x3 de la salida global por toma;
  - las tomas que **rebajan** o **suben** la gravedad.
- También da el resumen por lechuga y `daño_bio` en yssp/phs test por pliegue, con su media y su desviación muestral.
- Salida en el estado: `resumen_cv.json`, `tabla_cv.md` y las predicciones unidas.

**Notebook** `notebooks/04_cv_etapa2.ipynb`: mismas celdas que el 03, más la descompresión de `propio_crudas.zip` y la copia de `metadata.csv`. Una sola celda lanza la CV con `--cv-lechuga K --copiar-a <Drive>/runs`. La reanudación la hace Python: basta volver a ejecutar la celda. El smoke va a `<EXP_ID>_smoke`.

**Pruebas** (sin modelos ni fotos reales):
- Reparto:
  - ninguna lechuga en dos pliegues ni sin pliegue;
  - la semilla fija da siempre el mismo reparto;
  - 1 iceberg + 1 batavia por pliegue;
  - las lechugas con ROT_DECAY nunca comparten pliegue, con varias semillas y K; con 5 + 5 (1 de cada variedad con ROT_DECAY) y K=5 se cumplen las dos condiciones; sin ROT_DECAY el reparto no cambia; hay aviso cuando no se puede;
  - K no válido da error.
- Pliegues y datos:
  - un pliegue nunca entrena con sus lechugas de prueba;
  - la fuga se comprueba contra el train del pliegue;
  - los pesos por clase salen solo del train del pliegue: una clase que solo tiene LI-001 queda con peso 0 en su pliegue;
  - se guarda el último punto, no el mejor (con el criterio de valid forzado a bajar).
- Unión: la de las predicciones y sus errores; las métricas por subconjunto, que coinciden con las calculadas a mano; las rebajas y subidas; y la media de `daño_bio`.
- Reanudación:
  - un pliegue completo se salta y uno a medias se repite;
  - `folds.json` se reutiliza;
  - un hash distinto o un K distinto da error;
  - si la copia falla a mitad, no se escribe el marcador;
  - un destino a medias se renombra.
- La comprobación previa.
- El dataset v2: sesiones, `image_id` repetido entre sesiones, `particion` y las reglas de duplicados.
- La config.
- El notebook.

---

## Tarea v3-01: revisor A (extractor congelado + clasificador simple)

**Rama:** `v3/01-revisor-a`

**Objetivo.** exp008 (EfficientNet-B0 ajustado) generaliza mal con 10 lechugas propias. El revisor A usa un extractor preentrenado y **congelado** que convierte cada recorte en un vector, y encima pone un clasificador simple por grupo. Se evalúa con la **misma** validación cruzada por lechuga de la v2-04: el mismo `folds.json` que exp008 y las mismas métricas por grupo, por foto, por toma y de la salida global. Las fotos de prueba pasan por el mismo pipeline (`procesar_toma`).

**Extractores** (`configs/train/revisor_a.yaml`, `src/train/revisor_a/config.py`)
- `dinov2_s14` = `vit_small_patch14_dinov2.lvd142m`: 518 px, dimensión 384.
- `siglip2_b16` = `vit_base_patch16_siglip_224.v2_webli`: 224 px, dimensión 768. Viene en timm 1.0.30.
- Licencia de los pesos de los dos: **apache-2.0**, según su `pretrained_cfg` y su ficha de Hugging Face.
- `EXTRACTORES` guarda la licencia, el parche y el lado de cada modelo. `resolucion: null` usa el del modelo; si se da otro valor, tiene que ser múltiplo del parche.
- Tiempo en CPU (16 hilos), medido con `--smoke`: DINOv2 a 518 px va a 3,2 recortes/s (≈ 77 min para los 14 626 recortes) y SigLIP 2 a 9,4 recortes/s (≈ 26 min). DINOv2 se queda a 518 px (decisión del autor) y la extracción completa se hace en local.

**Extracción** (`python -m src.train.revisor_a.extraer --config configs/train/revisor_a.yaml [--extractor N] [--smoke]`, `extraer.py`)
- Carga el modelo de timm con `pretrained=True` y `num_classes=0`, en modo `eval` y sin gradientes.
- Lee `recortes.csv` con `leer_recortes`, que quita las filas sin ningún grupo visible. Así, la caché tiene las filas que se usan, no todas las del CSV (cambio sobre el plan).
- Preprocesado: `cuadrar` (sin deformar ni cortar, como EfficientNet) con el lado, la interpolación y la media/desv. del modelo, y relleno de su color medio. No hay aumentos. Se descartó el recorte central de timm porque cortaría el tallo.
- Va por lotes con `DataLoader` y barra `tqdm`, en CPU o GPU.
- El docstring explica por qué extraer una vez para todos los pliegues no produce fuga.

**Caché** (`cache.py`)
- Se guarda en `data/processed/etapa2_v2/caracteristicas/` con el nombre `<modelo>_<lado>px[.smoke]`, en tres archivos:
  - `.npy`: los vectores (float32);
  - `.csv`: `posicion,recorte_id`;
  - `.json`: cómo se extrajo, la huella sha256 de `recortes.csv`, `n`, `dim` y `tiempo_extraccion_s`.
- Diferencias con el enunciado: la huella va en el `.json` y no repetida en cada fila del CSV, y el lado va en el nombre.
- Al leer, da error si la huella no coincide, si las filas de los archivos no casan o si hay ids repetidos. El `.json` se escribe el último.

**Clasificador** (`clasificador.py`)
- Por grupo, solo con las filas visibles (NO_VISIBLE fuera). Pasos: `StandardScaler` ajustado con el train del pliegue y después una regresión logística (`C`, `max_iter`) o un kNN con distancia coseno (`k_vecinos`, `pesos`).
- **Sobremuestreo ×5** de las propias con `indices_por_epoca`, el mismo código que la v2-04. Repetir una fila equivale a darle peso 5 en la logística, el scaler también la cuenta y en el kNN le da 5 votos.
- **Pesos de clase** (petición del autor): por defecto `inv_raiz`, con la misma función `pesos_por_clase` y contados **después** del sobremuestreo, igual que en la v2-04 (`objetivos["train"][indices]`). Se pasan a la logística como `class_weight` en un diccionario. `balanced` es una opción del YAML y equivale a `inverso`. El kNN no usa pesos de clase y lo avisa.
- Una clase sin ejemplos en el train del pliegue tiene probabilidad 0 y el aviso de la v2-04. Con una sola clase, el clasificador es constante y avisa. Si un grupo no tiene ninguna fila visible, da error.
- `predecir_grupos` devuelve lo mismo que `etapa2.modelo.predecir`.

**CV** (`python -m src.train.revisor_a.cv --config configs/train/revisor_a.yaml --exp-id <id> [--extractor N] [--smoke]`, `cv.py`)
- Reutiliza de la v2-04: `leer_recortes`, `variedades_de`, `lechugas_con_rot`, `preparar_estado`, `tabla_pliegue`, `comprobar_sin_fuga`, `comprobar_tomas_prueba`, `predecir_pliegue`, el marcador y `juntar`.
- `validacion_cruzada.folds_de` (por defecto `runs/exp008-repeticion/folds.json`): `preparar_estado(folds_dados=...)` usa ese reparto después de `comprobar_folds_dados`, que exige el mismo K, las mismas lechugas y las mismas variedades. Si difiere del que daría la semilla, avisa. Con los datos reales, el contenido es idéntico al de exp008; solo cambian los finales de línea.
- La huella de la config incluye la del `.npy`: si la caché cambia, una ejecución reanudada se para.
- Por pliegue:
  - ajuste con los vectores cacheados de su train;
  - `daño_bio` en yssp/phs test con `evaluar_conjunto`;
  - las lechugas de prueba pasan por `procesar_toma` con RF-DETR (exp002, de `configs/eval/pipeline_lechuga.yaml`) y un `ClasificadorEnVivo` (extractor en vivo + clasificadores del pliegue);
  - coseno de cada foto entre el vector en vivo y el de su recorte en la caché, en `coseno_cache.csv` y en el resumen;
  - tiempos de ajuste y de predicción.
- Salidas en `runs/<exp_id>/` en el formato de la v2-04, más la clave `revisor_a` en `resumen_cv.json`: extractor, licencia, caché y tiempo de extracción, clasificador, tiempos y coseno por pliegue.
- La opción de combinar con EfficientNet se quitó (decisión del autor). `predicciones_foto.csv` de exp008 solo guarda la probabilidad de la etiqueta elegida, así que la combinación será otra tarea.

**Cambios en la v2-04 (compatibles)**
- `cuadrar`/`Cuadrar` admiten `relleno` e `interpolacion`. Por defecto, el resultado es el mismo que antes, y una prueba lo comprueba.
- `preparar_estado` admite `folds_dados`.
- `_juntar` pasa a llamarse `juntar` y admite `extra`.

**Dependencia:** `scikit-learn==1.9.1` (BSD-3-Clause, publicada el 2026-09-10) en `requirements-train.txt`. En local se instaló con un constraints que fija torch: torch 2.14.1 y torchvision 0.29.1 no cambiaron.

**Prueba local (smoke, CPU, datos reales):** con los dos extractores, el pliegue 1 y 2 tomas, el coseno con la caché sale entre 0,997 y 0,9999.

**Pruebas** (extractor simulado, sin pesos ni datos reales):
- Caché: la huella, el error cuando no coincide, el orden de `recorte_id` y la longitud de los archivos.
- Extracción: el orden con lotes, el encaje sin cortar y la normalización.
- Clasificador:
  - NO_VISIBLE excluido y estandarización solo con el train;
  - ×5 de las propias;
  - pesos iguales a los de la v2-04 (`preparar_desde_tabla`) en la tabla sintética, en los tres modos;
  - `balanced` igual que en sklearn;
  - clase ausente, clase única y kNN coseno.
- `folds_dados` y la CV de extremo a extremo:
  - sin fuga entre pliegues;
  - salidas aceptadas por `juntar_pliegues`;
  - coseno y tiempos;
  - reanudación y caché cambiada.
- YAML con errores claros.
- Salidas sin rutas absolutas.

## Tarea v3-02: revisor B (PatchCore como red de seguridad)

**Rama:** `v3/02-revisor-b`

**Objetivo.** Un detector de anomalías PatchCore (Roth et al., CVPR 2022) escrito en el propio código, **sin Anomalib**, que aprende solo lo "normal" (fotos sanas). Se usa como red de seguridad sobre exp008: si marca una toma como anómala y exp008 dijo ACCEPT, la toma pasa a REVIEW. Nunca baja la gravedad. Se evalúa con el mismo `runs/exp008-repeticion/folds.json` y con las fotos de prueba por el mismo pipeline (`procesar_toma` con RF-DETR de exp002).

**Datos normales** (`datos.py`)
- Por pliegue y tipo de lechuga (variedad de `metadata.csv`: iceberg o batavia), solo fotos propias del train del pliegue y solo vistas C, F y G.
- Sana = `hojas_ext`, `color`, `daño_fisico` y `daño_bio` en OK o NO_VISIBLE. `corte` y `recorte` no cuentan. La etiqueta OK de cada grupo es la primera de `GROUPS` en `schema.py`.
- Medido antes de implementar: 77 fotos sanas C/F/G de 185. En el train de cada pliegue hay siempre 4 lechugas sanas por tipo: iceberg 36–42 fotos y batavia 17–26 (la más pobre, batavia del pliegue 4).

**Extractor** (`configs/train/revisor_b.yaml`, `config.py`, `extractor.py`)
- Por defecto `wrn50` = `wide_resnet50_2.tv_in1k`, capas layer2 y layer3, 224 px. Licencia **bsd-3-clause** e interpolación bilineal, leídas de su `pretrained_cfg` en timm 1.0.30. Ojo: `wide_resnet50_2` sin etiqueta carga `racm_in1k` (pesos de timm, apache-2.0), no los de torchvision que usa el artículo. Se eligió `tv_in1k` (decisión del autor); `racm_in1k` queda admitido en la tabla.
- Opción `dinov2_s14` = `vit_small_patch14_dinov2.lvd142m` (apache-2.0), último bloque (tokens de parche), lado múltiplo de 14.
- Al cargar, se comprueba que la licencia y la interpolación de `pretrained_cfg` son las de `EXTRACTORES_B`, y `prune_intermediate_layers` quita las capas que no se usan.
- Preprocesado: la `transformacion_extractor` del revisor A (`cuadrar` sin deformar, relleno = color medio, normalización del modelo).

**PatchCore** (`patchcore.py`, solo numpy, y `extractor.py`)
- Agregación local: `avg_pool2d` 3×3 con paso 1 en cada capa; layer3 reescalada (bilineal) a la rejilla de layer2 y concatenadas: 28×28 parches de 1536 números.
- Banco por pliegue y tipo con coreset k-center voraz (10 %), sobre una proyección aleatoria gaussiana a 128 dimensiones, con semilla.
- Puntuación de parche = distancia euclídea al vecino más cercano del banco; de imagen = máximo de parches. Mapa de calor = puntuaciones de parche reescaladas al recorte y suavizadas con σ = 4 (solo para dibujar).
- **Simplificaciones respecto al artículo:** `cuadrar` a 224 en vez de redimensionar a 256 y recortar el centro; sin la reducción de dimensión a 1024 del código oficial; k-center exacto con un punto inicial en vez de la variante aproximada; sin la reponderación de la puntuación de imagen (ecuación 7, que el código oficial tampoco usa por defecto); un banco por pliegue y tipo; el umbral lo pone este trabajo (el artículo solo da AUROC).

**Umbral** (`umbral.py`)
- Dentro del train de cada pliegue y tipo, se deja fuera una lechuga cada vez, se construye el banco con las demás, se puntúan sus fotos sanas y el umbral es el percentil 95 de todas esas puntuaciones. Las lechugas de prueba no entran en ningún paso.
- Con una sola lechuga sana (no pasa con exp008), aviso y se deja fuera una toma cada vez; con una sola toma, error.
- El banco final tiene 4 lechugas y los del umbral 3: el umbral tiende a ser algo conservador.

**Toma y combinación.** Una toma es anómala si alguna de sus vistas C, F o G supera el umbral. `combinar_salida`: solo ACCEPT + anómala → REVIEW; el resto se queda igual.

**CV** (`python -m src.train.revisor_b.cv --config configs/train/revisor_b.yaml --exp-id <id> [--extractor N] [--smoke]`, `cv.py`)
- Reutiliza de la v2-04: `leer_recortes`, `variedades_de`, `lechugas_con_rot`, `preparar_estado` con `folds_dados`, `tabla_pliegue`, `comprobar_sin_fuga`, `comprobar_tomas_prueba`, `predecir_pliegue`, el marcador, `juntar_pliegues`, `calcular_resumen_cv` y la fila de la tabla global; del revisor A, `_folds_dados`, `_bloque`, `_validacion_cruzada` y `transformacion_extractor`.
- Las fotos de prueba pasan por `procesar_toma` con un "clasificador" `CapturaRecortes`, que guarda cada recorte (mismo RF-DETR, recorte y JPEG 95 que exp008) y devuelve una predicción neutra que no se usa. Así no se copia nada del pipeline.
- Comprobación previa sin modelos: exp008 tiene exactamente las mismas tomas y cada lechuga en el mismo pliegue. La huella de la config incluye la de `predicciones_toma.csv` de exp008.
- Las características de las fotos sanas se calculan una vez por proceso (extractor fijo, sin fuga); bancos y umbrales, dentro de cada pliegue.
- Salidas en `runs/<exp_id>/`: `resumen_cv.json`, `tabla_cv.md`, `predicciones_foto.csv` y `predicciones_toma.csv` (con `salida_exp008`, `salida_combinada` y la referencia), `umbrales.json` (umbral, puntuaciones dejando una fuera, banco antes y después del coreset, tiempos), `mapas/mosaico_calor.jpg` (12 fotos repartidas entre VP, FN, FP y VN), `folds.json`, `huellas.json` y, por pliegue, `mapas.npz`, `recortes/` y el marcador `HECHO.json`.

**Métricas y tabla** (`metricas.py`; añadidos del autor)
- Detección de defecto de aspecto **por toma primero** (métrica principal, `auroc_deteccion_toma`); por foto después, con la nota de que `daño_fisico` por foto no es fiable porque «Solo en alguna vista» se leyó como visible.
- AUROC por Mann-Whitney sobre la puntuación normalizada (puntuación / umbral, porque cada pliegue y tipo tiene su umbral), y AUROC por pliegue con la cruda; sensibilidad, especificidad y matriz 2×2; desglose por tipo y por defecto (ROT_DECAY, color, hojas_ext, daño_fisico).
- Las tomas con ROT_DECAY una a una (lechuga, estado, normalizada máxima, anómala).
- Combinación: la tabla de la salida global de la v2-04 para exp008 sin combinar y combinada (todas, piloto, tanda1 y por tipo) y el **techo** de la regla: tomas ACCEPT de exp008, cuántas tienen referencia REVIEW o NON-CONFORMING (lo que puede arreglar) y cuántas ACCEPT (lo que puede estropear).
- Se cuentan aparte las tomas con defecto que solo está en la base (B), que el revisor B no puntúa.

**Prueba local (CPU, datos reales):** smoke `exp011-revB-smoke` en 1 min 27 s con la descarga de los pesos (características de las 77 sanas en 10,6 s; bancos de 2 038 y 3 293 parches). Ejecución completa: `exp011-revB-wrn50`.

**Pruebas** (extractor y detector simulados, sin pesos ni datos reales): coreset con tres grupos (un punto de cada uno y cobertura); distancia al vecino con números conocidos; puntuación de imagen = máximo; umbral sin la lechuga que se deja fuera, caso de una lechuga y de una toma; selección de sanas (B fuera, aspecto en OK, NO_VISIBLE y corte/recorte admitidos); la combinación nunca baja la gravedad; AUROC a mano; agregación 3×3; CV de extremo a extremo (ningún banco con lechugas de prueba, toma anómala = alguna vista, reanudación sin cargar modelos, exp008 que no casa, smoke); YAML con errores claros; salidas sin rutas absolutas ni usuario. Una prueba `slow` comprueba la forma 28×28×1536 con la arquitectura real de timm sin pesos.

## Tarea v3-03: análisis OK / defecto sin reentrenar

**Rama:** `v3/03-ok-defecto`

**Objetivo.** Propuesta para el tutor (la agrupación la decide él): cuánto rinde el sistema si cada grupo se reduce a OK / DEFECTO. Solo lee predicciones ya guardadas de la CV por lechuga; nada de torch ni de reentrenar.

**Uso:** `python -m src.eval.ok_defecto --config configs/eval/ok_defecto.yaml --salida runs/analisis-ok-defecto` (`src/eval/ok_defecto.py`). El YAML da `metadata` (solo para la sesión de cada toma) y dos listas de nombre corto → carpeta: clasificadores (exp008-repeticion, exp009-revA-dinov2, exp010-revA-siglip2) y revisor B (exp011-revB-wrn50, exp012-revB-dinov2). Rutas relativas; error claro si falta o sobra una clave, una ruta es absoluta o un nombre se repite.

**Agrupación.** OK = `ETIQUETA_OK` del grupo; cualquier otra etiqueta del grupo = DEFECTO; NO_VISIBLE en la referencia queda fuera de ese grupo y una predicción NO_VISIBLE cuenta como fallo (igual que la métrica multiclase). Igual en predicción y referencia. `ETIQUETA_OK` de `src/train/revisor_b/datos.py` pasa a cubrir los seis grupos (antes solo los de aspecto; decisión del autor); el revisor B solo la usa con los de aspecto, así que no cambia.

**Métricas** (reutilizan `metricas_grupo` y `metricas_global` de `src/pipeline/metricas_lechuga.py`, `calcular_resumen_cv` y `_sesion_por_toma` de `cv_metricas.py`, `defectos_aspecto` de `revisor_b/datos.py` y `NOTA_FOTO` de `revisor_b/metricas.py`)
- Por grupo, por toma (principal) y por foto (complemento, con la nota de daño_fisico): EE binaria, sensibilidad (defectos detectados), especificidad (OK bien dados), VP/FN/FP/VN y n, junto a la EE multiclase del mismo grupo.
- **Añadido del autor:** junto a cada EE, el azar = 1 / número de clases con soporte en la referencia de ese subconjunto (0,5 en la binaria; convención de la EE ajustada de scikit-learn) y, en `resumen.json`, `ee_menos_azar`. Con una sola clase presente, azar y `ee_menos_azar` = None («no aplica» en la tabla): la EE es el acierto de esa clase y no se compara con el azar (decisión del autor). Notas en la cabecera de la tabla: la EE binaria sube casi siempre porque el azar pasa de 1/K a 0,5, y la del caso de una sola clase.
- Salida global binaria por toma (aceptable = ACCEPT; no aceptable = REVIEW o NON-CONFORMING) y cuántas no aceptables salen aceptables, en total y según su referencia. **Añadido del autor:** también las filas «exp008 + revisor B» con la columna `salida_combinada` de cada revisor B.
- Defecto de aspecto por toma de las cinco ejecuciones (clasificadores con `defectos_aspecto` sobre sus etiquetas; revisor B con `anomala`).
- Las tomas con ROT_DECAY una a una: etiqueta predicha de daño_bio y su versión agrupada por clasificador; si el revisor B la marca.
- Subconjuntos: todas, piloto, tanda1, batavia e iceberg (en la tabla, «mantecosa (batavia en el código)»).

**Comprobaciones** (error claro si fallan): mismas tomas (lechuga, estado) en todas las ejecuciones y sin repetir; mismas fotos y misma referencia por grupo y de la salida global en los clasificadores; misma referencia global en el revisor B y su `defecto_ref` igual al defecto de aspecto de esa referencia; `salida_exp008` del revisor B igual a la salida global del clasificador con que se combinó (el de `combinacion.exp008_carpeta`); mismas variedades en todos los `folds.json`; EE multiclase recalculada igual a la de cada `resumen_cv.json` (todas, sesiones y variedades; por toma, por foto y salida global).

**Salidas:** `tabla.md` (lista para la memoria, coma decimal) y `resumen.json`, sin rutas absolutas (se comprueba antes de escribir).

**Pruebas** (CSV sintéticos): agrupación (OK de los seis grupos, defectos, NO_VISIBLE, etiqueta ajena); binaria con números a mano, NO_VISIBLE fuera y como fallo, sin positivos; azar; dos defectos confundidos aciertan en binaria; salida global binaria y conteo de no aceptables que salen aceptables; defecto de aspecto igual en clasificador y revisor B; ROT_DECAY; errores de coincidencia (toma que falta, repetida, referencia distinta, `defecto_ref`, variedades) y de coherencia multiclase; YAML real y mal escrito; `main` de extremo a extremo sin rutas absolutas. Aún no se ha ejecutado sobre runs/ (lo hace el autor tras el merge).

---

## Tarea v3-04: renombreFotos con lista de lechugas (tanda 2)

**Rama:** `v3/04-renombre-lechugas`

**Objetivo.** Generar los JPG renombrados de la tanda 2 con `scripts/renombreFotos.py`. Hasta ahora las lechugas del envejecimiento eran fijas (LI-005 y LB-005, 8 fotos por toma). En la tanda 2 se fotografían cuatro cada día (LI-006, LI-007, LB-006, LB-007, 16 fotos), y el estado inicial también se renombra con este script.

**Datos previos (fuera del repositorio, hechos antes de la rama):** los 128 HEIC de la tanda 2 están en `data/raw/propio/originales_tanda2/`, repartidos por la fecha EXIF (`DateTimeOriginal`) en `estado0/` (4 dic) y `diarias/<N>h`, con N = días desde el 4 dic × 24: 48h, 72h, 120h, 144h, 168h, 192h y 216h. Son 16 fotos por día. El autor revisó antes un mosaico por día. El MD5 de cada HEIC se guardó antes de moverlos y se comprobó después.

**Cambios en `scripts/renombreFotos.py`**
- `--lechugas LI-006,LI-007,LB-006,LB-007`: lista y orden de las lechugas de la toma, 4 fotos por lechuga en el orden C, F, G, B. Solo vale con `--estado`; sin él da error, porque el modo tanda 1 tiene su propia secuencia. Por defecto es `LI-005,LB-005`, así que las órdenes de la tanda 1 no cambian. `leer_lechugas` comprueba que cada elemento sea un lechuga_id (`<MAYÚSCULAS>-NNN`, la forma que acepta la ingesta) y que ninguno esté vacío ni repetido, antes de escribir nada.
- `secuencia_envejecimiento(estado, lechugas)` recibe la lista. El número de fotos esperado sale de ella (4 × lechugas).
- `--estado 0` se acepta además de `<N>h` (`0h` sigue sin valer). Los nombres son `<ID>_0_<vista>.jpg`, como el estado 0 de la tanda 1, y la revisión va a `_revision/0/`.
- `comprobar_carpeta_estado`: una carpeta `estado0` solo se acepta con `--estado 0`. Una carpeta `<N>h` sigue exigiendo el mismo `--estado`.

**Pruebas** (`tests/scripts/test_renombre_fotos.py`, fotos sintéticas): secuencia de 16 nombres en orden; `--aplicar` con `--lechugas` ordena por EXIF y copia 16; 15 o 17 fotos dan error; `--lechugas` no válido (minúsculas, sin 3 cifras, repetida, vacía, separador `;`) y `--lechugas` sin `--estado` dan error sin escribir nada; `--estado 0` con `--lechugas`; carpeta `estado0` con otro estado, o carpeta `48h` con `--estado 0`, da error. Para que el auxiliar de pruebas dé 16 fotos distintas, el paso de color pasa de 30 a 15 (con 30 se pasaba de 255 y las últimas salían iguales). Las pruebas que ya había pasan sin cambios. Los JPG de la tanda 2 aún no se han generado: lo hace el autor tras el merge.

## Tarea v1-08: ingesta de la tanda 2 y etapa2_v3

**Rama:** `v1/08-ingesta-tanda2`

**Datos (fuera del repositorio).** 128 JPG en `data/raw/propio/tanda2` de LI-006, LI-007 (iceberg), LB-006 y LB-007 (`batavia` en el código; son mantecosas), en 8 estados: 0 (4 dic), 48h, 72h, 120h, 144h, 168h, 192h y 216h (13 dic). Antes de la ingesta, el autor renombró `LI-00_168h_G.jpg` a `LI-007_168h_G.jpg` (su MD5 era el de esa foto en `_revision/168h/plan.csv`). En la hoja corrigió la podredumbre de LB-007 a 48h y 72h y revisó los recuentos de LI-007 en 120h, 144h y 168h.

**Ingesta** (`src/data/propio.py`, `configs/datasets/propio_tanda2.yaml`)
- `propio_tanda2.yaml` es una copia de la tanda 1 con las mismas reglas: recuentos USDA 3/5 provisionales, matriz de visibilidad, alias de «¿Se ve el daño en las fotos?», estados y envejecimiento. Lo que cambia: `sesion: tanda2`, las rutas, `hoja_nombre: Hoja1` y la conservación `ambiente` de las cuatro lechugas. No tiene CSV de excepciones.
- Clave opcional nueva `podredumbre` (`columna`, `grupo`, `"sí"`, `"no"`). En la tanda 2, «¿Podredumbre visible?» Sí → `ROT_DECAY` y No → `BIO_OK` en `daño_bio`, en todas las tomas y vistas.
  - Se aplica después de `por_estado`/`envejecimiento` y antes de la visibilidad. Un CSV de excepciones, si lo hubiera, ganaría.
  - Se lee con `leer_se_ve` sin alias (sí, si o no). Una celda vacía o con otro texto es un error con su fila: no se adivina.
  - Solo admite grupos de `por_estado`, no de recuentos, y etiquetas del grupo. «no» sin comillas da error.
  - Nuevos campos `Reglas.podredumbre` y `FilaHoja.podredumbre` (con valor por defecto). Sin la clave, el piloto y la tanda 1 no cambian.
- Clave opcional nueva `condiciones` (texto libre): «bolsa de plástico hermética con papel mojado, temperatura ambiente». Va a `informe.json` y a la consola. **El esquema de metadata.csv no cambia**: allí va `conservacion: ambiente` y `temperatura_c` queda vacía (no hay dato). Sin la clave, el informe no lleva `condiciones`, así que los de piloto y tanda 1 quedan iguales.
- Fotos con los mismos bytes: ya daba error `fotos_repetidas` (v1-07). Se añade una prueba con la config de la tanda 2.

**Resultado de la ingesta:**
- 128 fotos, 32 tomas completas de 4 vistas y 0 excepciones. Las 1681 filas que ya había en `metadata.csv` no cambian, y una segunda ejecución deja `metadata.csv` y `data/processed/propio_tanda2` iguales.
- Referencia por toma (`combinar_toma` + `aggregate`): tanda 2 da 5 ACCEPT, 0 REVIEW y 27 NON-CONFORMING. Las 16 tomas de batavia salen NON-CONFORMING por `ROOT_REMAINS`, heredado del estado 0.
- Las 14 lechugas (piloto 8/10/2, tanda1 8/24/10, tanda2 5/0/27) suman 21 ACCEPT, 34 REVIEW y 39 NON-CONFORMING en 94 tomas.

**Dataset `etapa2_v3`** (`configs/datasets/etapa2_v3.yaml`)
- Es una copia de etapa2_v2 con la sesión `tanda2: data/processed/propio_tanda2` y la salida `data/processed/etapa2_v3`. Mismo RF-DETR de exp002, umbral 0.5, recorte, dHash, semilla y fuentes públicas.
- No se tocan `etapa2_v2.yaml`, `data/processed/etapa2_v2` (con `caracteristicas/`) ni `runs/exp008-repeticion/folds.json`. Se comprobó con sha256 antes y después.
- **Grupo revisado como «no duplicados»** (decisión del autor, cambio sobre el brief).
  - La primera construcción paró por la regla de la v2-04: el dHash juntaba por cadena cuatro recortes propios de dos lechugas, `propio_000317, 000337, 000345, 000361`. Son las vistas C de LI-006 48h y 120h y de LI-007 0 y 192h.
  - Son cuatro HEIC distintos, con MD5 distintos. Con la foto entera, la distancia dHash mínima es 8. El autor revisó las fotos: cada una es de la lechuga y el estado de su nombre.
  - Nueva clave opcional `duplicados.no_duplicados` (`leer_no_duplicados`, `RevisionDuplicados`): una lista de `{recortes, motivo}`. Cada entrada pide al menos dos `recorte_id` distintos y un motivo no vacío, y un id no puede estar en dos entradas.
  - En `resolver_duplicados`, un grupo entre lechugas no da error solo si sus propias son **exactamente** esos `recorte_id`. Con uno de más o de menos sigue siendo error, igual que cualquier otro grupo. Las propias del grupo aceptado no se quitan; sus copias públicas, si las hubiera, sí.
  - El grupo aceptado sale con sus lechugas, la distancia y el motivo en `informe.json → duplicados.no_duplicados` y en la consola. Un grupo de la lista que no aparece va a `no_duplicados_sin_usar` y da un aviso, porque puede indicar que cambió la numeración.
  - Sin la clave (v1, v2) el resumen no cambia.
- **Resultado:**
  - 375 recortes propios en `cv` (79 del piloto, 168 de tanda1 y 128 de tanda2), con BIO_OK 255 y ROT_DECAY 120.
  - Las fuentes públicas son idénticas a v2: yssp 4789/1044/491 y phs 5316/1791/948 en train/valid/test, con los mismos 1686 recortes quitados por duplicado.
  - Las 247 propias que ya estaban en v2 tienen la misma fila y la misma imagen, byte a byte.
  - Sin detección (imagen entera): LB-002_0_G y LB-002_6_C, como en v2, más LB-006_0_B de la tanda 2.
  - El grupo revisado sale en `informe.json` con Hamming <= 4.

**Pliegues** (`src/train/etapa2/folds.py`, `configs/folds/etapa2_v3_k7.json`)
- `python -m src.train.etapa2.folds --dataset data/processed/etapa2_v3 --k 7 --semilla 42 --salida configs/folds/etapa2_v3_k7.json [--comprobar]`.
- Usa las mismas funciones que la CV: `variedades_de`, `lechugas_con_rot` y `crear_folds`. El algoritmo no cambia: con 7 iceberg, 7 batavia y K=7 deja una de cada variedad por pliegue y separa las 6 lechugas con `ROT_DECAY`.
- Es más estricto que la CV: cualquier aviso es un error, y no sobrescribe un archivo con otro reparto.
- El JSON va en el repositorio porque solo lleva lechuga_id y variedad. Sirve como reparto fijo para `folds_de`.
- **Reparto** (con el `recortes.csv` real, igual que la simulación del plan; sin avisos):

  | Pliegue | Prueba |
  |---|---|
  | 1 | LB-006, LI-004 |
  | 2 | LB-005, LI-002 |
  | 3 | LB-002, LI-005 |
  | 4 | LB-004, LI-007 |
  | 5 | LB-003, LI-006 |
  | 6 | LB-001, LI-003 |
  | 7 | LB-007, LI-001 |

  Cada pliegue tiene una iceberg y una mantecosa, y como mucho una lechuga con `ROT_DECAY`; el pliegue 6 no tiene ninguna.

**Pruebas:**
- `tests/data/test_propio.py`:
  - el YAML de la tanda 2 tiene las mismas reglas que el de la tanda 1;
  - siete formas no válidas de `podredumbre`, y `condiciones` que no es texto;
  - una ingesta sintética con Sí, Si y No: las condiciones van al informe y no al CSV;
  - una celda vacía o desconocida da error con la fila y no escribe nada;
  - una excepción gana a la columna;
  - la tanda 1 no lee la columna ni cambia su informe;
  - dos fotos idénticas en la tanda 2 dan error.
- `tests/data/test_dataset_etapa2.py`:
  - etapa2_v3 es v2 más la tanda 2 y la lista de revisados;
  - el grupo revisado no da error, no se quita nada y sale con el motivo en el resumen y en la consola;
  - otro grupo entre lechugas sigue dando error aunque haya revisados;
  - un grupo con un recorte de más o de menos da error;
  - un revisado que no aparece da aviso;
  - sin la clave, el resumen no cambia;
  - nueve formas no válidas de `no_duplicados`;
  - v3 lista los cuatro `recorte_id` y v2 ninguno.
- `tests/pipeline/test_config_lechuga.py`: el detector y el recorte del pipeline coinciden también con v3.
- `tests/train/etapa2/test_folds.py`:
  - 14 lechugas con K=7 dan 1+1 por pliegue y como mucho 1 con rot, con un reparto determinista;
  - los avisos son un error;
  - no se sobrescribe un reparto distinto;
  - la CLI con `--comprobar` no escribe.

**Fuera del alcance:** apuntar `etapa2_effb0_cv.yaml` y los revisores a etapa2_v3 con K=7 y la tanda 2 en `entradas`.

---

## Tarea v3-05: preparar la repetición de exp008, exp009 y exp012 sobre etapa2_v3

**Rama:** `v3/05-repeticion-v3`

**Objetivo.** Relanzar los mismos sistemas sobre etapa2_v3 (14 lechugas, pliegues de `configs/folds/etapa2_v3_k7.json`) sin cambiar ningún hiperparámetro, umbral ni regla: EfficientNet CV (exp008 → exp013, Colab), revisor A DINOv2 (exp009 → exp014, local) y revisor B DINOv2 (exp012 → exp015, local). Cada uno se lanza con su comando de siempre (no hay comando único). También se deja lista la comparación de la salida global que el autor necesita para aplicar el criterio del 13 dic. El criterio no se aplica aquí.

**Configs nuevas** (copias; las de v2 no se tocan)
- `configs/train/etapa2_effb0_cv_v3.yaml`, `configs/train/revisor_a_v3.yaml` y `configs/train/revisor_b_v3.yaml`. Respecto a su config de v2 solo cambian:
  - `datos.dataset` → `data/processed/etapa2_v3`;
  - `validacion_cruzada.k` → 7;
  - `validacion_cruzada.folds_de` → `configs/folds/etapa2_v3_k7.json`;
  - `validacion_cruzada.entradas`: se añade `data/raw/propio/tanda2`;
  - en el revisor A, además, `extraccion.carpeta` → `data/processed/etapa2_v3/caracteristicas` (caché nueva; la de v2 no se toca);
  - en el revisor B, además, `exp008.carpeta` → `runs/exp013-repeticion-v3` (se combina con exp013).
- `extractor:` sigue como en v2 (en el revisor B, `wrn50`). exp009 y exp012 se lanzaron con `--extractor dinov2_s14`, y exp014 y exp015 se lanzan igual.
- `configs/eval/ok_defecto_v3.yaml`: exp013 y revA-dinov2 (exp014) como clasificadores, y revB-dinov2 (exp015) como revisor B. Salida en `runs/analisis-ok-defecto-v3`.

**Cambio de código: `folds_de` en el CV de la etapa 2** (`src/train/etapa2/config.py`, `src/train/etapa2/cv_ejecutar.py`)
- El CV de EfficientNet repartía siempre con la semilla; los revisores ya leían `folds_de`. Ahora `validacion_cruzada.folds_de` es una clave opcional también aquí.
- Si está, `ejecutar_cv` lee ese JSON (`leer_folds_de`, `FileNotFoundError` si falta) y lo pasa como `folds_dados` a `cv.preparar_estado`. Esa función ya comprobaba K, lechugas y variedades, y que el reparto no cambie al reanudar. El `folds.json` de exp013 es así copia exacta del del repositorio.
- Si el reparto dado no es el que daría la semilla, sale un aviso (igual que en el revisor A). `resumen_cv.json` guarda `folds_de`. Las métricas no cambian.
- Sin la clave, `a_diccionario()` no la incluye: la config de v2 da el mismo diccionario y la misma huella que antes.
- `juntar` admite `mas_avisos` para ese aviso.

**ZIP para Drive** (`src/utils/zips.py`, nuevo, solo biblioteca estándar)
- `comprimir`: escribe con `zipfile` y nombres con `/`, en orden fijo. La carpeta raíz es opcional y `--solo` limita a unas subcarpetas. Salta las subcarpetas `_xxx`, como la ingesta. Los JPG van sin comprimir. Escribe primero un `.parcial`. No sobrescribe sin `--sobrescribir` y se niega a escribir dentro del repositorio.
- `extraer`: cambia `\` por `/` en cada nombre (un ZIP de `Compress-Archive` de PowerShell 5.1 los lleva así, y `extractall` en Linux crearía archivos llamados `imagenes\x.jpg`). Rechaza `..`, rutas absolutas y letras de unidad. Quita la carpeta raíz si todas las entradas la traen. `--exigir` exige archivos o carpetas. Ante cualquier fallo para sin escribir nada.
- Se usa por línea de órdenes porque las pruebas de los notebooks prohíben importar `src` en sus celdas.
- ZIP generados fuera del repositorio, en la carpeta padre:
  - `etapa2_v3.zip`: 15 131 entradas, las mismas que archivos en disco, todas bajo `etapa2_v3/` y ninguna con `\`. `recortes.csv` e `informe.json` son idénticos al original. `testzip` sin errores.
  - `propio_crudas_v3.zip`: 375 fotos (79 del piloto, 168 de la tanda 1 y 128 de la tanda 2).

**Notebooks**
- `notebooks/04_cv_etapa2.ipynb`:
  - Drive por defecto en `MyDrive/TFG-VisionArtificial`;
  - parámetros nuevos: `DATASET_NOMBRE` (`etapa2_v3`), `CONFIG` v3, `K` 7, `EXP_ID` `exp013-repeticion-v3`, `ZIP_CRUDAS` `propio_crudas_v3.zip`, `CARPETAS_CRUDAS` (piloto, tanda1 y tanda2) y `PESOS_EXP002_DRIVE`;
  - c) comprueba también los pesos de exp002;
  - f) y g) extraen con `src.utils.zips` (`--exigir recortes.csv imagenes/` y las tres carpetas de crudas);
  - g) copia los pesos de exp002 a `runs/exp002-etapa1-rfdert-n/pesos/`, donde los espera `pipeline_lechuga.yaml`;
  - los folds no se suben: los da `folds_de`;
  - sin salidas.
- `notebooks/03_entrenamiento_etapa2.ipynb`: solo la ruta de Drive por defecto y la extracción con `src.utils.zips`. Sin salidas.

**Comparación (a)/(b)/(c)** (`src/eval/comparacion_seguridad.py`, `configs/eval/comparacion_v3.yaml`)
- En la v2 no existía código para combinar exp008 con el daño_bio de exp009. Es un módulo nuevo (decisión del autor); ok_defecto no cambia.
- Sobre las mismas tomas y pliegues calcula, para cada sistema, la EE de la salida global por toma, los aciertos, las rebajas y las subidas. Reutiliza `metricas_global` y `errores_gravedad`. Se calcula en todas las tomas, por sesión y por variedad.
- Los tres sistemas:
  - (a) exp013 solo;
  - (b) exp013 + daño_bio de exp014: si exp014 da daño_bio distinto de BIO_OK y exp013 dijo ACCEPT, la toma pasa a REVIEW (regla elegida por el autor; NO_VISIBLE no cuenta como defecto y se informa de cuántas tomas lo tienen);
  - (c) exp013 + exp015 con la regla del revisor B (`combinar_salida`), recalculada y comprobada contra la `salida_combinada` guardada.
- Comprobaciones previas (error claro si fallan):
  - mismas tomas sin repetir;
  - mismo pliegue por toma;
  - mismo reparto en los tres `folds.json`;
  - misma referencia global y de daño_bio;
  - el revisor B combinado con ESTE clasificador, y su `salida_exp008` igual a la salida de exp013.
- Si alguna ejecución es smoke, sale un aviso. `tabla.md` lleva las tres filas juntas y `resumen.json` guarda además las matrices 3×3 y cuántas tomas cambia cada regla. No aplica ningún criterio.
- Comprobado sobre las salidas reales de v2 (exp008, exp009 y exp012) en una carpeta temporal, solo para ver que lee el formato real: la fila (a) da la EE de exp008 (0,686).

**Smoke local en CPU** (`--exp-id v3-05-smoke-etapa2 --cv-lechuga --smoke` con la config v3): comprobación previa con 94 tomas y 375 fotos (1 toma incompleta, la de v2); pliegue 1 (LB-006, LI-004) hecho; el `folds.json` escrito es idéntico a `configs/folds/etapa2_v3_k7.json` y no avisa de reparto distinto. Los smoke de los revisores no se han lanzado: los lanza el autor.

**Pruebas**
- `tests/utils/test_zips.py`:
  - nombres seguros e inseguros;
  - ida y vuelta;
  - `/` y carpeta raíz;
  - `--solo` y `_xxx`;
  - no sobrescribe y no escribe en el repositorio;
  - extracción de un ZIP con `\` de verdad (el nombre se pone después de crear el `ZipInfo`, porque en Windows `zipfile` normaliza al crearlo y al leerlo);
  - mezcla de raíces, duplicados tras normalizar y `--exigir`;
  - CLI.
- `tests/train/etapa2/test_etapa2_config.py`: `folds_de` opcional, null, inválido; sin él el diccionario no cambia.
- `tests/train/etapa2/test_etapa2_cv_ejecutar.py`:
  - con `folds_de` se usa ese reparto y avisa si no es el de la semilla;
  - igual al de la semilla, no avisa;
  - archivo que falta y K distinto paran antes de entrenar.
- `tests/config/test_configs_v3.py`:
  - cada config v3 carga con su cargador;
  - la diferencia aplanada con la de v2 (YAML y lo cargado) es exactamente la de la lista de arriba;
  - K coincide con el JSON de folds;
  - la caché es otra;
  - las de v2 siguen igual;
  - ok_defecto_v3 y comparacion_v3 usan las mismas carpetas.
- `tests/eval/test_comparacion_seguridad.py`:
  - seis tomas sintéticas con resultados calculados a mano;
  - la regla (b) etiqueta a etiqueta;
  - subconjuntos;
  - cada comprobación;
  - smoke;
  - YAML;
  - `main` sin rutas absolutas.
- `tests/test_notebook_cv.py` y `tests/test_notebook_etapa2.py`: parámetros nuevos. Las celdas f y g se prueban ejecutando `src.utils.zips` de verdad con ZIP hechos con `\`; un ZIP sin `recortes.csv` o sin una sesión para sin escribir nada.

## Tarea v4-01: modelo final de la etapa 2

**Rama:** `v4/01-modelo-final`

**Objetivo.** Entrenar el sistema final (decisión cerrada del 14 dic): EfficientNet-B0 con la configuración exacta de exp013, una sola vez, con las 14 lechugas propias (piloto, tanda1 y tanda2) en train, sin CV ni lechugas de prueba. La validación y la selección del checkpoint son las de cada pliegue de exp013: el último punto (época 15) y valid (yssp/phs) solo para vigilar. El modelo queda congelado y trazable. Se lanza en Colab como exp016-modelo-final.

**Por qué hacía falta código.** No bastaba con una config nueva. El entrenamiento normal (`ejecutar`) rechaza las filas `cv` de etapa2_v3 y elige `mejor.pt` con valid. Solo `--cv-lechuga` aceptaba `cv`, y exige pliegues con prueba.

**Config** `configs/train/etapa2_effb0_final_v3.yaml`
- Copia de `etapa2_effb0_cv_v3.yaml`: se quita la sección `validacion_cruzada` y se añade `modelo_final: {seleccion: ultimo, valid_informativa: true}`. Lo demás es idéntico (dataset etapa2_v3, 15 épocas, sobremuestreo x5, `inv_raiz`, aumentos, semilla 42, smoke).
- Solo cambian dos comentarios de `datos`, que hablaban de pliegues.

**Código**
- `src/train/etapa2/config.py`: sección opcional `modelo_final` (`ConfigModeloFinal`), validada como las demás. `SELECCIONES` pasa aquí desde `entrenar.py`. `a_diccionario()` solo la escribe si existe, así que la huella de las configs de CV, y la de exp013, no cambia.
- `src/train/etapa2/final.py` (nuevo), `ejecutar_final` sigue el camino de un pliegue de exp013 con la prueba vacía:
  1. `cv.tabla_pliegue(tabla, [], fuente)` (todas las propias a train, las públicas con su partición);
  2. `preparar_desde_tabla(cv=True)`;
  3. `entrenar_en_carpeta(seleccion, valid_por_epoca)` con los valores de `modelo_final`.
- Antes de entrenar, `ejecutar_final` se para si:
  - falta `modelo_final`;
  - sobra `validacion_cruzada`;
  - `reparto_propio` no es null;
  - el exp-id no es válido;
  - la ejecución ya existe en `runs/` o en `--copiar-a` (un modelo final no se pisa).
- Además de lo de un pliegue, escribe:
  - `modelo_final.json`:
    - sha256 y bytes de `pesos/ultimo.pt`, y el punto final;
    - `commit` y `dirty`;
    - la ruta y el sha256 del YAML, el sha256 de `config_usada.yaml` y `cv.huella_config`;
    - el sha256 de `recortes.csv` (el mismo que en exp013: `742144005a…`);
    - las lechugas y los image_id propios de train, con su número;
    - los recortes por fuente;
    - avisos de smoke, dirty o sin commit.
  - `train_recortes.csv`: `recorte_id, fuente, lechuga_id, image_id` de cada recorte de train, sin repetir el sobremuestreo.
- Con `--copiar-a DIR`, copia `runs/<id>` a `DIR/<id>` y comprueba el sha256 de cada archivo. No se reanuda: es un solo entrenamiento (cada pliegue de exp013 tardó unos 2300 s en una T4).
- `src/train/etapa2/entrenar.py`: flag `--final`. Es incompatible con `--cv-lechuga`, y `--copiar-a` vale con `--cv-lechuga` o con `--final`.
- `src/train/etapa2/cv.py`: `huellas_carpeta` es el nombre público de `_archivos`.
- No se ha tocado nada más del entrenamiento.

**Pruebas**
- `tests/config/test_configs_v3.py`: la config final difiere de la de exp013 exactamente en las claves de `validacion_cruzada` (quitadas) y en `modelo_final` (añadida). Se comprueba en el YAML crudo y en lo cargado. Además:
  - la selección es `ultimo`;
  - `valid_informativa` es la de exp013;
  - la config de exp013 no gana `modelo_final`.
- `tests/train/etapa2/test_etapa2_config.py`: sección `modelo_final` opcional, con su lectura y sus errores.
- `tests/train/etapa2/test_etapa2_final.py`: entrena de verdad con el dataset sintético y el extractor diminuto. Comprueba que:
  - todas las propias van a train;
  - los datos son los de `datos_de_pliegue` con la prueba vacía;
  - se guarda `ultimo.pt` y no `mejor.pt`, y valid se vigila;
  - el sha256 es el de los pesos reales, y commit, config, dataset y lista de train coinciden con el dataset;
  - no hay rutas absolutas;
  - los avisos de smoke y de dirty salen;
  - `--copiar-a` copia con el mismo sha256;
  - se para en todos los casos previstos;
  - `main --final` devuelve 0, y `--final` con `--cv-lechuga` da error.

**Comprobado en local (CPU).** Smoke real con etapa2_v3: funciona y el sha256 de `recortes.csv` es el de exp013. Sin smoke, el train tiene las 14 lechugas (375 recortes propios, 11980 muestras por época con el x5); valid (2835) y test (1439) son los de cada pliegue de exp013. Notebooks sin tocar: las celdas de Colab se dan aparte.

---

## Registro de experimentos

Sistema para dejar constancia de cada experimento en su nota de Obsidian sin copiar datos a mano. No es una tarea numerada de la v0: sirve para rellenar `exp001` y los experimentos siguientes.

**Qué hay**
- Comando `/registrar-experimento` (`.claude/commands/registrar-experimento.md`): el autor le da la información y Claude la lleva a la nota, pidiendo lo que falte en lugar de suponerlo.
- Script `python -m src.experimentos.registro`, con tres órdenes. Código en `src/experimentos/` (`nota.py`, `ejecuciones.py`, `privacidad.py`, `registro.py`) y pruebas en `tests/experimentos/`. No hay orden de resumen, informes ni CSV, y el script no usa git.

**Órdenes**
- `nuevo`: crea el siguiente `docs/experimentos/expNNN.md` desde `docs/plantillas/experimento.md` (sustituye `{{title}}` y `{{date:YYYY-MM-DD}}`) con los campos que se den; el resto queda vacío. Con `--config` guarda la ruta relativa del YAML y una copia literal en la sección "Configuración". Nunca sobrescribe una nota.
- `ejecucion --exp expNNN --runs CARPETA [--observacion T] [--commit C]`: lee los `*.json` de la carpeta (tiene que estar dentro del repo, p. ej. `runs/v0_owlvit`) y añade o actualiza una fila de la tabla de Resultados. **La fila se identifica por su carpeta** (columna `Carpeta`, ruta relativa): registrar otra vez la misma carpeta la actualiza, y dos carpetas son dos filas aunque coincidan en detector. No hay opciones `--detector` ni `--dispositivo`: todo se lee de los JSON. Calcula nº de imágenes, medianas entre imágenes de `timing_ms.total` y `timing_ms.detect`, lechugas detectadas, imágenes sin detección y recuento de niveles. Los JSON con formato incorrecto se avisan por su nombre.
- `campos --set clave=valor`: cambia solo esas líneas de la cabecera (`estado`, `valor`, `metrica_principal`...).

**Cabecera y tipos.** Las propiedades son las de la plantilla: `id, fecha, estado, objetivo, dataset, dataset_version, modelo, config, commit, entorno, python, torch, metrica_principal, valor, carpeta_drive, tags`, y la cabecera sigue siendo YAML válido (una prueba la lee con `yaml.safe_load`). `valor` se escribe como número (con punto decimal; `0,35` o `85%` se rechazan), `fecha` como fecha ISO, `tags` es una lista y todo lo demás es texto: un commit o una versión que parezcan un número (`1234567`, `3.13`) se entrecomillan para que no se lean como número. Lo automático va entre marcadores `<!-- registro:... -->`, solos en su línea y con una línea en blanco alrededor; lo que escribe el autor fuera de ellos no se toca.

**Privacidad.** Las notas y todo lo que imprime el script llevan solo rutas relativas a la raíz del repo, nunca rutas absolutas ni el nombre de usuario del sistema: `--config` se guarda relativa (fuera del repo es un error), la salida pasa por un saneador y un valor con una ruta absoluta o con el usuario se rechaza.

**Qué lee de cada JSON** (los escribe el pipeline desde la tarea 5): `env.detector`, `env.device`, `env.commit`, `env.dirty`, `image_size`, `rss_mb`, `model_load_ms` y `timing_ms` (`detect`, `total`, `repeticiones` y `calentamiento`). La tabla de la nota tiene 19 columnas: `Carpeta, Detector, Dispositivo, Commit, Sucio, Imágenes, Tamaño imagen, Repeticiones, Calentamiento, Mediana (ms), Mediana detección (ms), Carga modelo (ms), Memoria (MB), Lechugas, Sin detección, ACCEPT, REVIEW, NON-CONFORMING, Observación`. La memoria es el máximo entre imágenes y la carga del modelo, la mediana; el tamaño de imagen se muestra en el orden del JSON (`[ancho, alto]`).

**Avisos.** Solo se escribe lo que da el autor o lo que hay en los JSON; lo demás queda vacío (nunca a 0) y se avisa por la salida de errores, con el recuento por dato: `faltan datos en los JSON (las celdas quedan vacías): env.commit (4 de 4), ...`. Un JSON anterior a la tarea 5 (como `runs/v0_local`) no trae ninguno de esos datos: se registra lo medible y el resto queda vacío; lo correcto es volver a ejecutar el pipeline, no rellenarlo a mano. `model_load_ms: null` (detector sin modelo, como `whole`) es normal y no se avisa. Si algún JSON trae `dirty: true`, se avisa de que esa ejecución se hizo con cambios sin commitear en `src` o `configs` y no se reproduce solo con el commit. También se avisa de JSON ignorados, de campos con formato incorrecto y de detectores o commits contradictorios entre JSON.

**Commit.** El commit de la cabecera sale de `--commit` o de `env.commit` de los JSON; no se consulta git (el commit de ahora puede no ser el de la ejecución). Si no hay ninguno, queda vacío y se avisa. Nunca pisa uno ya anotado. Las columnas `Commit` y `Sucio` de la tabla salen solo del JSON.

**Límites.** `Mediana (ms)` es la mediana entre imágenes de `timing_ms.total`, y cada valor del JSON ya es la mediana de `Repeticiones` pasadas medidas tras `Calentamiento` de calentamiento. El script corre en el portátil y no lee Drive: los JSON de Colab hay que descargarlos a una carpeta dentro del repo. Los reportes se hacen desde Obsidian (`docs/experimentos.base`) o a mano.

## Nota exp001 para Obsidian

Crear `docs/experimentos/exp001.md` con la plantilla y esto:

- `estado: planificado` → `hecho` al terminar. `objetivo: validar el pipeline de la v0`. `dataset: fotos propias de prueba, sin etiquetas`. `modelo: OWL-ViT base patch32 y detector de imagen completa`.
- Apartado Resultados, una fila por ejecución:

| Detector | Dispositivo | Imágenes | Mediana (ms) | Memoria (MB) | Observación |
| --- | --- | --- | --- | --- | --- |
| whole | CPU local | | | | |
| owlvit | CPU local | | | | |
| owlvit | Colab T4 | | | | |

Rellenar solo con datos medidos. Si algo no se ejecuta, se deja vacío.

## Orden de trabajo y cierre

1. Tarea 0, luego 1 y 2 (se pueden hacer en cualquier orden), luego 3, 4, 5 y 6.
2. Tras cada tarea: revisar el diff, pasar pytest y ruff, hacer commit en la rama y fusionar en `main` (`git switch main`, `git merge v0/<tarea>`, `git push`).
3. Al terminar la prueba de la v0: completar `exp001`, actualizar el Estado del TFG, anotar el uso de IA en `docs/uso-ia.md` y ejecutar `git tag v0` y `git push --tags`.

## Fuera del alcance de la v0

Datos propios, entrenamiento, métricas de calidad, validación de la tabla de salida global, elección del modelo final y licencia del repositorio.
