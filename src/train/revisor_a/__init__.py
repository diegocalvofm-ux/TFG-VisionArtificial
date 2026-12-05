"""Revisor A (v3-01): extractor preentrenado congelado + clasificador simple por grupo.

- ``config.py``: el YAML (``configs/train/revisor_a.yaml``) y sus errores.
- ``cache.py``: los vectores de los recortes guardados en disco, con la huella de recortes.csv.
- ``extraer.py``: calcula esos vectores una vez (timm y torch).
- ``clasificador.py``: estandarización y regresión logística (o kNN) por grupo (scikit-learn).
- ``cv.py``: la validación cruzada por lechuga de la v2-04 con este clasificador.
"""
