"""Lectura del dataset de limones: una fila por imagen con su limón y su etiqueta.

Recoge en el paquete lo aprendido en el análisis exploratorio
(notebooks/01_eda_limones.ipynb) para que el resto del código lo reutilice.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATASET_DIR = Path("data/raw/lemon-dataset")

# Campos del nombre de archivo, p. ej. 0003_B_H_45_G (ver el notebook, sección 2)
CAMPOS = ["numero", "lote", "orientacion", "angulo", "posicion"]

# Categorías que cuentan como podredumbre (decisión 002)
PODREDUMBRE = {"mould", "gangrene"}


def cargar_imagenes(dataset_dir: Path = DATASET_DIR) -> pd.DataFrame:
    """Devuelve una fila por imagen con los campos del nombre, el limón y la etiqueta."""
    ann_path = dataset_dir / "annotations" / "instances_default.json"
    coco = json.loads(ann_path.read_text(encoding="utf-8"))

    categorias = {c["id"]: c["name"] for c in coco["categories"]}
    con_podredumbre = {
        a["image_id"] for a in coco["annotations"] if categorias[a["category_id"]] in PODREDUMBRE
    }

    images = pd.DataFrame(coco["images"])[["id", "file_name"]]
    images["nombre"] = images["file_name"].map(lambda f: Path(f).stem)

    campos = images["nombre"].str.split("_", expand=True)
    if campos.shape[1] != len(CAMPOS):
        raise ValueError(f"Se esperaban {len(CAMPOS)} campos en los nombres y hay {campos.shape[1]}")
    campos.columns = CAMPOS

    images = images.join(campos)
    images["angulo"] = images["angulo"].astype(int)
    images["limon"] = images["lote"] + "_" + images["numero"]  # un limón = lote + número
    images["podredumbre"] = images["id"].isin(con_podredumbre)
    return images