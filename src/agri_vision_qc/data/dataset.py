"""Dataset de PyTorch para el clasificador de podredumbre por imagen (decisión 002)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

# Media y desviación de ImageNet: la red preentrenada espera imágenes normalizadas así
MEDIA = [0.485, 0.456, 0.406]
DESVIACION = [0.229, 0.224, 0.225]


def transformaciones(tam: int, entrenamiento: bool) -> v2.Compose:
    """Redimensiona y normaliza; en entrenamiento añade aumento de datos."""
    pasos = [v2.ToImage(), v2.Resize((tam, tam), antialias=True)]
    if entrenamiento:
        pasos += [
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            # El limón puede aparecer girado de cualquier forma; el relleno es negro, como el fondo
            v2.RandomRotation(180, interpolation=v2.InterpolationMode.BILINEAR),
            # Variar brillo y contraste para que la luz no sirva de pista (atajo del lote G)
            v2.ColorJitter(brightness=0.3, contrast=0.2),
        ]
    pasos += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEDIA, DESVIACION)]
    return v2.Compose(pasos)


class LimonesDataset(Dataset):
    """Devuelve (imagen, etiqueta) por cada fila: 1.0 con podredumbre, 0.0 sin ella."""

    def __init__(self, images: pd.DataFrame, dataset_dir: Path, tam: int, entrenamiento: bool):
        self.rutas = [dataset_dir / f for f in images["file_name"]]
        self.etiquetas = images["podredumbre"].astype("float32").tolist()
        self.tam = tam
        self.transform = transformaciones(tam, entrenamiento)

    def __len__(self) -> int:
        return len(self.rutas)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = Image.open(self.rutas[i])
        img.draft("RGB", (self.tam, self.tam))  # decodifica el JPEG ya reducido: mucho más rápido
        x = self.transform(img.convert("RGB"))
        return x, torch.tensor(self.etiquetas[i])