"""Características simples de imagen, calculadas sin red neuronal."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def brillo_limon(ruta: Path) -> float:
    """Brillo medio (0-255) de los píxeles del limón; el fondo negro se descarta."""
    rgb = np.asarray(Image.open(ruta).convert("RGB").resize((132, 132)), dtype=float)
    luminancia = rgb @ [0.2126, 0.7152, 0.0722]
    return float(luminancia[rgb.max(axis=2) > 40].mean())