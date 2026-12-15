"""Métricas del clasificador de podredumbre (decisión 002).

Todas las funciones reciben un DataFrame con una fila por imagen y las
columnas `lote`, `podredumbre` (etiqueta real) y `prob` (probabilidad que da
el modelo). Así sirven igual para el modelo de control y para la red.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

UMBRAL = 0.5  # probabilidad a partir de la cual se predice "con podredumbre"


def metricas(df: pd.DataFrame, umbral: float = UMBRAL) -> dict[str, float]:
    """Métricas globales de un conjunto de imágenes."""
    y, prob = df["podredumbre"], df["prob"]
    pred = prob >= umbral
    return {
        "auc_roc": roc_auc_score(y, prob),
        "average_precision": average_precision_score(y, prob),
        "f1": f1_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
    }


def evaluar(df: pd.DataFrame, prefijo: str = "val") -> dict[str, float]:
    """Métricas con todas las imágenes y sin el lote G, para detectar el atajo de la luz."""
    resultado = {f"{prefijo}_{k}": v for k, v in metricas(df).items()}
    sin_g = df[df["lote"] != "G"]
    resultado |= {f"{prefijo}_sin_G_{k}": v for k, v in metricas(sin_g).items()}
    return resultado


def metricas_por_lote(df: pd.DataFrame, umbral: float = UMBRAL) -> pd.DataFrame:
    """Por lote: cuántas fotos se predicen con podredumbre frente a las que la tienen."""
    filas = []
    for lote, g in df.groupby("lote"):
        pred = g["prob"] >= umbral
        real = g["podredumbre"]
        filas.append({
            "lote": lote,
            "fotos": len(g),
            "podredumbre_real": real.mean(),
            "podredumbre_predicha": pred.mean(),
            # De las fotos con podredumbre, cuántas detecta
            "sensibilidad": pred[real].mean() if real.any() else float("nan"),
            # De las fotos sin podredumbre, cuántas deja pasar como buenas
            "especificidad": (~pred[~real]).mean() if (~real).any() else float("nan"),
        })
    return pd.DataFrame(filas).set_index("lote")