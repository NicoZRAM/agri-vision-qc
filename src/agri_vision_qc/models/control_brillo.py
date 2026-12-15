"""Modelo de control: predice la podredumbre solo con el brillo del limón (decisión 002).

Ejecutar desde la carpeta raíz del proyecto:

    uv run python -m agri_vision_qc.models.control_brillo

Si un modelo que solo ve el brillo ya acierta mucho, la red neuronal podría
"hacer trampa" con la iluminación del lote G. Su resultado es la referencia
mínima que la red tendrá que superar, sobre todo sin el lote G.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dibuja en memoria, sin abrir ventanas

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from agri_vision_qc.data.features import brillo_limon
from agri_vision_qc.data.labels import DATASET_DIR, cargar_imagenes
from agri_vision_qc.data.split import SALIDA as SPLIT_CSV
from agri_vision_qc.evaluation import evaluar, metricas_por_lote

EXPERIMENTO = "podredumbre"


def grafico_brillo(train: pd.DataFrame, frontera: float) -> plt.Figure:
    """Histograma del brillo en train, por clase, con la frontera del modelo."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for valor, nombre, color in [(False, "sin podredumbre", "#257de0"),
                                 (True, "con podredumbre", "#f47230")]:
        ax.hist(train.loc[train["podredumbre"] == valor, "brillo"], bins=40,
                histtype="step", linewidth=2, color=color, label=nombre)
    ax.axvline(frontera, color="#666666", linestyle="--", linewidth=1,
               label=f"frontera del modelo ({frontera:.0f})")
    ax.set_xlabel("brillo medio del limón (0-255)")
    ax.set_ylabel("fotos de train")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--split", type=Path, default=SPLIT_CSV)
    args = parser.parse_args()

    # 1. Datos: una fila por imagen, con su split y su brillo
    images = cargar_imagenes(args.dataset)
    split = pd.read_csv(args.split)
    images = images.merge(split[["limon", "split"]], on="limon", validate="many_to_one")
    images["brillo"] = [brillo_limon(args.dataset / f)
                        for f in tqdm(images["file_name"], desc="Brillo")]

    train = images[images["split"] == "train"]
    val = images[images["split"] == "val"].copy()  # el test no se toca hasta el final

    # 2. Entrenar con train y predecir val
    modelo = LogisticRegression(class_weight="balanced")
    modelo.fit(train[["brillo"]], train["podredumbre"])
    val["prob"] = modelo.predict_proba(val[["brillo"]])[:, 1]
    frontera = -modelo.intercept_[0] / modelo.coef_[0, 0]  # brillo con probabilidad 0,5

    # 3. Evaluar
    resultados = evaluar(val)
    por_lote = metricas_por_lote(val)

    # 4. Registrar el experimento en MLflow
    mlflow.set_experiment(EXPERIMENTO)
    with mlflow.start_run(run_name="control_brillo") as run:
        mlflow.set_tag("tipo", "control")
        mlflow.log_params({
            "modelo": "regresion_logistica",
            "caracteristicas": "brillo",
            "class_weight": "balanced",
            "fotos_train": len(train),
            "fotos_val": len(val),
        })
        mlflow.log_metrics(resultados | {"frontera_brillo": frontera})
        mlflow.log_artifact(str(args.split))  # el split exacto usado
        mlflow.log_text(por_lote.round(3).to_string(), "metricas_por_lote.txt")
        mlflow.log_text(val[["nombre", "limon", "lote", "podredumbre", "brillo", "prob"]]
                        .to_csv(index=False), "predicciones_val.csv")
        mlflow.log_figure(grafico_brillo(train, frontera), "brillo_train.png")

    # 5. Resumen
    print(f"\nRun registrado: {run.info.run_id} (experimento '{EXPERIMENTO}')")
    print(f"Frontera: el modelo predice podredumbre por debajo de un brillo de {frontera:.1f}\n")
    print(f"{'métrica':<20}{'val':>8}{'val sin G':>12}")
    for nombre in ["auc_roc", "average_precision", "f1", "recall", "precision", "balanced_accuracy"]:
        print(f"{nombre:<20}{resultados[f'val_{nombre}']:>8.3f}{resultados[f'val_sin_G_{nombre}']:>12.3f}")
    print("\nPor lote (val):")
    print(por_lote.round(2).to_string())


if __name__ == "__main__":
    main()