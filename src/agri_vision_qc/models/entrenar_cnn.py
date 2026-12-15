"""Entrena una ResNet-18 preentrenada que detecta podredumbre por imagen (decisión 002).

Ejecutar desde la carpeta raíz del proyecto, en el ASUS (GPU):

    uv run python -m agri_vision_qc.models.entrenar_cnn

Prueba rápida (1 época con 64 imágenes) para comprobar que todo funciona:

    uv run python -m agri_vision_qc.models.entrenar_cnn --prueba

Cada época se registra en MLflow. Al final se recupera la época con mejor
AUC-ROC sin el lote G y sus métricas se registran con los mismos nombres que
las del modelo de control, para compararlos directamente.
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import tempfile
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from agri_vision_qc.data.dataset import LimonesDataset
from agri_vision_qc.data.labels import DATASET_DIR, cargar_imagenes
from agri_vision_qc.data.split import SALIDA as SPLIT_CSV
from agri_vision_qc.device import get_device
from agri_vision_qc.evaluation import evaluar, metricas_por_lote

EXPERIMENTO = "podredumbre"
# La época se elige por la métrica que no se deja engañar por el atajo del lote G
METRICA_SELECCION = "epoca_val_sin_G_auc_roc"
WEIGHT_DECAY = 1e-4


def crear_modelo() -> nn.Module:
    """ResNet-18 preentrenada en ImageNet con la última capa cambiada a una sola salida."""
    modelo = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    modelo.fc = nn.Linear(modelo.fc.in_features, 1)  # 1 salida: el "logit" de podredumbre
    return modelo


def entrenar_epoca(modelo, cargador, criterio, optimizador, escalador, device, amp) -> float:
    """Una pasada por train: predecir, medir el error y ajustar los pesos. Devuelve la pérdida media."""
    modelo.train()
    total = 0.0
    for x, y in cargador:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizador.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = modelo(x).squeeze(1)
        perdida = criterio(logits.float(), y)
        if not torch.isfinite(perdida):
            raise RuntimeError("La pérdida es NaN o infinita. Repite con: --sin-amp --batch 16")
        escalador.scale(perdida).backward()
        escalador.step(optimizador)
        escalador.update()
        total += perdida.item() * len(y)
    return total / (len(cargador) * cargador.batch_size)


@torch.no_grad()
def predecir(modelo, cargador, criterio, device, amp) -> tuple[np.ndarray, float]:
    """Probabilidad de podredumbre de cada imagen y pérdida media, sin ajustar pesos."""
    modelo.eval()
    probs, total = [], 0.0
    for x, y in cargador:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = modelo(x).squeeze(1).float()
        total += criterio(logits, y).item() * len(y)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs), total / len(cargador.dataset)


def referencia_control() -> dict[str, float] | None:
    """Métricas del último run del modelo de control, para compararlas con la red."""
    runs = mlflow.search_runs(experiment_names=[EXPERIMENTO],
                              filter_string="tags.tipo = 'control'",
                              order_by=["start_time DESC"], max_results=1)
    if runs.empty:
        return None
    fila = runs.iloc[0]
    return {c.removeprefix("metrics."): fila[c] for c in runs.columns if c.startswith("metrics.")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--split", type=Path, default=SPLIT_CSV)
    parser.add_argument("--tam", type=int, default=384, help="lado de la imagen en píxeles")
    parser.add_argument("--batch", type=int, default=32, help="imágenes por lote")
    parser.add_argument("--epocas", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4, help="tasa de aprendizaje")
    parser.add_argument("--workers", type=int, default=4, help="procesos que cargan imágenes")
    parser.add_argument("--semilla", type=int, default=0)
    parser.add_argument("--sin-amp", action="store_true", help="desactiva la precisión mixta")
    parser.add_argument("--prueba", action="store_true",
                        help="1 época con 64 imágenes, para comprobar que todo funciona")
    args = parser.parse_args()

    random.seed(args.semilla)
    np.random.seed(args.semilla)
    torch.manual_seed(args.semilla)
    device = get_device()
    amp = device.type == "cuda" and not args.sin_amp  # precisión mixta: solo en GPU NVIDIA
    torch.backends.cudnn.benchmark = True  # elige los algoritmos más rápidos para esta GPU

    # 1. Datos: el split por limón y una fila por imagen
    images = cargar_imagenes(args.dataset)
    split = pd.read_csv(args.split)
    images = images.merge(split[["limon", "split"]], on="limon", validate="many_to_one")
    train = images[images["split"] == "train"]
    val = images[images["split"] == "val"].copy()  # el test no se toca hasta el final
    if args.prueba:
        train, val = train.sample(64, random_state=0), val.sample(64, random_state=0)
        args.epocas = 1

    def cargador(df: pd.DataFrame, entrenamiento: bool) -> DataLoader:
        return DataLoader(
            LimonesDataset(df, args.dataset, args.tam, entrenamiento),
            batch_size=args.batch, shuffle=entrenamiento, drop_last=entrenamiento,
            num_workers=args.workers, pin_memory=device.type == "cuda",
            persistent_workers=args.workers > 0,
        )

    cargador_train, cargador_val = cargador(train, True), cargador(val, False)

    # 2. Modelo, función de pérdida y optimizador
    modelo = crear_modelo().to(device)
    # pos_weight: cada foto con podredumbre pesa tanto como ~3 sin ella (están en minoría)
    pos_weight = (~train["podredumbre"]).sum() / train["podredumbre"].sum()
    criterio = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    planificador = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=args.epocas)
    escalador = torch.amp.GradScaler("cuda", enabled=amp)

    # 3. Entrenar registrando cada época en MLflow
    experimento = EXPERIMENTO + ("-pruebas" if args.prueba else "")
    mlflow.set_experiment(experimento)
    print(f"Dispositivo: {device} | precisión mixta: {amp} | "
          f"train {len(train)} fotos, val {len(val)} fotos | experimento '{experimento}'\n")

    with mlflow.start_run(run_name=f"resnet18_{args.tam}px") as run:
        mlflow.set_tag("tipo", "red")
        mlflow.log_params({
            "modelo": "resnet18_imagenet",
            "tam": args.tam,
            "batch": args.batch,
            "epocas": args.epocas,
            "lr": args.lr,
            "optimizador": "AdamW",
            "weight_decay": WEIGHT_DECAY,
            "planificador": "coseno",
            "pos_weight": round(float(pos_weight), 3),
            "aumento": "volteos+rotacion+brillo/contraste",
            "amp": amp,
            "dispositivo": device.type,
            "semilla": args.semilla,
            "fotos_train": len(train),
            "fotos_val": len(val),
            "metrica_seleccion": METRICA_SELECCION,
        })

        mejor, mejor_epoca, mejor_estado = -math.inf, 0, None
        for epoca in range(1, args.epocas + 1):
            inicio = time.time()
            perdida_train = entrenar_epoca(modelo, cargador_train, criterio, optimizador,
                                           escalador, device, amp)
            val["prob"], perdida_val = predecir(modelo, cargador_val, criterio, device, amp)
            planificador.step()

            metricas = {"train_loss": perdida_train, "val_loss": perdida_val,
                        "segundos_epoca": time.time() - inicio, **evaluar(val, prefijo="epoca_val")}
            mlflow.log_metrics(metricas, step=epoca)

            marca = ""
            if metricas[METRICA_SELECCION] > mejor:
                mejor, mejor_epoca = metricas[METRICA_SELECCION], epoca
                mejor_estado = copy.deepcopy(modelo.state_dict())
                marca = "  <- mejor"
            print(f"Época {epoca:>2}/{args.epocas}  train_loss {perdida_train:.3f}  "
                  f"val_loss {perdida_val:.3f}  AUC val {metricas['epoca_val_auc_roc']:.3f}  "
                  f"AUC val sin G {metricas['epoca_val_sin_G_auc_roc']:.3f}  "
                  f"({metricas['segundos_epoca']:.0f} s){marca}")

        # 4. Recuperar la mejor época, evaluarla y guardar sus resultados
        modelo.load_state_dict(mejor_estado)
        val["prob"], _ = predecir(modelo, cargador_val, criterio, device, amp)
        resultados = evaluar(val)
        por_lote = metricas_por_lote(val)
        mlflow.log_metrics(resultados | {"mejor_epoca": mejor_epoca})
        mlflow.log_artifact(str(args.split))
        mlflow.log_text(por_lote.round(3).to_string(), "metricas_por_lote.txt")
        mlflow.log_text(val[["nombre", "limon", "lote", "podredumbre", "prob"]]
                        .to_csv(index=False), "predicciones_val.csv")
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "modelo.pt"
            torch.save(mejor_estado, ruta)
            mlflow.log_artifact(str(ruta))  # pesos de la mejor época

    # 5. Resumen y comparación con el modelo de control
    control = referencia_control()
    print(f"\nRun registrado: {run.info.run_id} | mejor época: {mejor_epoca}\n")
    print(f"{'métrica':<20}{'red val':>9}{'red sin G':>11}"
          + (f"{'control val':>13}{'control sin G':>15}" if control else ""))
    for nombre in ["auc_roc", "average_precision", "f1", "recall", "precision", "balanced_accuracy"]:
        linea = f"{nombre:<20}{resultados[f'val_{nombre}']:>9.3f}{resultados[f'val_sin_G_{nombre}']:>11.3f}"
        if control:
            linea += f"{control[f'val_{nombre}']:>13.3f}{control[f'val_sin_G_{nombre}']:>15.3f}"
        print(linea)
    print("\nPor lote (val):")
    print(por_lote.round(2).to_string())


if __name__ == "__main__":
    main()