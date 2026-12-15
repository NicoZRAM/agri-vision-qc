"""División train/val/test por limón, estratificada por lote y podredumbre (decisión 002).

Ejecutar desde la carpeta raíz del proyecto:

    uv run python -m agri_vision_qc.data.split

Cada limón va entero a un único split, así que ninguna foto de un mismo limón
aparece en dos splits. Como los limones tienen entre 1 y 65 fotos, se prueban
muchas semillas y se elige la que deja las proporciones de fotos y de
podredumbre más cerca de lo ideal. El resultado se guarda en
configs/split_limones.csv y se versiona en Git.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import pandas as pd

from agri_vision_qc.data.labels import DATASET_DIR, cargar_imagenes

FRACCIONES = {"train": 0.6, "val": 0.2, "test": 0.2}
SALIDA = Path("configs/split_limones.csv")


def tabla_limones(images: pd.DataFrame) -> pd.DataFrame:
    """Una fila por limón: lote, si tiene podredumbre en alguna foto, nº de fotos y estrato."""
    limones = images.groupby("limon").agg(
        lote=("lote", "first"),
        podredumbre=("podredumbre", "any"),
        fotos=("id", "size"),
    ).reset_index()
    limones["estrato"] = limones["lote"] + "_" + limones["podredumbre"].map({True: "P", False: "N"})
    return limones


def repartir(limones: pd.DataFrame, semilla: int) -> dict[str, str]:
    """Asigna cada limón a un split respetando las proporciones dentro de cada estrato."""
    rng = random.Random(semilla)
    asignacion: dict[str, str] = {}
    for _, grupo in limones.groupby("estrato", sort=True):
        ids = sorted(grupo["limon"])
        rng.shuffle(ids)
        n = len(ids)
        ideal = {s: n * f for s, f in FRACCIONES.items()}
        cupo = {s: math.floor(x) for s, x in ideal.items()}
        # Los limones que sobran van a los splits con mayor parte decimal (empates al azar)
        orden = sorted(FRACCIONES, key=lambda s: (cupo[s] - ideal[s], rng.random()))
        for s in orden[: n - sum(cupo.values())]:
            cupo[s] += 1
        inicio = 0
        for s in FRACCIONES:
            for limon in ids[inicio : inicio + cupo[s]]:
                asignacion[limon] = s
            inicio += cupo[s]
    return asignacion


def resumen_por_split(images: pd.DataFrame, asignacion: dict[str, str]) -> pd.DataFrame:
    """Fotos, proporción de fotos y proporción de fotos con podredumbre de cada split."""
    split = images["limon"].map(asignacion).rename("split")
    resumen = images.groupby(split).agg(
        limones=("limon", "nunique"),
        fotos=("id", "size"),
        podredumbre=("podredumbre", "mean"),
    ).reindex(list(FRACCIONES))
    resumen["prop_fotos"] = resumen["fotos"] / len(images)
    return resumen


def desviacion(images: pd.DataFrame, asignacion: dict[str, str]) -> float:
    """Cuánto se aleja el reparto de lo ideal (0 = perfecto), medido a nivel de imagen."""
    resumen = resumen_por_split(images, asignacion)
    tasa_global = images["podredumbre"].mean()
    return sum(
        abs(resumen.loc[s, "prop_fotos"] - f) + abs(resumen.loc[s, "podredumbre"] - tasa_global)
        for s, f in FRACCIONES.items()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--salida", type=Path, default=SALIDA)
    parser.add_argument("--semillas", type=int, default=1000,
                        help="cuántas semillas probar (por defecto: 1000)")
    args = parser.parse_args()

    images = cargar_imagenes(args.dataset)
    limones = tabla_limones(images)

    # 1. Probar semillas y quedarse con la de menor desviación
    mejor = min(range(args.semillas), key=lambda s: desviacion(images, repartir(limones, s)))
    asignacion = repartir(limones, mejor)
    limones["split"] = limones["limon"].map(asignacion)

    # 2. Comprobaciones: todos los limones asignados y ambas clases en cada split
    assert limones["split"].notna().all(), "hay limones sin split"
    for s, grupo in limones.groupby("split"):
        assert grupo["podredumbre"].nunique() == 2, f"el split {s} no tiene las dos clases"

    # 3. Guardar
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    limones.sort_values("limon")[["limon", "lote", "podredumbre", "fotos", "split"]].to_csv(
        args.salida, index=False
    )

    # 4. Resumen
    print(f"Semilla elegida: {mejor} de {args.semillas} (desviación {desviacion(images, asignacion):.3f})")
    print(f"Guardado en: {args.salida}\n")
    print("Limones por estrato (lote_P = con podredumbre, lote_N = sin ella):")
    print(pd.crosstab(limones["estrato"], limones["split"], margins=True, margins_name="total")
          [[*FRACCIONES, "total"]].to_string())
    print(f"\nPor split (podredumbre global: {images['podredumbre'].mean():.1%} de las fotos):")
    resumen = resumen_por_split(images, asignacion)
    print(resumen.to_string(formatters={"podredumbre": "{:.1%}".format, "prop_fotos": "{:.1%}".format}))


if __name__ == "__main__":
    main()