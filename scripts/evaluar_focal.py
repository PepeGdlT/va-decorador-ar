"""Compara la focal medida en la foto con la de cámaras conocidas.

    python scripts/evaluar_focal.py

Usa las vistas de vision_paredes.py, los mapas de comparar_profundidad.py y los espacios de
evaluar_viviendas.py. Escribe results/focal/focal.csv y un resumen con las medianas.
"""
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from decorador_ar.focal import DEFAULT_RATIO, estimate_camera  # noqa: E402
from decorador_ar.image_io import read_image  # noqa: E402

FIELDS = ("conjunto", "foto", "real", "supuesta", "lineas", "depth_pro", "combinada", "centro_pct")


def cases():
    from scripts.comparar_profundidad import photos

    for name, image, k in photos():
        found = ROOT / "data/processed/profundidad/pro" / f"{name}.npz"
        with np.load(found) as data:
            learned = float(data["focal"]) / max(image.shape[:2])
        yield "NYU" if name.startswith("nyu_") else "ZInD", name, image, np.asarray(k), learned
    for path in sorted((ROOT / "data/raw/arkitscenes").glob("*.npz")):
        with np.load(path) as data:
            k = data["k"]
        yield "ARKitScenes", path.stem, read_image(path.with_suffix(".png")), k, None


def measure(case):
    cv.setNumThreads(1)
    group, name, image, k, learned = case
    height = image.shape[0]
    real = k[0, 0] / max(image.shape[:2])
    centre = (k[1, 2] - (height - 1) / 2) / height
    lines, shift = estimate_camera(image)
    joint = None
    if learned is not None:
        joint, shift = estimate_camera(image, learned)
    row = [group, name, real] + [None if value is None else 100 * abs(value / real - 1)
                                 for value in (DEFAULT_RATIO, lines, learned, joint)]
    return dict(zip(FIELDS, row + [100 * abs(shift - centre)]))


def main():
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(measure, cases()))
    output = ROOT / "results/focal"
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "focal.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print("Error de la focal en %, mediana y número de fotos medidas")
    for group in ("ZInD", "NYU", "ARKitScenes"):
        text = []
        for field in FIELDS[3:]:
            values = [row[field] for row in rows if row["conjunto"] == group and row[field] is not None]
            if values:
                text.append(f"{field} {np.median(values):.1f} (p90 {np.quantile(values, .9):.1f}, n={len(values)})")
        print(group, " | ".join(text))


if __name__ == "__main__":
    main()
