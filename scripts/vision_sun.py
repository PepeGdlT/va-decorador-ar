"""Pasillo SUN RGB-D de Open3D. Compara la forma del mapa sin asumir una focal."""

from pathlib import Path
import sys
from urllib.request import urlopen
from zipfile import ZipFile

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from decorador_ar.depth import estimate_depth
from decorador_ar.image_io import decode_image, write_image

URL = "https://github.com/isl-org/open3d_downloads/releases/download/20220201-data/SampleSUNRGBDImage.zip"


def main():
    archive = ROOT / "data/raw/SampleSUNRGBDImage.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        with urlopen(URL, timeout=60) as response:
            archive.write_bytes(response.read())
    with ZipFile(archive) as z:
        image = decode_image(z.read("SUN_color.jpg"), "SUN")
        raw = decode_image(z.read("SUN_depth.png"), "depth", cv.IMREAD_UNCHANGED)
    truth = ((raw >> 3) | (raw << 13)).astype(np.float32) / 1000
    predicted = estimate_depth(image)
    valid = (truth > 0.1) & (truth < 10) & np.isfinite(predicted) & (predicted > 0)
    scale = np.median(truth[valid] / predicted[valid])
    predicted *= scale
    error = np.mean(np.abs(predicted[valid] - truth[valid]) / truth[valid])

    def heat(depth):
        return cv.applyColorMap(
            np.uint8(255 * np.clip(depth / 7, 0, 1)), cv.COLORMAP_TURBO
        )

    measured = heat(truth)
    measured[~valid] = 0
    out = ROOT / "results/vision-sun"
    out.mkdir(exist_ok=True, parents=True)
    write_image(
        out / "pasillo.jpg",
        cv.resize(
            np.hstack((image, heat(predicted), measured)),
            (1200, 300),
            interpolation=cv.INTER_AREA,
        ),
    )
    report = f"SUN RGB-D, 1 foto. Fracción válida {valid.mean():.3f}. AbsRel tras alinear por mediana {error:.4f}."
    (out / "resumen.txt").write_text(report, encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
