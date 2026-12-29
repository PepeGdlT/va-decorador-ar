"""Descarga y prepara los interiores de Pexels para el editor."""

from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from decorador_ar.gallery import PHOTOS, prepare_photo
from decorador_ar.image_io import read_image
from decorador_ar.photo import Segmenter


def has_scale(path):
    """Caches made before the real products lack the camera height in metres."""
    with np.load(path) as data:
        return "camera_height" in data


def main():
    raw = ROOT / "data/raw/interiores"
    cache = ROOT / "data/processed/interiores"
    for folder in (raw, cache):
        folder.mkdir(exist_ok=True, parents=True)
    segmenter = None
    for name, pid in PHOTOS.items():
        source = raw / f"{pid}.jpg"
        target = cache / f"{pid}.npz"
        try:
            if not source.exists():
                with urlopen(
                    f"https://images.pexels.com/photos/{pid}/pexels-photo-{pid}.jpeg?w=1600&h=1200&fit=max",
                    timeout=30,
                ) as r:
                    source.write_bytes(r.read())
            if not target.exists() or not has_scale(target):
                segmenter = segmenter or Segmenter()
                prepare_photo(read_image(source), segmenter, target)
            print(name, pid, flush=True)
        except (ValueError, OSError) as exc:
            print(name, exc, flush=True)


if __name__ == "__main__":
    main()
