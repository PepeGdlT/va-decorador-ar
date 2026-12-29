"""Descarga y prepara los interiores de Pexels para el editor.

    python scripts/preparar_galeria.py
    python scripts/preparar_galeria.py --contornos

La segunda orden guarda además la profundidad y la focal de Depth Pro. La profundidad recorta mejor
los objetos situados delante de un mueble y la focal corrige la geometría de la habitación. Tarda en torno a un minuto por foto y ocupa unos 9 GB de RAM.
"""

from pathlib import Path
import sys
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from decorador_ar.gallery import PHOTOS, add_openings, photo_camera, prepare_photo, refit_photo
from decorador_ar.image_io import read_image
from decorador_ar.photo import Segmenter


def has_scale(path):
    """Caches made before the real products lack the camera height in metres."""
    with np.load(path) as data:
        return "camera_height" in data


def has_focal(path):
    with np.load(path) as data:
        return "focal" in data


def sharp_depth(pairs):
    """Depth Pro map of every (photo, output) pair that is still missing."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    from scripts.comparar_profundidad import MODELS

    _, model_id, revision = MODELS["pro"]
    processor = model = None
    for source, target in pairs:
        if not source.exists() or (target.exists() and has_focal(target)):
            continue
        if model is None:
            processor = AutoImageProcessor.from_pretrained(model_id, revision=revision, use_fast=True)
            model = AutoModelForDepthEstimation.from_pretrained(
                model_id, revision=revision, dtype=torch.float32).eval()
        image = read_image(source)
        inputs = processor(images=Image.fromarray(image[:, :, ::-1]), return_tensors="pt")
        with torch.inference_mode():
            result = processor.post_process_depth_estimation(
                model(**inputs), target_sizes=[image.shape[:2]])[0]
        np.savez_compressed(target, depth=result["predicted_depth"].squeeze().numpy().astype(np.float16),
                            focal=float(result["focal_length"]) / max(image.shape[:2]))
        print(target.name, flush=True)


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
                url = (f"https://images.pexels.com/photos/{pid}/pexels-photo-{pid}.jpeg"
                       "?w=1600&h=1200&fit=max")
                # Pexels rejects the default urllib identifier.
                request = Request(url, headers={"User-Agent": "decorador-ar/1.0"})
                with urlopen(request, timeout=30) as r:
                    source.write_bytes(r.read())
            if not target.exists() or not has_scale(target):
                segmenter = segmenter or Segmenter()
                prepare_photo(read_image(source), segmenter, target)
            with np.load(target) as data:
                complete = "openings" in data
            if not complete:
                segmenter = segmenter or Segmenter()
                add_openings(read_image(source), segmenter, target)
            print(name, pid, flush=True)
        except (ValueError, OSError) as exc:
            print(name, exc, flush=True)


if __name__ == "__main__":
    main()
    if "--contornos" in sys.argv[1:]:
        sharp_depth((ROOT / f"data/raw/interiores/{pid}.jpg",
                     ROOT / f"data/processed/interiores/{pid}.pro.npz") for pid in PHOTOS.values())
        for name, pid in PHOTOS.items():
            source, target = ROOT / f"data/raw/interiores/{pid}.jpg", ROOT / f"data/processed/interiores/{pid}.npz"
            if not source.exists() or not target.exists():
                continue
            image = read_image(source)
            with np.load(target.with_suffix(".pro.npz")) as data:
                k = photo_camera(image, float(data["focal"]))
            try:
                refit_photo(image, target, k)
                print(name, f"focal {k[0, 0] / max(image.shape[:2]):.3f}", flush=True)
            except ValueError as exc:
                print(name, exc, flush=True)
