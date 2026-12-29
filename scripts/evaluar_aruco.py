"""Comparación emparejada de escala en fotos reales. Ver docs/ARUCO_REAL.md."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decorador_ar.calibration import calibrate
from decorador_ar.depth import estimate_depth, focal_correction
from decorador_ar.image_io import write_image
from decorador_ar.marker import MarkerDetector
from decorador_ar.photo import Segmenter
from decorador_ar.photo_room import draw_room, load_photo
from decorador_ar.planes import fit_room, marker_scale, vertical_direction


def positive(text):
    number = float(text.strip().replace(",", "."))
    if not 0 < number < np.inf:
        raise ValueError(f"Medida no válida: {text}")
    return number


def wall_near_marker(room, corners):
    """Asociación local, sin consultar la cinta ni la pose métrica del marcador."""
    center = corners.mean(axis=0)
    radius = max(60.0, np.linalg.norm(corners[0] - corners[2]))
    counts = [
        np.sum(np.linalg.norm(w.pixels - center, axis=1) < radius) for w in room.walls
    ]
    return room.walls[np.argmax(counts)] if max(counts) >= 10 else None


def evaluate(image, camera, masks, depth, side, row, out):
    k = camera.matrix
    up = vertical_direction(image, k)
    row["vertical_fuga"] = up is not None
    corners = MarkerDetector(0).detect(image)
    for mode in ("sin", "con"):
        try:
            factor = 1.0
            if mode == "con":
                factor, _ = marker_scale(image, depth, camera, side)
                row["factor"] = factor
            room = fit_room(
                depth * factor, k, masks["floor"][0], masks["wall"][0], up=up
            )
            row[f"altura_{mode}_cm"] = room.camera_height * 100
            overlay = draw_room(image, room, k)
            if corners is not None:
                cv.polylines(overlay, [np.int32(corners)], True, (0, 0, 255), 2)
                wall = wall_near_marker(room, corners)
                if wall is not None:
                    row[f"pared_{mode}_cm"] = wall.offset * 100
                    x, y = wall.pixels.T
                    overlay[y, x] = (255, 255, 255)
                else:
                    row[f"aviso_{mode}"] = "Sin pared identificable junto al marcador"
            write_image(out / f"{Path(row['foto']).stem}_{mode}.jpg", overlay)
        except (ValueError, cv.error) as error:
            row[f"fallo_{mode}"] = str(error)


def summarize(rows):
    lines = [f"Fotos procesadas: {len(rows)}"]
    for key in ("altura", "pared"):
        pairs = []
        for row in rows:
            ref = row.get(f"{key}_real_cm")
            if ref and all(f"{key}_{mode}_cm" in row for mode in ("sin", "con")):
                errors = []
                for mode in ("sin", "con"):
                    error = abs(row[f"{key}_{mode}_cm"] - ref)
                    row[f"error_{key}_{mode}_cm"] = error
                    errors.append(error)
                pairs.append(errors)
        lines.append(f"{key}: {len(pairs)}/{len(rows)} pares con referencia")
        if pairs:
            errors = np.asarray(pairs)
            ma, mb = errors.mean(axis=0)
            improved = int((errors[:, 1] < errors[:, 0]).sum())
            lines.append(
                f"Media del error absoluto sin / con ArUco: {ma:.2f} / {mb:.2f} cm"
            )
            lines.append(f"Mejora en {improved}/{len(pairs)} pares")
            a, b = np.median(pairs, axis=0)
            lines.append(
                f"Mediana del error absoluto sin / con ArUco: {a:.2f} / {b:.2f} cm"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "data/own")
    parser.add_argument("--lado-mm", type=positive, default=170.0)
    parser.add_argument("--casilla-mm", type=positive, default=24.0)
    args = parser.parse_args()
    folder = args.datos
    photos = sorted(
        p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg")
    )
    if not photos:
        parser.error(f"Faltan las fotos de la habitación en {folder}")
    with (folder / "medidas.csv").open(encoding="utf-8-sig", newline="") as stream:
        refs = {r["foto"].lower(): r for r in csv.DictReader(stream, delimiter=";")}
    out = ROOT / "results" / datetime.now().strftime("aruco-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print("Buscando el tablero en las fotos de calibración...", flush=True)
    camera, rms, views = calibrate(folder / "calibracion", 9, 6, args.casilla_mm / 1000)
    camera.save(out / "camara.npz", rms)
    setup = (
        f"Calibración: {views} vistas, RMS {rms:.3f} px, resolución {camera.size}. "
        f"Casilla {args.casilla_mm} mm. ArUco 0 de {args.lado_mm} mm."
    )
    print(setup, flush=True)
    model = Segmenter()
    rows = []
    for path in photos:
        row = {"foto": path.name}
        rows.append(row)
        ref = refs.get(path.name.lower(), {})
        try:
            for key in ("altura", "pared"):
                field = f"{key}_real_cm"
                if ref.get(field):
                    row[field] = positive(ref[field])
            image, cam = load_photo(path, out / "camara.npz")
            depth = estimate_depth(image) * focal_correction(cam.matrix, image.shape)
            evaluate(
                image, cam, model.predict(image), depth, args.lado_mm / 1000, row, out
            )
        except (ValueError, cv.error) as error:
            row["fallo"] = str(error)
        print(row, flush=True)
    summary = setup + "\n" + summarize(rows)
    with (out / "comparacion.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            delimiter=";",
        )
        writer.writeheader()
        writer.writerows(rows)
    (out / "resumen.txt").write_text(summary, encoding="utf-8")
    print(summary, "\nResultados en", out)


if __name__ == "__main__":
    main()
