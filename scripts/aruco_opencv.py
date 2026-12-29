"""Calibración y detección sobre dos muestras independientes de OpenCV."""

from pathlib import Path
import sys
from urllib.request import urlopen

import cv2 as cv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from decorador_ar.calibration import calibrate
from decorador_ar.image_io import read_image, write_image

SOURCE = "https://raw.githubusercontent.com/opencv/opencv/4.x/"


def sample(path, dest):
    if not dest.exists():
        with urlopen(SOURCE + path, timeout=30) as response:
            dest.write_bytes(response.read())
    return dest


def main():
    data = ROOT / "data/raw/opencv-real"
    folder = data / "calibracion"
    folder.mkdir(parents=True, exist_ok=True)
    out = ROOT / "results/aruco-opencv"
    out.mkdir(parents=True, exist_ok=True)
    for i in [*range(1, 10), 11, 12, 13, 14]:
        name = f"left{i:02d}.jpg"
        sample("samples/data/" + name, folder / name)
    camera, rms, count = calibrate(folder, 9, 6, 1.0)
    camera.save(out / "solo_tablero_opencv.npz", rms)
    photo = sample(
        "doc/tutorials/objdetect/aruco_detection/images/singlemarkersoriginal.jpg",
        data / "markers.jpg",
    )
    image = read_image(photo)
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_6X6_250)
    corners, ids, _ = cv.aruco.ArucoDetector(dictionary).detectMarkers(image)
    if ids is None:
        raise ValueError("No se detectaron marcadores.")
    cv.aruco.drawDetectedMarkers(image, corners, ids)
    write_image(out / "detecciones.png", image)
    report = (
        f"Tablero 9 x 6, {count}/13 vistas de 640 x 480, RMS {rms:.4f} px.\n"
        f"Foto independiente, DICT_6X6_250, IDs {sorted(ids.ravel().tolist())}.\n"
        "No se transfiere la calibración a otras cámaras ni se infieren metros."
    )
    (out / "resumen.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
