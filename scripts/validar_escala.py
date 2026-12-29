"""Error de tamaño de los productos: altura de cámara estimada frente a la de referencia.

Un producto se dibuja con (altura real / altura estimada) veces su tamaño correcto.
"""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from decorador_ar.photo_room import load_nyu_scenes  # noqa: E402
from vision_paredes import nyu  # noqa: E402


def main():
    rows = []
    with (ROOT / "results/planos-zind/planos.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["variante"] == "focal+fuga":
                rows.append(("ZInD", row["foto"], float(row["altura_camara_ref_m"]),
                             float(row["altura_camara_est_m"])))
    scenes = load_nyu_scenes(ROOT, align_walls=True)
    for name, _, _, _, _, reference, _ in nyu(len(scenes)):
        if Path(name).stem in scenes:
            rows.append(("NYU", name, reference, scenes[Path(name).stem].camera_height_m))
    output = ROOT / "results/muebles-reales"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "escala.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["conjunto", "foto", "altura_ref_m", "altura_est_m", "factor_tamano"])
        writer.writerows([*row, row[2] / row[3]] for row in rows)
    for group in ("ZInD", "NYU"):
        factor = np.array([ref / est for g, _, ref, est in rows if g == group])
        error = 100 * abs(factor - 1)
        print(f"{group}: {len(error)} fotos. Error de tamaño mediano {np.median(error):.1f} %, "
              f"percentil 90 {np.percentile(error, 90):.1f} %, sesgo mediano {100 * (np.median(factor) - 1):+.1f} %, "
              f"sofá de 204 cm: ±{2.04 * np.median(error):.0f} cm")


if __name__ == "__main__":
    main()
