"""Mide planos, escala y paredes en espacios de viviendas reales de ARKitScenes.

    python scripts/preparar_arkit.py        # descarga una foto por espacio
    python scripts/evaluar_viviendas.py
    python scripts/evaluar_viviendas.py --contornos   # antes, para incluir Depth Pro (1 min por foto)

Con estas fotos solo se ha elegido el margen de las oclusiones, usando una de cada dos. La referencia es la profundidad del
escáner láser y la vertical del teléfono. El estimador solo recibe la foto y su focal.
"""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from decorador_ar.depth import focal_correction  # noqa: E402
from decorador_ar.image_io import read_image, write_image  # noqa: E402
from decorador_ar.manhattan import align_room, horizontal_axes  # noqa: E402
from decorador_ar.photo_room import draw_room  # noqa: E402
from decorador_ar.notebook_workflow import Scene  # noqa: E402
from decorador_ar.planes import (anchors, fit_room, pixel_rays, room_planes,  # noqa: E402
                                 vertical_direction)
from scripts.evaluar_planos import compare  # noqa: E402
from scripts.preparar_galeria import sharp_depth  # noqa: E402
from scripts.vision_oclusiones import scores, summary, variants  # noqa: E402
from scripts.vision_paredes import predictions  # noqa: E402

DATA = ROOT / "data/raw/arkitscenes"
CACHE = ROOT / "data/processed/viviendas"
OUT = ROOT / "results/viviendas"


def homes():
    """Photograph, camera and laser reference of every space."""
    for path in sorted(DATA.glob("*.npz")):
        with np.load(path) as data:
            yield path.stem, read_image(path.with_suffix(".png")), dict(data)


def reference_walls(truth):
    """Laser walls as (normal, offset in camera heights) and the wall seen by each pixel."""
    depth, k = truth["depth"], truth["k"]
    room = fit_room(depth, k, truth["floor"], truth["wall"], up=truth["up"])
    hit = np.full(depth.shape, -1, int)
    y, x = np.nonzero(truth["wall"])
    points = pixel_rays(np.column_stack((x, y)), k) * depth[y, x, None]
    residual = np.array([abs(points @ w.normal + w.offset) for w in room.walls])
    hit[y, x] = np.where(residual.min(axis=0) < .05, residual.argmin(axis=0), -1)
    return [(w.normal, w.offset / room.camera_height) for w in room.walls], hit


def home_scene(name, image, k, room):
    """Editor scene built only from the photograph."""
    floor, wall, raw = predictions(image, name, CACHE)
    depth = raw * focal_correction(k, raw.shape)
    masks = {"floor": (floor, None), "wall": (wall, None)}
    return Scene(image, masks, room_planes(room, k), *anchors(room, wall, floor), .4, k,
                 depth_units=np.float32(depth / room.camera_height),
                 camera_height_m=room.camera_height)


def evaluate(name, image, truth):
    k, laser = truth["k"], truth["depth"]
    row = {"foto": name}
    floor, wall, raw = predictions(image, name, CACHE)
    depth = raw * focal_correction(k, raw.shape)
    valid = (laser > .1) & (laser < 10)
    ratio = depth[valid] / laser[valid]
    row["abs_rel"] = float(np.mean(abs(ratio - 1)))
    row["abs_rel_forma"] = float(np.mean(abs(ratio / np.median(ratio) - 1)))
    try:
        room = fit_room(depth, k, floor, wall, up=vertical_direction(image, k))
    except ValueError as error:
        row["fallo"] = str(error)
        return row, None
    aligned = align_room(room, horizontal_axes(image, k, room.up), k, depth)
    try:
        walls, hit = reference_walls(truth)
    except ValueError:
        walls, hit = [], None
    for mode, candidate in (("antes", room), ("ejes", aligned)):
        pairs = []
        for found in candidate.walls if walls else ():
            index = hit[found.pixels[:, 1], found.pixels[:, 0]]
            index = index[index >= 0]
            if len(index) >= 20:
                pairs.append((found, walls[np.bincount(index).argmax()]))
        scores = compare(candidate, truth["up"], float(truth["height"]), pairs)
        row["suelo_deg"] = scores["suelo_angulo_deg"]
        row["altura_ref_m"], row["altura_est_m"] = float(truth["height"]), candidate.camera_height
        row["tamano_pct"] = 100 * abs(float(truth["height"]) / candidate.camera_height - 1)
        if pairs:
            row[f"pared_deg_{mode}"] = scores["pared_angulo_deg"]
            row[f"pared_pct_{mode}"] = scores["pared_distancia_pct"]
    return row, aligned


def main():
    for folder in (CACHE, OUT):
        folder.mkdir(parents=True, exist_ok=True)
    if "--contornos" in sys.argv[1:]:
        paths = sorted(DATA.glob("*.npz"))
        return sharp_depth((path.with_suffix(".png"), CACHE / f"{path.stem}.pro.npz")
                           for path in paths[1::2] + paths[::2])
    rows, hidden = [], {}
    for name, image, truth in homes():
        row, room = evaluate(name, image, truth)
        rows.append(row)
        if room is not None:
            write_image(OUT / f"{name}.jpg", draw_room(image, room, truth["k"]))
            scene = home_scene(name, image, truth["k"], room)
            path = CACHE / f"{name}.pro.npz"
            sharp = np.load(path)["depth"].astype(np.float32) if path.exists() else None
            for variant, counts in scores(scene, truth["depth"], float(truth["height"]),
                                          variants(scene, sharp)).items():
                hidden.setdefault(variant, []).append((len(rows) - 1, counts))
    if not rows:
        raise SystemExit("Ejecuta antes scripts/preparar_arkit.py")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / "comparacion.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    fitted = [row for row in rows if "fallo" not in row]
    lines = [f"{len(rows)} espacios, {len(fitted)} con suelo y paredes estimados"]
    for metric in ("abs_rel", "abs_rel_forma", "suelo_deg", "tamano_pct", "pared_deg_antes",
                   "pared_deg_ejes", "pared_pct_antes", "pared_pct_ejes"):
        values = [row[metric] for row in rows if metric in row]
        lines.append(f"{metric:16} n {len(values):3}  mediana {np.median(values):7.3f}  "
                     f"media {np.mean(values):7.3f}  P90 {np.percentile(values, 90):7.3f}")
    factor = np.array([row["altura_ref_m"] / row["altura_est_m"] for row in fitted])
    lines.append(f"sesgo mediano del tamaño {100 * (np.median(factor) - 1):+.1f} %")
    both = [row for row in fitted if "pared_deg_ejes" in row]
    change = np.array([row["pared_deg_ejes"] - row["pared_deg_antes"] for row in both])
    lines.append(f"paredes: mejoran {(change < -1e-6).sum()}, igual {(abs(change) <= 1e-6).sum()}, "
                 f"empeoran {(change > 1e-6).sum()}")
    for parity, part in enumerate(("desarrollo", "reserva")):
        for title, counts in hidden.items():
            chosen = [row for index, row in counts if index % 2 == parity]
            if chosen:
                lines.append(f"Oclusiones en {part}, {title}\n{summary(chosen)}")
    (OUT / "resumen.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
