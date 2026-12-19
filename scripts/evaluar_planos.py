"""Evalúa los planos estimados a partir de una sola foto contra una referencia.

    python scripts/evaluar_planos.py zind           # contorno anotado de ZInD (20 vistas)
    python scripts/evaluar_planos.py nyu --count 60  # profundidad Kinect de NYU Depth V2
    python scripts/evaluar_planos.py own             # fotos de data/own (solo cualitativo)

Escribe results/planos-<dataset>/ con un CSV, un resumen y una figura por foto.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decorador_ar.depth import estimate_depth, focal_correction, score_depth  # noqa: E402
from decorador_ar.image_io import read_image, write_image  # noqa: E402
from decorador_ar.panorama import (EXTRA_VIEWS, FURNITURE_VIEWS, SUPPORT_VIEWS,  # noqa: E402
                                   ZIND_VIEWS, ZindLayout, prepare_zind_sample)
from decorador_ar.photo import Segmenter  # noqa: E402
from decorador_ar.photo_room import draw_room, load_photo  # noqa: E402
from decorador_ar.planes import fit_room, pixel_rays, vertical_direction  # noqa: E402

VIEWS = (*ZIND_VIEWS, *FURNITURE_VIEWS, *SUPPORT_VIEWS, *EXTRA_VIEWS)
VARIANTS = ("base", "focal", "fuga", "focal+fuga")
# Official Kinect RGB intrinsics of NYU Depth V2.
NYU_K = np.array([[518.8579, 0, 325.5824], [0, 519.4696, 253.7362], [0, 0, 1]])


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def zind_truth(layout, name):
    """Ground-truth walls (normal, offset) in camera heights, camera up and camera height in m."""
    k = layout.intrinsics(name)
    walls = []
    for wall, _ in layout.planes(name):
        right, down, origin = np.linalg.solve(k, wall.to_image).T
        normal = np.cross(right, down)
        normal /= np.linalg.norm(normal)
        offset = -normal @ origin
        if offset < 0:
            normal, offset = -normal, -offset
        walls.append((normal, float(offset), right / np.linalg.norm(right), origin,
                      wall.width, wall.height))
    up = -np.linalg.solve(k, layout.planes(name)[0][0].to_image[:, 1])
    data = json.loads((ROOT / "data/raw/zind-sample/zind_data.json").read_text(encoding="utf-8"))
    pano = layout.panoramas[f"panos/{layout.views[name][0]}"]
    metres = (data["scale_meters_per_coordinate"][f"floor_{pano['floor_number']:02d}"]
              * pano["floor_plan_transformation"]["scale"])
    return k, walls, up / np.linalg.norm(up), float(metres)


def zind_depth(k, walls, up, shape):
    """Depth of the annotated room shell (floor at distance 1) and the wall hit per pixel."""
    y, x = np.indices(shape)
    rays = pixel_rays(np.column_stack((x.ravel(), y.ravel())), k)
    with np.errstate(divide="ignore", invalid="ignore"):
        floor = -1 / (rays @ up)
        best = np.where(floor > 0, floor, np.inf)
        hit = np.full(len(rays), -1)
        for index, (normal, offset, right, origin, width, height) in enumerate(walls):
            t = -offset / (rays @ normal)
            points = rays * t[:, None]
            along = (points - origin) @ right
            level = points @ up + 1
            inside = (t > 0) & (t < best) & (along >= 0) & (along <= width) & (level <= height)
            best = np.where(inside, t, best)
            hit = np.where(inside, index, hit)
    best[~np.isfinite(best)] = 0
    return best.reshape(shape), hit.reshape(shape)


def estimates(image, depth, k, floor, wall, *, frame=0):
    """Every variant of the estimate, from the same depth and masks."""
    for variant in VARIANTS:
        scaled = depth * focal_correction(k, depth.shape) if "focal" in variant else depth
        try:
            up = None
            if "fuga" in variant:
                # A painted frame around the photo would look like perfectly vertical lines.
                inside = image[frame:image.shape[0] - frame, frame:image.shape[1] - frame]
                shifted = k - np.array([[0, 0, frame], [0, 0, frame], [0, 0, 0]])
                up = vertical_direction(inside, shifted)
            room = fit_room(scaled, k, floor, wall, up=up)
        except ValueError as error:
            yield variant, scaled, None, str(error)
        else:
            yield variant, scaled, room, None


def compare(room, up, height, walls):
    """Errors of a room. ``walls`` pairs each found wall with its (normal, offset) reference,
    the offset measured in reference camera heights so that the global scale cancels out."""
    row = {"suelo_angulo_deg": angle(room.up, up),
           "altura_camara_ref_m": height, "altura_camara_est_m": room.camera_height,
           "error_altura_pct": 100 * abs(room.camera_height / height - 1),
           "paredes": len(room.walls)}
    if walls:
        row.update(
            pared_angulo_deg=float(np.median([angle(w.normal, n) for w, (n, _) in walls])),
            pared_distancia_pct=float(np.median(
                [100 * abs(w.offset / room.camera_height / o - 1) for w, (_, o) in walls])),
            pared_inclinacion_deg=float(np.median([w.tilt_deg for w, _ in walls])))
    return row


def zind_rows(segmenter, out, count):
    prepare_zind_sample(ROOT, views=VIEWS)
    layout = ZindLayout(ROOT)
    for *_, name in VIEWS[:count]:
        image = read_image(ROOT / "data/processed/zind-rectified" / name)
        k, walls, up, metres = zind_truth(layout, name)
        masks = segmenter.predict(image)
        depth = estimate_depth(image)
        truth, hit = zind_depth(k, walls, up, depth.shape)
        shell = (masks["floor"][0] | masks["wall"][0]) & (truth > 0)
        reference = np.where(shell, truth * metres, 0)
        for variant, scaled, room, error in estimates(image, depth, k, masks["floor"][0],
                                                      masks["wall"][0]):
            row = {"foto": name, "variante": variant}
            scores = score_depth(reference, scaled, .1, 50)
            aligned = scaled * np.median(reference[shell] / scaled[shell])
            row.update(abs_rel=scores["abs_rel"], mae_m=scores["mae_m"],
                       abs_rel_escalado=score_depth(reference, aligned, .1, 50)["abs_rel"])
            if room is None:
                yield {**row, "fallo": error}, None
                continue
            pairs = []
            for wall in room.walls:
                found = hit[wall.pixels[:, 1], wall.pixels[:, 0]]
                found = found[found >= 0]
                if len(found):
                    pairs.append((wall, walls[np.bincount(found).argmax()][:2]))
            row.update(compare(room, up, metres, pairs))
            yield row, draw_room(image, room, k) if variant == VARIANTS[-1] else None


def nyu_rows(segmenter, out, count):
    import h5py

    path = ROOT / "data/raw/nyu_depth_v2_labeled.mat"
    if not path.is_file():
        raise SystemExit(f"Falta {path}. Descarga: ver data/README.md.")
    with h5py.File(path) as data:
        total = data["images"].shape[0]
        for index in np.linspace(0, total - 1, count).astype(int):
            name = f"nyu_{index:04d}"
            image = np.ascontiguousarray(data["images"][index].transpose(2, 1, 0)[:, :, ::-1])
            truth = np.ascontiguousarray(data["depths"][index].T)
            # The labelled frames carry a white border without valid data.
            border = np.zeros(truth.shape, bool)
            border[8:-8, 8:-8] = True
            truth = np.where(border, truth, 0)
            masks = segmenter.predict(image)
            floor, wall = (masks[s][0] & border for s in ("floor", "wall"))
            depth = estimate_depth(image)
            try:
                # Same masks and same RANSAC on the measured depth: only the depth changes.
                reference = fit_room(truth, NYU_K, floor, wall)
            except ValueError as error:
                print(f"{name}: sin referencia ({error})")
                continue
            for variant, scaled, room, error in estimates(image, depth, NYU_K, floor, wall,
                                                       frame=16):
                scores = score_depth(truth, scaled, .1, 10)
                aligned = scaled * np.median(truth[truth > 0] / scaled[truth > 0])
                row = {"foto": name, "variante": variant, "abs_rel": scores["abs_rel"],
                       "mae_m": scores["mae_m"],
                       "abs_rel_escalado": score_depth(truth, aligned, .1, 10)["abs_rel"]}
                if room is None:
                    yield {**row, "fallo": error}, None
                    continue
                pairs = []
                for found in room.walls:
                    pixels = set(map(tuple, found.pixels))
                    shared = [len(pixels & set(map(tuple, o.pixels))) for o in reference.walls]
                    if max(shared) >= 20:
                        other = reference.walls[int(np.argmax(shared))]
                        pairs.append((found, (other.normal, other.offset / reference.camera_height)))
                row.update(compare(room, reference.up, reference.camera_height, pairs))
                yield row, draw_room(image, room, NYU_K) if variant == VARIANTS[-1] else None


def own_rows(segmenter, out, count):
    for path in sorted((ROOT / "data/own").glob("*.jpg"))[:count]:
        image, camera = load_photo(path)
        masks = segmenter.predict(image)
        for variant, _, room, error in estimates(image, estimate_depth(image), camera.matrix,
                                                 masks["floor"][0], masks["wall"][0]):
            row = {"foto": path.name, "variante": variant}
            if room is None:
                yield {**row, "fallo": error}, None
                continue
            row.update(altura_camara_est_m=room.camera_height, paredes=len(room.walls),
                       pared_inclinacion_deg=float(np.median([w.tilt_deg for w in room.walls])))
            yield row, draw_room(image, room, camera.matrix) if variant == VARIANTS[-1] else None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=("zind", "nyu", "own"))
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    out = ROOT / "results" / f"planos-{args.dataset}"
    out.mkdir(parents=True, exist_ok=True)
    source = {"zind": zind_rows, "nyu": nyu_rows, "own": own_rows}[args.dataset]
    count = args.count or {"zind": len(VIEWS), "nyu": 60, "own": 100}[args.dataset]
    rows = []
    for row, figure in source(Segmenter(), out, count):
        rows.append(row)
        if figure is not None:
            print(row["foto"], flush=True)
            write_image(out / f"{Path(row['foto']).stem}.jpg", figure)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out / "planos.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for variant in VARIANTS:
        group = [row for row in rows if row["variante"] == variant]
        summary[variant] = {"fotos": len(group), "fallos": sum("fallo" in row for row in group)}
        for key in fields:
            values = [row[key] for row in group if isinstance(row.get(key), float)]
            if values:
                summary[variant][key] = round(float(np.median(values)), 4)
    (out / "resumen.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Resultados en", out)


if __name__ == "__main__":
    main()
