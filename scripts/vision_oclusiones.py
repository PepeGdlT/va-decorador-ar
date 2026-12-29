"""Buscamos ejemplos de solapamiento para inspección, sin consultar el sensor."""

import csv
from pathlib import Path
import sys
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from decorador_ar.composition import Composition
from decorador_ar.render import draw_furniture_depth
from decorador_ar.photo_room import load_nyu_scenes
from decorador_ar.raised_surfaces import occlusion_depth
from decorador_ar.image_io import write_image


def example(scene):
    composition = Composition(scene)
    mask = scene.masks["floor"][0]
    depth = occlusion_depth(scene)
    best = None
    for y in range(260, 451, 24):
        for x in range(60, 581, 36):
            if not mask[y, x]:
                continue
            try:
                pending = composition.prepare("floor", "estanteria", (x, y), scale=0.85)
            except ValueError:
                continue
            if not np.any(
                (depth[max(0, y - 240) : y, x - 100 if x >= 100 else 0 : x + 100] > 0)
                & (
                    depth[max(0, y - 240) : y, x - 100 if x >= 100 else 0 : x + 100]
                    < pending[1].pose.translation[2, 0]
                )
            ):
                continue
            composition.occluders = None
            before = composition.render(pending, lighting=False)
            composition.occluders = depth
            after = composition.render(pending, lighting=False)
            area = np.count_nonzero(np.any(before != scene.image, axis=2))
            hidden = np.count_nonzero(np.any(after != before, axis=2))
            if (
                area
                and 0.05 < hidden / area < 0.60
                and (best is None or hidden > best[0])
            ):
                best = hidden, x, y, before, after
    return best


def labelled_objects(scene):
    """Previous version: trust the segmentation, without comparing depth and planes."""
    occlusion_depth(scene)  # computes scene.depth_units if missing
    structure = scene.masks["floor"][0].astype(bool) | scene.masks["wall"][0].astype(bool)
    return np.where(structure, 0, scene.depth_units).astype(np.float32)


def score(scene, measured, height_m, *, previous=False):
    """Fixed grid, independent of preview selection. Reference only after placement.

    The shelf is sized in camera heights, so the sensor depth is divided by the measured
    height ``height_m``. The error of our own scale is evaluated apart (validar_escala.py).
    """
    composition = Composition(scene)
    depth = labelled_objects(scene) if previous else occlusion_depth(scene)
    height, width = depth.shape
    counts = dict(placements=0, valid=0, tp=0, fp=0, fn=0)
    for y in (np.arange(260, 451, 48) * height / 480).astype(int):
        for x in (np.arange(60, 581, 72) * width / 640).astype(int):
            if not scene.masks["floor"][0][y, x]:
                continue
            try:
                _, layer = composition.prepare(
                    "floor", "estanteria", (x, y), scale=0.85
                )
            except ValueError:
                continue
            counts["placements"] += 1
            buf = np.zeros(depth.shape, np.float32)
            draw_furniture_depth(
                scene.image.copy(),
                layer.parts,
                layer.pose,
                layer.camera,
                inverse_depth=buf,
            )
            valid = (measured > 0.1) & (measured < 10) & (buf > 0)
            # Ignore points within 5% of the virtual surface.
            ratio = measured * buf / height_m
            valid &= np.abs(ratio - 1) > 0.05
            ref = ratio < 1
            pred = (depth > 0) & (depth * buf <= 1)
            counts["valid"] += np.count_nonzero(valid)
            counts["tp"] += np.count_nonzero(valid & ref & pred)
            counts["fp"] += np.count_nonzero(valid & ~ref & pred)
            counts["fn"] += np.count_nonzero(valid & ref & ~pred)
    return counts


def summary(rows):
    totals = {
        key: int(sum(r[key] for r in rows))
        for key in ("placements", "valid", "tp", "fp", "fn")
    }
    report = f"{totals['placements']} colocaciones en {sum(r['placements'] > 0 for r in rows)}/{len(rows)} escenas, {totals['valid']} píxeles evaluados"
    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    if tp + fp and tp + fn:
        report += f"\nPrecisión al ocultar {tp / (tp + fp):.2%}. Cobertura de píxeles ocultos {tp / (tp + fn):.2%}."
    if totals["valid"]:
        report += f"\nError sin / con oclusión: {(totals['tp'] + totals['fn']) / totals['valid']:.3%} / {(totals['fp'] + totals['fn']) / totals['valid']:.3%}"
    return report


def main():
    import h5py
    from scripts.vision_paredes import nyu

    out = ROOT / "results/vision-oclusiones"
    out.mkdir(exist_ok=True, parents=True)
    scenes = load_nyu_scenes(ROOT)
    if not scenes:
        raise SystemExit("Ejecuta antes scripts/vision_paredes.py nyu")
    heights = {Path(name).stem: height for name, *_, height, _ in nyu(len(scenes))}
    rows = []
    baseline = []
    with h5py.File(ROOT / "data/raw/nyu_depth_v2_labeled.mat") as data:
        for name, scene in scenes.items():
            measured = data["rawDepths"][int(name.split("_")[1])].T
            rows.append(dict(foto=name, **score(scene, measured, heights[name])))
            baseline.append(dict(foto=name, **score(scene, measured, heights[name], previous=True)))
    with (out / "metricas.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = ""
    for label, selected in [("Desarrollo", slice(0, 16)), ("Reserva", slice(16, None))]:
        if not rows[selected]:
            continue
        for variant, items in [("anterior", baseline), ("actual", rows)]:
            report += f"{label} · {variant}\n" + summary(items[selected]) + "\n"
    print(report, flush=True)
    (out / "resumen.txt").write_text(report, encoding="utf8")
    for name, scene in scenes.items():
        result = example(scene)
        if result is None:
            continue
        hidden, x, y, before, after = result
        print(name, x, y, hidden, flush=True)
        write_image(
            out / f"{name}_{x}_{y}.jpg",
            cv.resize(
                np.hstack([scene.image, before, after]),
                (1320, 330),
                interpolation=cv.INTER_AREA,
            ),
        )


if __name__ == "__main__":
    main()
