"""Comparación emparejada de orientación. El ajuste no recibe los planos de referencia."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluar_planos import (
    VIEWS,
    ZindLayout,
    prepare_zind_sample,
    read_image,
    zind_truth,
    zind_depth,
    fit_room,
    compare,
    vertical_direction,
    NYU_K,
)
from decorador_ar.depth import estimate_depth, focal_correction
from decorador_ar.photo import Segmenter
from decorador_ar.manhattan import align_room, horizontal_axes
from decorador_ar.photo_room import draw_room
from decorador_ar.image_io import image_id, write_image


def same_image(path, identifier):
    with np.load(path) as data:
        return "image" in data and str(data["image"]) == identifier


def predictions(image, name, cache):
    path = cache / (name + ".npz")
    identifier = image_id(image)
    if not path.exists() or not same_image(path, identifier):
        if not hasattr(predictions, "segmenter"):
            predictions.segmenter = Segmenter()
        masks = predictions.segmenter.predict(image, supports=True)
        np.savez(
            path,
            support=masks["support"],
            floor=masks["floor"][0],
            wall=masks["wall"][0],
            depth=estimate_depth(image),
            image=identifier,
        )
    with np.load(path) as data:
        return data["floor"], data["wall"], data["depth"]


def zind():
    prepare_zind_sample(ROOT, views=VIEWS)
    layout = ZindLayout(ROOT)
    for *_, name in VIEWS:
        im = read_image(ROOT / "data/processed/zind-rectified" / name)
        k, walls, up, height = zind_truth(layout, name)
        _, hit = zind_depth(k, walls, up, im.shape[:2])
        yield name, im, k, walls, up, height, hit


def nyu(count):
    import h5py

    with h5py.File(ROOT / "data/raw/nyu_depth_v2_labeled.mat") as data:

        def label(ref):
            return "".join(chr(int(v)) for v in data[ref][:].ravel())

        names = [label(ref) for ref in data["names"][:].ravel()]
        floor_id, wall_id = names.index("floor") + 1, names.index("wall") + 1
        scenes = [label(ref) for ref in data["scenes"][:].ravel()]
        used = {scenes[i] for i in np.linspace(0, len(scenes) - 1, 60).astype(int)}
        taken = 0
        for idx in np.random.default_rng(42).permutation(len(scenes)):
            if scenes[idx] in used:
                continue
            labels = data["labels"][idx].T
            floor, wall = labels == floor_id, labels == wall_id
            if min(floor.sum(), wall.sum()) < 0.05 * floor.size:
                continue
            depth = data["depths"][idx].T
            try:
                ref = fit_room(depth, NYU_K, floor, wall)
            except ValueError:
                continue
            im = np.ascontiguousarray(
                data["images"][idx].transpose(2, 1, 0)[:, :, ::-1]
            )
            hit = np.full(labels.shape, -1, int)
            from decorador_ar.planes import pixel_rays

            y, x = np.nonzero(wall)
            points = pixel_rays(np.column_stack([x, y]), NYU_K) * depth[y, x, None]
            residual = np.array([abs(points @ w.normal + w.offset) for w in ref.walls])
            hit[y, x] = np.where(
                residual.min(axis=0) < 0.05, residual.argmin(axis=0), -1
            )
            walls = [(w.normal, w.offset / ref.camera_height) for w in ref.walls]
            used.add(scenes[idx])
            print("NYU", idx, scenes[idx], flush=True)
            yield f"nyu_{idx:04d}.jpg", im, NYU_K, walls, ref.up, ref.camera_height, hit
            taken += 1
            if taken >= count:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["zind", "nyu"])
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    cache = ROOT / "data/processed/vision"
    out = ROOT / "results" / ("vision-" + args.dataset)
    for folder in (cache, out):
        folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, im, k, walls, up, height, hit in (
        zind() if args.dataset == "zind" else nyu(args.count)
    ):
        row = {"foto": name}
        rows.append(row)
        floor, wall, depth = predictions(im, name, cache)
        depth = depth * focal_correction(k, depth.shape)
        if args.dataset == "nyu":
            write_image(cache / (Path(name).stem + ".png"), im)
        crop = 16 if args.dataset == "nyu" else 0
        area = im[crop : len(im) - crop, crop : im.shape[1] - crop]
        kk = k.copy()
        kk[:2, 2] -= crop
        try:
            base = fit_room(depth, k, floor, wall, up=vertical_direction(area, kk))
        except ValueError as exc:
            row["fallo"] = str(exc)
            continue
        axes = horizontal_axes(area, kk, base.up)
        improved = align_room(base, axes, k, depth)
        row["ejes"] = axes is not None
        for mode, room in [("base", base), ("ejes", improved)]:
            refs = []
            for w in room.walls:
                idx = hit[w.pixels[:, 1], w.pixels[:, 0]]
                idx = idx[idx >= 0]
                if len(idx) >= 20:
                    refs.append((w, walls[np.bincount(idx).argmax()][:2]))
            if refs:
                stats = compare(room, up, height, refs)
                row["angulo_" + mode] = stats["pared_angulo_deg"]
                row["distancia_" + mode] = stats["pared_distancia_pct"]
                row["paredes_comparadas"] = len(refs)
            else:
                row["fallo"] = "Sin solapamiento suficiente con referencia"
            write_image(
                out / (Path(name).stem + "_" + mode + ".jpg"), draw_room(im, room, k)
            )
        print(row, flush=True)
    with (out / "comparacion.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)
    valid = [r for r in rows if "angulo_ejes" in r]
    lines = [f"{len(valid)}/{len(rows)} vistas comparables"]
    if valid:
        for metric in ["angulo", "distancia"]:
            a, b = np.array(
                [[r[metric + "_" + mode] for r in valid] for mode in ("base", "ejes")]
            )
            lines.append(
                f"{metric}: mediana {np.median(a):.2f} -> {np.median(b):.2f}, media {a.mean():.2f} -> {b.mean():.2f}, mejoran {(b < a - 1e-6).sum()}, empeoran {(b > a + 1e-6).sum()}"
            )
    print(*lines, sep="\n")
    (out / "resumen.txt").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
