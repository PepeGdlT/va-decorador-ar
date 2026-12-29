"""Compara modelos de profundidad métrica con las mismas fotos, máscaras y cámara.

    python scripts/comparar_profundidad.py predecir small   # repetir con base, zoe y pro
    python scripts/comparar_profundidad.py evaluar
    python scripts/comparar_profundidad.py oclusiones small  # recortes de muebles en NYU
    python scripts/comparar_profundidad.py figura

Antes hay que ejecutar scripts/vision_paredes.py zind y nyu --count 32, que guardan las
máscaras de SegFormer. Cada modelo usa su propio proceso para liberar memoria al acabar.
Los pesos se descargan de Hugging Face (0,1, 0,4, 1,4 y 1,9 GB). El resultado queda en
results/profundidad.
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from decorador_ar.depth import DEPTH_MODEL, DEPTH_REVISION, focal_correction  # noqa: E402
from decorador_ar.image_io import image_id, read_image  # noqa: E402
from decorador_ar.manhattan import align_room, horizontal_axes  # noqa: E402
from decorador_ar.planes import fit_room, vertical_direction  # noqa: E402
from scripts.evaluar_planos import NYU_K, angle, compare, zind_depth  # noqa: E402
from scripts.vision_paredes import same_image  # noqa: E402

CACHE = ROOT / "data/processed/profundidad"
OUT = ROOT / "results/profundidad"
MODELS = {
    "small": ("Depth Anything V2 Small", DEPTH_MODEL, DEPTH_REVISION),
    "base": ("Depth Anything V2 Base",
             "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
             "c6d9784685727bfc6d0a7b5452ce94afaee1e7f5"),
    "zoe": ("ZoeDepth NYU", "Intel/zoedepth-nyu", "52ae69caf7896c927909b3ceab4249c235e16dc1"),
    "pro": ("Depth Pro", "apple/DepthPro-hf", "de816c8ce7168afcb231f96d501d72b869d0beda"),
}
# ZoeDepth se ajustó con la cámara de NYU: focal de unos 518,86 px con 480 px de alto.
ZOE_FOCAL_PER_SHORT_SIDE = 518.86 / 480
# Partición oficial (splits.mat) de las 32 escenas. ZoeDepth entrenó con las demás.
NYU_TEST = {116, 350, 431, 473, 557, 578, 761, 777, 802, 964, 975, 1002, 1011, 1107, 1163,
            1248, 1294, 1441}


def photos():
    """Same photographs that vision_paredes.py segmented, without any reference."""
    for path in sorted((ROOT / "data/processed/vision").glob("*.npz")):
        name = path.stem
        if name.startswith("nyu_"):
            yield name, read_image(path.parent / (Path(name).stem + ".png")), NYU_K
        else:
            from decorador_ar.panorama import ZindLayout
            photos.layout = getattr(photos, "layout", None) or ZindLayout(ROOT)
            yield (name, read_image(ROOT / "data/processed/zind-rectified" / name),
                   photos.layout.intrinsics(name))


def predict(key, limit=None, resume=False):
    import psutil
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    title, model_id, revision = MODELS[key]
    fast = {"use_fast": True} if key == "pro" else {"use_fast": False}
    processor = AutoImageProcessor.from_pretrained(model_id, revision=revision, **fast)
    model = AutoModelForDepthEstimation.from_pretrained(
        model_id, revision=revision, dtype=torch.float32).eval()
    folder = CACHE / key
    folder.mkdir(parents=True, exist_ok=True)
    times = []
    for name, image, k in list(photos())[:limit]:
        path = folder / (name + ".npz")
        if resume and path.exists() and same_image(path, image_id(image)):
            continue
        shape = image.shape[:2]
        start = time.perf_counter()
        pil = Image.fromarray(image[:, :, ::-1])
        inputs = processor(images=pil, return_tensors="pt")
        with torch.inference_mode():
            result = model(**inputs)
            options = {"source_sizes": [shape]} if key == "zoe" else {}
            post = processor.post_process_depth_estimation(result, target_sizes=[shape], **options)[0]
        raw = post["predicted_depth"].squeeze().numpy().astype(np.float32)
        times.append(time.perf_counter() - start)
        if key == "pro":
            # Depth Pro estimates its own focal length. Depth is proportional to it.
            own = float(post["focal_length"])
            factor = k[0][0] / own
        elif key == "zoe":
            own, factor = np.nan, k[0][0] / min(shape) / ZOE_FOCAL_PER_SHORT_SIDE
        else:
            own, factor = np.nan, focal_correction(k, shape)
        np.savez(path, raw=raw, factor=factor, focal=own, image=image_id(image))
        print(f"{key} {name} {times[-1]:.1f} s", flush=True)
    memory = psutil.Process().memory_info()
    info = {"modelo": title, "id": model_id, "revision": revision,
            "parametros_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
            "segundos_mediana": round(float(np.median(times[1:] or times)), 2),
            "memoria_maxima_GB": round(getattr(memory, "peak_wset", memory.rss) / 1e9, 2),
            "hilos": torch.get_num_threads(), "fotos_cronometradas": len(times)}
    # A resumed run times too few photographs to replace the original figures.
    if limit is None and not (resume and (folder / "modelo.json").exists()):
        (folder / "modelo.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info)


def references():
    """Photograph, camera, reference walls, up, camera height and depth in metres."""
    import h5py
    from scripts.vision_paredes import nyu, zind

    for name, image, k, walls, up, height, hit in zind():
        truth, _ = zind_depth(k, walls, up, image.shape[:2])
        yield "ZInD", name, image, k, walls, up, height, hit, truth * height
    with h5py.File(ROOT / "data/raw/nyu_depth_v2_labeled.mat") as data:
        for name, image, k, walls, up, height, hit in nyu(32):
            truth = np.zeros(image.shape[:2])
            inside = (slice(8, -8), slice(8, -8))
            truth[inside] = data["rawDepths"][int(name[4:8])].T[inside]
            yield "NYU", name, image, k, walls, up, height, hit, truth


def depth_scores(truth, depth):
    valid = (truth > .1) & (truth < 50) & np.isfinite(depth) & (depth > 0)
    t, d = truth[valid].astype(float), depth[valid].astype(float)
    ratio = np.maximum(t / d, d / t)
    aligned = d * np.median(t) / np.median(d)
    return {"abs_rel": np.mean(abs(d - t) / t), "delta1": np.mean(ratio < 1.25),
            "abs_rel_forma": np.mean(abs(aligned - t) / t)}


def evaluate_photo(image, k, walls, up, height, hit, truth, floor, wall, depth, crop):
    row = depth_scores(truth, depth)
    try:
        row["suelo_libre_deg"] = angle(fit_room(depth, k, floor, wall).up, up)
    except ValueError:
        pass
    area = image[crop:len(image) - crop, crop:image.shape[1] - crop]
    shifted = np.array(k, float)
    shifted[:2, 2] -= crop
    try:
        room = fit_room(depth, k, floor, wall, up=vertical_direction(area, shifted))
    except ValueError as error:
        return {**row, "fallo": str(error)}
    room = align_room(room, horizontal_axes(area, shifted, room.up), k, depth)
    row["tamano_pct"] = 100 * abs(height / room.camera_height - 1)
    pairs = []
    for found in room.walls:
        index = hit[found.pixels[:, 1], found.pixels[:, 0]]
        index = index[index >= 0]
        if len(index) >= 20:
            pairs.append((found, walls[np.bincount(index).argmax()][:2]))
    if pairs:
        scores = compare(room, up, height, pairs)
        row.update(pared_deg=scores["pared_angulo_deg"], pared_pct=scores["pared_distancia_pct"])
    return row


METRICS = ("abs_rel_sin_camara", "abs_rel", "delta1", "abs_rel_forma", "suelo_libre_deg",
           "tamano_pct", "pared_deg", "pared_pct")


def evaluate(keys):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for group, name, image, k, walls, up, height, hit, truth in references():
        with np.load(ROOT / "data/processed/vision" / (name + ".npz")) as data:
            floor, wall = data["floor"], data["wall"]
        if group == "ZInD":
            # The annotation has no furniture: score only structural surfaces.
            truth = np.where(floor | wall, truth, 0)
        for key in keys:
            path = CACHE / key / (name + ".npz")
            if not same_image(path, image_id(image)):
                raise SystemExit(f"{path} es de otra imagen. Repite: predecir {key} --continuar")
            with np.load(path) as data:
                raw, factor, focal = data["raw"], float(data["factor"]), float(data["focal"])
            part = group
            if group == "NYU":
                part = "NYU prueba" if int(name[4:8]) in NYU_TEST else "NYU entrenamiento"
            row = {"conjunto": part, "foto": name, "modelo": key}
            row["abs_rel_sin_camara"] = depth_scores(truth, raw)["abs_rel"]
            if np.isfinite(focal):
                row["error_focal_pct"] = 100 * abs(focal / k[0][0] - 1)
            row.update(evaluate_photo(image, k, walls, up, height, hit, truth, floor, wall,
                                      raw * factor, 16 if group == "NYU" else 0))
            rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / "comparacion.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = []
    for group in ("ZInD", "NYU prueba", "NYU entrenamiento", "NYU"):
        chosen = [r for r in rows if r["conjunto"].startswith(group)]
        lines.append(f"\n{group}: {len(chosen) // len(keys)} fotos. Medianas y, entre paréntesis, "
                     "fotos en que mejora a la primera columna de modelos")
        lines.append(f"{'':20}" + "".join(f"{key:>16}" for key in keys))
        for metric in METRICS:
            table = {key: {r["foto"]: r[metric] for r in chosen
                           if r["modelo"] == key and metric in r} for key in keys}
            line = f"{metric:20}"
            for key in keys:
                values, first = table[key], table[keys[0]]
                common = values.keys() & first.keys()
                sign = -1 if metric == "delta1" else 1
                wins = sum(sign * values[n] < sign * first[n] - 1e-9 for n in common)
                cell = f"{np.median(list(values.values())):.3f}" if values else "-"
                line += f"{cell + ('' if key == keys[0] else f' ({wins}/{len(common)})'):>16}"
            lines.append(line)
        lines.append(f"{'tamano_pct P90':20}" + "".join(
            f"{np.percentile([r['tamano_pct'] for r in chosen if r['modelo'] == key and 'tamano_pct' in r], 90):>16.1f}"
            for key in keys))
        lines.append(f"{'fallos':20}" + "".join(
            f"{sum('fallo' in r for r in chosen if r['modelo'] == key):>16}" for key in keys))
    for key in keys:
        info = CACHE / key / "modelo.json"
        if info.exists():
            lines.append(info.read_text(encoding="utf-8").replace("\n", ""))
    (OUT / "resumen.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def occlusions(key):
    """Shelf occlusion with every model on identical shelves, pixels and sensor reference.

    The room and the shelf positions come from the default model and the metric scale from
    Kinect. Only the depth map that hides the furniture changes, in its own camera heights.
    """
    import h5py
    from decorador_ar.photo_room import load_nyu_scenes
    from scripts.vision_oclusiones import score, summary
    from scripts.vision_paredes import nyu

    depths = {}
    for path in (CACHE / key).glob("nyu_*.npz"):
        with np.load(path) as data:
            depths[Path(path.stem).stem] = data["raw"] * float(data["factor"])
    common = load_nyu_scenes(ROOT, align_walls=True)
    scenes = load_nyu_scenes(ROOT, align_walls=True, depths=depths)
    heights = {Path(name).stem: height for name, _, _, _, _, height, _ in nyu(32)}
    rows = []
    with h5py.File(ROOT / "data/raw/nyu_depth_v2_labeled.mat") as data:
        for name, scene in common.items():
            if name not in scenes:
                raise SystemExit(f"{name}: {key} no permite ajustar la habitación.")
            index = int(name.split("_")[1])
            scene.depth_units = scenes[name].depth_units
            rows.append({"foto": name, "prueba": index in NYU_TEST,
                         **score(scene, data["rawDepths"][index].T, heights[name])})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"oclusiones_{key}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = (f"{MODELS[key][0]}\n32 escenas: {summary(rows)}\n"
              f"Escenas de prueba: {summary([r for r in rows if r['prueba']])}")
    (OUT / f"oclusiones_{key}.txt").write_text(report, encoding="utf-8")
    print(report)


def figure(names=("cocina_01.jpg", "nyu_0900.jpg", "nyu_1248.jpg", "nyu_0431.jpg")):
    """Depth maps in metres with one colour scale per photograph. Grey marks missing data."""
    import h5py
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in MODELS if (CACHE / k / "modelo.json").exists()]
    images = {name: (image, k) for name, image, k in photos() if name in names}
    fig, axes = plt.subplots(len(names), len(keys) + 2, squeeze=False, layout="constrained",
                             figsize=(2.4 * (len(keys) + 2), 1.85 * len(names)))
    with h5py.File(ROOT / "data/raw/nyu_depth_v2_labeled.mat") as data:
        for line, name in zip(axes, names):
            image, _ = images[name]
            crop = (slice(12, -12),) * 2 if name.startswith("nyu") else (slice(None),) * 2
            maps = []
            if name.startswith("nyu"):
                truth = data["rawDepths"][int(name[4:8])].T
                maps.append(np.where(truth > 0, truth, np.nan))
            else:
                maps.append(None)
            for key in keys:
                with np.load(CACHE / key / (name + ".npz")) as saved:
                    maps.append(saved["raw"] * float(saved["factor"]))
            shown = np.concatenate([m[crop].ravel() for m in maps if m is not None])
            low, high = np.nanpercentile(shown, [2, 98])
            line[0].imshow(image[crop][:, :, ::-1])
            for axis, values in zip(line[1:], maps):
                if values is None:
                    axis.text(.5, .5, "sin sensor", ha="center", va="center",
                              transform=axis.transAxes, color="0.4")
                    continue
                axis.set_facecolor("0.75")
                drawn = axis.imshow(values[crop], cmap="viridis_r", vmin=low, vmax=high)
            fig.colorbar(drawn, ax=line[-1], label="m", fraction=.05)
    for axis, title in zip(axes[0], ["Foto", "Kinect"] + [MODELS[k][0] for k in keys]):
        axis.set_title(title, fontsize=9)
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])
        axis.spines[:].set_visible(False)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "mapas.jpg", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("accion", choices=("predecir", "evaluar", "oclusiones", "figura"))
    parser.add_argument("modelo", nargs="?", choices=MODELS)
    parser.add_argument("--fotos", type=int, help="solo las primeras, para probar")
    parser.add_argument("--continuar", action="store_true", help="salta las fotos ya calculadas")
    args = parser.parse_args()
    if args.accion in ("predecir", "oclusiones") and args.modelo is None:
        parser.error("Indica un modelo: " + ", ".join(MODELS))
    if args.accion == "predecir":
        predict(args.modelo, args.fotos, args.continuar)
    elif args.accion == "oclusiones":
        occlusions(args.modelo)
    elif args.accion == "figura":
        figure()
    else:
        keys = [k for k in MODELS if (CACHE / k / "modelo.json").exists()]
        if not keys:
            parser.error("Ejecuta antes la acción predecir.")
        evaluate(keys)


if __name__ == "__main__":
    main()
