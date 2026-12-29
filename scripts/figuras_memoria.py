"""Genera todas las figuras de la memoria con el mismo formato y los mismos colores.

    python scripts/figuras_memoria.py CARPETA [nombre ...]

Cada panel se guarda aparte, sin títulos incrustados. Los rótulos los pone LaTeX.
Necesita los datos y resultados que producen los demás guiones de esta carpeta.
"""
import csv
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from decorador_ar.composition import Composition  # noqa: E402
from decorador_ar.depth import focal_correction  # noqa: E402
from decorador_ar.free_space import free_centers, object_points, paint_centers  # noqa: E402
from decorador_ar.gallery import load_gallery  # noqa: E402
from decorador_ar.image_io import read_image, write_image  # noqa: E402
from decorador_ar.manhattan import align_room, horizontal_axes  # noqa: E402
from decorador_ar.photo_furniture import ground_pose, model_size  # noqa: E402
from decorador_ar.planes import fit_room, pixel_rays, vertical_direction  # noqa: E402
from decorador_ar.wall_snap import against_wall  # noqa: E402
from scripts.muestra_muebles import LAYOUTS, decorate  # noqa: E402

# BGR. Suelo en verde y paredes en azul, naranja, violeta y cian en todas las figuras.
FLOOR = (96, 174, 39)
WALLS = ((190, 114, 0), (0, 126, 230), (170, 70, 150), (190, 170, 30))
LINE, HALO = (21, 11, 121), (255, 255, 255)
RATIO = 4 / 3


def crop(image, ratio=RATIO, x=.5, y=.5, zoom=1.):
    """Window with a fixed aspect ratio, centred at fraction (x, y)."""
    h, w = image.shape[:2]
    cw, ch = (h * ratio, h) if w / h > ratio else (w, w / ratio)
    cw, ch = int(cw / zoom), int(ch / zoom)
    left = int(np.clip(x * w - cw / 2, 0, w - cw))
    top = int(np.clip(y * h - ch / 2, 0, h - ch))
    return image[top:top + ch, left:left + cw]


def save(name, image, width=900, **window):
    image = crop(image, **window)
    scale = width / image.shape[1]
    method = cv.INTER_AREA if scale < 1 else cv.INTER_CUBIC
    write_image(OUT / f"{name}.jpg", cv.resize(image, None, fx=scale, fy=scale, interpolation=method))


def tint(image, mask, color, strength=.42):
    mask = mask.astype(bool)
    image[mask] = np.uint8((1 - strength) * image[mask] + strength * np.array(color))
    edges = cv.findContours(mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    cv.drawContours(image, edges, -1, color, max(1, image.shape[1] // 500), cv.LINE_AA)


def stroke(image, points, color=LINE, width=None):
    width = width or max(2, image.shape[1] // 260)
    points = [np.int32(np.clip(points, -9000, 9000))]
    cv.polylines(image, points, False, HALO, width + max(2, width), cv.LINE_AA)
    cv.polylines(image, points, False, color, width, cv.LINE_AA)


def draw_planes(image, room, k, floor, wall):
    """Colour every structural pixel by its plane and draw the wall-floor lines."""
    out = image.copy()
    tint(out, floor, FLOOR)
    y, x = np.indices(floor.shape)
    rays = pixel_rays(np.column_stack((x.ravel(), y.ravel())), k)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.array([-w.offset / (rays @ w.normal) for w in room.walls])
    z[~(z > 0)] = np.inf
    nearest = z.argmin(axis=0).reshape(floor.shape)
    for index in range(len(room.walls)):
        tint(out, wall.astype(bool) & (nearest == index), WALLS[index])
    for w in room.walls:
        ends = w.start + np.outer(np.linspace(0, w.width, 60), w.right)
        ends = ends[ends[:, 2] > .2] @ k.T
        if len(ends) > 1:
            stroke(out, ends[:, :2] / ends[:, 2:])
    return out


def colour_depth(depth, low, high):
    level = np.nan_to_num(np.clip((high - depth) / (high - low), 0, 1))
    out = cv.applyColorMap(np.uint8(255 * level), cv.COLORMAP_VIRIDIS)
    out[~np.isfinite(depth)] = 200
    return out


def segments(image, k, up):
    """Line segments used by the fit: vertical ones and those along the two horizontal axes."""
    out = np.uint8(.45 * image + .55 * 255)
    lines = cv.createLineSegmentDetector().detect(cv.cvtColor(image, cv.COLOR_BGR2GRAY))[0].reshape(-1, 4)
    lines = lines[np.hypot(*(lines[:, :2] - lines[:, 2:]).T) > .035 * max(image.shape)]
    normals = np.cross(pixel_rays(lines[:, :2], k), pixel_rays(lines[:, 2:], k))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    axes = np.vstack((up, horizontal_axes(image, k, up)))
    near = abs(normals @ axes.T)
    for line, score in zip(lines, near):
        i = score.argmin()
        if score[i] < np.sin(np.radians(3)):
            cv.line(out, *np.int32(np.rint(line.reshape(2, 2))), (LINE, WALLS[0], WALLS[1])[i],
                    max(2, image.shape[1] // 300), cv.LINE_AA)
    return out


def gallery():
    gallery.scenes = getattr(gallery, "scenes", None) or load_gallery(ROOT)
    return gallery.scenes


def gallery_room(scene):
    """Repeat the fit of the gallery at half size, as preparar_galeria.py does."""
    small = cv.resize(scene.image, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
    h, w = small.shape[:2]
    s = np.array([[.5, 0, -.25], [0, .5, -.25], [0, 0, 1]])
    k = s @ scene.intrinsics
    floor, wall = (cv.resize(np.uint8(scene.masks[n][0]), (w, h), interpolation=cv.INTER_NEAREST)
                   for n in ("floor", "wall"))
    depth = cv.resize(scene.depth_units, (w, h)) * scene.camera_height_m
    room = fit_room(depth, k, floor, wall, up=vertical_direction(small, k))
    return small, k, floor, wall, depth, align_room(room, horizontal_axes(small, k, room.up), k, depth)


def proceso():
    scene = gallery()["Ventanal"]
    small, k, floor, wall, depth, room = gallery_room(scene)
    save("proc_foto", small)
    regions = small.copy()
    tint(regions, floor, FLOOR)
    tint(regions, wall, WALLS[0])
    save("proc_mascaras", regions)
    save("proc_profundidad", colour_depth(depth, *np.percentile(depth, [1, 99])))
    save("proc_lineas", segments(small, k, room.up))
    save("proc_planos", draw_planes(small, room, k, floor, wall))
    save("proc_espacio", paint_centers(scene.image, free_centers(scene, [], "sofa_mostaza", 1., -90.)))
    save("proc_resultado", decorate(scene, LAYOUTS["Ventanal"]).render())


def segmentacion():
    from decorador_ar.photo import Segmenter, decode_labels, iou
    model = Segmenter()
    for path in sorted((ROOT / "data/raw/ade-planos").glob("*.jpg")):
        image = read_image(path)
        truth = decode_labels(path.with_suffix(".png").read_bytes())
        masks = model.predict(image)
        found, real = image.copy(), image.copy()
        tint(found, masks["floor"][0], FLOOR)
        tint(found, masks["wall"][0], WALLS[0])
        tint(real, truth == 4, FLOOR)
        tint(real, truth == 1, WALLS[0])
        print(path.stem, "pared", iou(masks["wall"][0], truth, 1), "suelo", iou(masks["floor"][0], truth, 4))
        for label, panel in (("foto", image), ("estimada", found), ("anotada", real)):
            save(f"seg_{path.stem[-4:]}_{label}", panel)


def calibracion():
    for index in (1, 3, 9):
        image = read_image(ROOT / f"data/raw/opencv-real/calibracion/left{index:02d}.jpg")
        found, corners = cv.findChessboardCornersSB(cv.cvtColor(image, cv.COLOR_BGR2GRAY), (9, 6))
        if not found:
            raise ValueError(f"left{index:02d} sin tablero completo")
        center = (corners.reshape(-1, 2).min(0) + corners.reshape(-1, 2).max(0)) / 2
        span = np.ptp(corners.reshape(-1, 2), axis=0)
        big = cv.resize(image, None, fx=3, fy=3, interpolation=cv.INTER_CUBIC)
        for x, y in corners.reshape(-1, 2) * 3 + 1:
            cv.circle(big, (int(x), int(y)), 11, HALO, -1, cv.LINE_AA)
            cv.circle(big, (int(x), int(y)), 8, LINE, -1, cv.LINE_AA)
        h, w = image.shape[:2]
        save(f"cal_{index:02d}", big, x=center[0] / w, y=center[1] / h,
             zoom=max(1., min(w / (1.3 * span[0]), h / (1.4 * span[1]))))


def zind_photo(name):
    from decorador_ar.panorama import ZindLayout
    zind_photo.layout = getattr(zind_photo, "layout", None) or ZindLayout(ROOT)
    image = read_image(ROOT / "data/processed/zind-rectified" / name)
    k = zind_photo.layout.intrinsics(name)
    with np.load(ROOT / "data/processed/vision" / (name + ".npz")) as data:
        floor, wall, depth = data["floor"], data["wall"], data["depth"]
    return image, k, floor, wall, depth * focal_correction(k, image.shape)


def ejes():
    for name in ("cocina_01", "pasillo_02"):
        image, k, floor, wall, depth = zind_photo(name + ".jpg")
        room = fit_room(depth, k, floor, wall, up=vertical_direction(image, k))
        aligned = align_room(room, horizontal_axes(image, k, room.up), k, depth)
        for label, fitted in (("antes", room), ("despues", aligned)):
            save(f"ejes_{name}_{label}", draw_planes(image, fitted, k, floor, wall))


def viviendas():
    from scripts.evaluar_viviendas import CACHE, homes
    from scripts.vision_paredes import predictions
    with (ROOT / "results/viviendas/comparacion.csv").open(encoding="utf-8-sig") as stream:
        size = {row["foto"]: float(row["tamano_pct"] or "nan") for row in csv.DictReader(stream)}
    for name, image, truth in homes():
        k = truth["k"]
        floor, wall, depth = predictions(image, name, CACHE)
        depth = depth * focal_correction(k, depth.shape)
        room = fit_room(depth, k, floor, wall, up=vertical_direction(image, k))
        room = align_room(room, horizontal_axes(image, k, room.up), k, depth)
        print(name, image.shape, round(size[name], 1), flush=True)
        save(f"viv_{name}", draw_planes(image, room, k, floor, wall), width=600)


def mapas():
    import h5py
    from scripts.comparar_profundidad import CACHE, photos
    names = ("nyu_0900.jpg", "nyu_1248.jpg", "nyu_0431.jpg")
    images = {name: image for name, image, _ in photos() if name in names}
    with h5py.File(ROOT / "data/raw/nyu_depth_v2_labeled.mat") as data:
        for row, name in enumerate(names):
            truth = data["rawDepths"][int(name[4:8])].T
            maps = {"kinect": np.where(truth > 0, truth, np.nan)}
            for key in ("small", "base", "zoe", "pro"):
                with np.load(CACHE / key / (name + ".npz")) as saved:
                    maps[key] = saved["raw"] * float(saved["factor"])
            inside = (slice(12, -12), slice(16, -16))
            low, high = np.nanpercentile(np.stack([m[inside] for m in maps.values()]), [2, 98])
            print(name, f"{low:.1f} a {high:.1f} m")
            save(f"mapa_{row}_foto", images[name][inside], width=480)
            for key, values in maps.items():
                save(f"mapa_{row}_{key}", colour_depth(values[inside], low, high), width=480)


def marcador():
    image = read_image(ROOT / "results/aruco-zind/bonus_01_entrada.png")
    save("marca_foto", image)
    corners, _, _ = cv.aruco.ArucoDetector(
        cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)).detectMarkers(image)
    quad = corners[0].reshape(-1, 2)
    big = cv.resize(image, None, fx=6, fy=6, interpolation=cv.INTER_CUBIC)
    outline = (quad + .5) * 6
    cv.polylines(big, [np.int32(outline)], True, LINE, 4, cv.LINE_AA)
    for x, y in outline:
        cv.circle(big, (int(x), int(y)), 9, HALO, -1, cv.LINE_AA)
        cv.circle(big, (int(x), int(y)), 7, LINE, -1, cv.LINE_AA)
    center = quad.mean(0) / image.shape[1::-1]
    save("marca_detalle", big, x=center[0], y=center[1], zoom=8)
    markers = read_image(ROOT / "data/raw/opencv-real/markers.jpg")
    corners, _, _ = cv.aruco.ArucoDetector(
        cv.aruco.getPredefinedDictionary(cv.aruco.DICT_6X6_250)).detectMarkers(markers)
    for quad in corners:
        cv.polylines(markers, [np.int32(quad.reshape(-1, 2))], True, LINE, 4, cv.LINE_AA)
    save("marca_impresos", markers, y=.62, zoom=1.15)


def espacio():
    """The four steps of free_centers, seen in the photograph and from above."""
    scene, model = gallery()["Chimenea"], "sillon_petroleo"
    regions = scene.image.copy()
    tint(regions, scene.masks["floor"][0], FLOOR)
    save("esp_foto", regions, x=.40)
    wall, floor = scene.reference_planes
    axes = cv.Rodrigues(ground_pose(floor, wall, scene.intrinsics, scene.floor_anchor).rotation)[0]
    up, basis, ppm, origin = axes[:, 2], axes[:, :2], 64, 640
    size = 2 * origin + 1
    world = np.column_stack((basis / ppm, -up - basis.sum(axis=1) * origin / ppm))
    ground = scene.intrinsics @ world
    y, x = np.ogrid[:size, :size]
    behind = world[2, 0] * x + world[2, 1] * y + world[2, 2] < .1
    flags = cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    top = cv.warpPerspective(scene.image, ground, (size, size), flags=flags, borderValue=(235,) * 3)
    free = cv.warpPerspective(np.uint8(scene.masks["floor"][0]), ground, (size, size),
                              flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP)
    top[behind], free[behind] = 235, 0
    width, length, height = model_size(model, 1., scene.camera_height_m)
    points = object_points(scene)
    level = 1 + points @ up
    cells = np.rint(points[(level > .08) & (level < height + .04)] @ basis * ppm + origin).astype(int)
    cells = cells[((cells >= 0) & (cells < size)).all(axis=1)]
    blocked = np.zeros((size, size), np.uint8)
    blocked[cells[:, 1], cells[:, 0]] = 1
    blocked = cv.boxFilter(blocked, cv.CV_32F, (5, 5), normalize=False) >= 3
    free[blocked] = 0
    half = np.ceil(np.array([width, length]) * ppm / 2).astype(int) + 2
    centers = cv.erode(free, np.ones(tuple(2 * half[::-1] + 1), np.uint8), borderValue=0)
    # Orient the view with the camera below, looking up.
    forward = np.array([0, 0, 1.]) @ basis
    angle = np.degrees(np.arctan2(forward[1], forward[0])) + 90
    turn = cv.getRotationMatrix2D((origin, origin), angle, 1.)
    front = [0, 0, 1.] @ basis
    flip = np.linalg.det(np.column_stack(([1., 0, 0] @ basis, front))) > 0

    def view(plane, border, method=cv.INTER_NEAREST):
        plane = cv.warpAffine(plane, turn, (size, size), flags=method, borderValue=border)
        return plane[:, ::-1] if flip else plane

    top = view(top, (235,) * 3, cv.INTER_LINEAR)
    free, centers = view(free, 0), view(centers, 0)
    blocked = view(np.uint8(blocked), 0)
    rows, cols = np.nonzero(free)
    low, high = np.percentile(rows, [6, 100])
    middle = np.median(cols[rows > np.percentile(rows, 50)])
    ch = int(1.12 * (high - low))
    cw = int(ch * RATIO)
    y0, x0 = int(high + .04 * ch - ch), int(middle - cw / 2)
    window = (slice(max(0, y0), y0 + ch), slice(max(0, x0), x0 + cw))
    save("esp_planta", top[window])
    drawing = np.full((size, size, 3), 240, np.uint8)
    drawing[free > 0] = np.uint8(.55 * 255 + .45 * np.array(FLOOR))
    drawing[centers > 0] = FLOOR
    drawing[blocked > 0] = (70, 70, 70)
    big = cv.resize(drawing[window], None, fx=6, fy=6, interpolation=cv.INTER_NEAREST)
    save("esp_erosion", big)
    print("base en celdas", 2 * half + 1, "ventana", cw, ch)
    save("esp_centros", paint_centers(scene.image, free_centers(scene, [], model)), x=.40)


def place(composition, model, wish, angle=None):
    """Valid position nearest to the wish. Without an angle the piece goes against a wall."""
    scene = composition.scene
    ys, xs = np.nonzero(composition.floor)
    target = np.array(wish) * scene.image.shape[1::-1]
    for i in np.argsort(np.hypot(xs - target[0], ys - target[1]))[::60][:300]:
        point, turn = (int(xs[i]), int(ys[i])), angle
        try:
            if angle is None:
                point, turn = against_wall(scene, model, point, 1., composition.floor)
            return composition.prepare("floor", model, point, angle=turn)
        except ValueError:
            continue
    raise ValueError("No cabe")


def oclusion():
    cases = (("sofa", "Palacete", "estanteria_nogal", (.305, .60), None, dict(x=.30, y=.50, zoom=1.45)),
             ("lampara", "Salón moderno", "lampara_tripode", (.40, .56), 0., dict(x=.40, y=.50, zoom=1.45)))
    for label, room, model, wish, angle, window in cases:
        composition = Composition(gallery()[room])
        composition.hide_behind_objects()
        layer = place(composition, model, wish, angle)
        save(f"ocl_{label}_foto", composition.scene.image, **window)
        save(f"ocl_{label}_con", composition.render(layer), **window)
        composition.hide_behind_objects(False)
        save(f"ocl_{label}_sin", composition.render(layer), **window)


def capas():
    """Depth maps used to hide furniture, and the floor recovered behind the objects."""
    scene, window = gallery()["Comedor clásico"], dict(x=.38, y=.62, zoom=1.35)
    composition = Composition(scene)
    composition.hide_behind_objects()
    seen, usable = composition._floors()
    low, high = np.percentile(scene.occluder_units, [1, 97])
    save("capas_foto", scene.image, **window)
    save("capas_small", colour_depth(scene.depth_units, low, high), **window)
    save("capas_pro", colour_depth(scene.occluder_units, low, high), **window)
    floor = scene.image.copy()
    tint(floor, seen, FLOOR)
    tint(floor, usable & ~seen, WALLS[1])
    save("capas_suelo", floor, **window)


def salas():
    for room, layout in LAYOUTS.items():
        plain = {"Luz natural": "luz", "Ático": "atico", "Zócalo": "zocalo"}.get(room, room.lower())
        image = decorate(gallery()[room], layout).render()
        save(f"sala_{plain}", image, width=1100, ratio=3 / 2)
        save(f"sala_{plain}_vacia", gallery()[room].image, width=1100, ratio=3 / 2)


def focal():
    """The same sofa with the assumed and the measured focal length."""
    from tempfile import TemporaryDirectory
    from scripts.video_demo import with_assumed_focal

    layout = (("sofa_cuero", (.66, .70)),)
    with TemporaryDirectory() as folder:
        assumed = with_assumed_focal("Ático", folder)
    save("foc_supuesta", decorate(assumed, layout).render(), width=1100, ratio=3 / 2)
    save("foc_medida", decorate(gallery()["Ático"], layout).render(), width=1100, ratio=3 / 2)


def quad_lines(image, quads):
    out = image.copy()
    for quad, color, width in quads:
        stroke(out, np.asarray(quad)[[0, 1, 2, 3, 0]], color, width)
    return out


def registro():
    """ORB matches between two turns of one panorama, and the picture moved with them."""
    from decorador_ar.catalog import default_asset
    from decorador_ar.course_experiments import _rotation_reference
    from decorador_ar.placement import composite
    from decorador_ar.rectification import project
    from scripts.experimento_traslacion import (SIZE, View, choose_picture, estimate_depth,
                                                orb_homography, pnp_depth)
    from decorador_ar.panorama import ZindLayout
    layout = ZindLayout(ROOT)
    art = default_asset("wall", read_image)
    full = np.ones(SIZE[::-1], bool)

    a, b = (View(layout, name) for name in ("bonus_01", "bonus_02"))
    orb = cv.ORB_create(nfeatures=2200)
    ka, da = orb.detectAndCompute(cv.cvtColor(a.image, cv.COLOR_BGR2GRAY), None)
    kb, db = orb.detectAndCompute(cv.cvtColor(b.image, cv.COLOR_BGR2GRAY), None)
    good = [m for m, n in cv.BFMatcher(cv.NORM_HAMMING).knnMatch(da, db, k=2) if m.distance < .8 * n.distance]
    src, dst = np.float32([ka[m.queryIdx].pt for m in good]), np.float32([kb[m.trainIdx].pt for m in good])
    cv.setRNGSeed(42)
    fit, inliers = cv.findHomography(src, dst, cv.RANSAC, 3.)
    print("registro", len(good), int(inliers.sum()))
    gap = 24
    both = np.hstack((a.image, np.full((SIZE[1], gap, 3), 255, np.uint8), b.image))
    chosen = np.nonzero(inliers.ravel())[0]
    for i in chosen[::4]:
        p, q = np.int32(src[i]), np.int32(dst[i]) + [SIZE[0] + gap, 0]
        cv.line(both, tuple(map(int, p)), tuple(map(int, q)), WALLS[1], 2, cv.LINE_AA)
        for point in (p, q):
            cv.circle(both, tuple(map(int, point)), 6, LINE, -1, cv.LINE_AA)
    save("reg_parejas", both, width=1700, ratio=both.shape[1] / both.shape[0])

    a, b = (View(layout, name) for name in ("cocina_01", "cocina_02"))
    _, quad_a, quad_b = choose_picture(a, b)
    shown = a.image.copy()
    composite(shown, art, quad_a.astype(np.float32), full, "wall")
    save("tras_origen", shown)
    depth = estimate_depth(a.image) * focal_correction(a.K, a.image.shape)
    moved = project(pnp_depth(a, b, depth, quad_a)[0], quad_a)
    print("PnP", np.linalg.norm(moved - quad_b, axis=1).mean())
    shown = b.image.copy()
    composite(shown, art, moved.astype(np.float32), full, "wall")
    save("tras_destino", shown)
    big = cv.resize(shown, None, fx=5, fy=5, interpolation=cv.INTER_CUBIC)
    center = quad_b.mean(0) / SIZE
    big = quad_lines(big, ((quad_b * 5, WALLS[0], 6), (moved * 5, LINE, 6)))
    save("tras_detalle", big, x=center[0], y=center[1], zoom=5)


def graficos():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for path in font_manager.findSystemFonts([str(Path.home() / "AppData/Local/Programs/MiKTeX/fonts")]):
        if "lmroman10-regular" in path:
            font_manager.fontManager.addfont(path)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#9a9a9a",
                         "xtick.color": "#4d4d4d", "ytick.color": "#222222",
                         "ytick.major.size": 0, "pdf.fonttype": 42})
    before, after = "#8c8c8c", "#790b15"

    def pairs(ax, labels, first, second):
        y = np.arange(len(labels))[::-1]
        ax.hlines(y, np.minimum(first, second), np.maximum(first, second), color="#c9c9c9", lw=2, zorder=1)
        ax.scatter(first, y, s=34, color=before, zorder=2, edgecolor="white")
        ax.scatter(second, y, s=34, color=after, marker="D", zorder=3, edgecolor="white")
        ax.set_yticks(y, labels)
        ax.grid(axis="x", color="#e6e6e6", lw=.6)
        ax.set_axisbelow(True)
        ax.set_xlim(left=0)

    with (ROOT / "results/aruco-zind/comparacion.csv").open(encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream, delimiter=";") if r.get("error_altura_con_cm")]
    rows.sort(key=lambda r: float(r["error_altura_con_cm"]) - float(r["error_altura_sin_cm"]))
    first, second = (np.array([float(r[f"error_altura_{m}_cm"]) for r in rows]) for m in ("sin", "con"))
    fig, ax = plt.subplots(figsize=(6.0, 3.7), layout="constrained")
    names = [r["foto"][:-4].replace("_", " ").replace("bano", "baño").replace("salon", "salón") for r in rows]
    pairs(ax, names, first, second)
    ax.set_xlabel("Error absoluto de la altura de cámara (cm)")
    ax.scatter([], [], s=34, color=before, label="Sin marcador")
    ax.scatter([], [], s=34, color=after, marker="D", label="Con marcador")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(OUT / "graf_marcador.pdf")

    def column(path, *fields):
        with (ROOT / path).open(encoding="utf-8-sig") as stream:
            rows = [r for r in csv.DictReader(stream) if all(r.get(f) for f in fields)]
        return [np.array([float(r[f]) for r in rows]) for f in fields]

    data = {"ZInD": column("results/vision-zind/comparacion.csv", "angulo_base", "angulo_ejes"),
            "NYU Depth V2": column("results/vision-nyu/comparacion.csv", "angulo_base", "angulo_ejes"),
            "ARKitScenes": column("results/viviendas/comparacion.csv", "pared_deg_antes", "pared_deg_ejes")}
    fig, axes = plt.subplots(1, 3, figsize=(6.0, 2.35), layout="constrained", sharey=True, sharex=True)
    for ax, (name, (first, second)) in zip(axes, data.items()):
        print(name, len(first), np.median(first).round(2), np.median(second).round(2))
        for values, color, style, label in ((first, before, "--", "RANSAC"), (second, after, "-", "RANSAC y ejes")):
            ax.step(np.r_[0, np.sort(values)], np.r_[0, np.arange(1, len(values) + 1) / len(values) * 100],
                    where="post", color=color, lw=1.8, ls=style, label=label)
        ax.set_title(f"{name} ({len(first)})", fontsize=9)
        ax.set_xlim(0, 30)
        ax.set_ylim(0, 101)
        ax.grid(color="#e6e6e6", lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Imágenes (%)")
    axes[1].set_xlabel("Error angular máximo de las paredes (°)")
    axes[2].legend(frameon=False, loc="lower right", fontsize=8)
    fig.savefig(OUT / "graf_ejes.pdf")


FIGURES = (proceso, segmentacion, calibracion, ejes, viviendas, mapas, marcador, espacio, oclusion,
           capas, salas, focal, registro, graficos)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    OUT = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    for make in FIGURES:
        if len(sys.argv) == 2 or make.__name__ in sys.argv[2:]:
            print("==", make.__name__, flush=True)
            make()
