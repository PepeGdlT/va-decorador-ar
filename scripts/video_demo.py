"""Genera el vídeo de demostración moviendo los parámetros del editor.

    python scripts/video_demo.py demo.mp4

Necesita la galería (preparar_galeria.py) y las vistas de NYU (vision_paredes.py nyu --count 32).
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from decorador_ar.composition import Composition  # noqa: E402
from decorador_ar.free_space import free_centers, paint_centers  # noqa: E402
from decorador_ar.gallery import load_gallery  # noqa: E402
from decorador_ar.photo_room import load_nyu_scenes  # noqa: E402
from decorador_ar.raised_surfaces import occlusion_depth  # noqa: E402
from scripts.muestra_muebles import LAYOUTS, decorate  # noqa: E402

WIDTH, HEIGHT, PHOTO, FPS = 1280, 720, 610, 12


def font(size):
    import matplotlib
    path = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    return ImageFont.truetype(str(path), size)


def page(image, title, note="", slider=None):
    """Photograph above, caption below and an optional slider (name, fraction, value)."""
    canvas = np.full((HEIGHT, WIDTH, 3), 28, np.uint8)
    if image is not None:
        scale = min(WIDTH / image.shape[1], PHOTO / image.shape[0])
        shown = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        h, w = shown.shape[:2]
        x = (WIDTH - w) // 2
        canvas[(PHOTO - h) // 2:(PHOTO - h) // 2 + h, x:x + w] = shown
    picture = Image.fromarray(canvas[:, :, ::-1])
    draw = ImageDraw.Draw(picture)
    draw.text((40, 624), title, font=font(26), fill=(255, 255, 255))
    draw.text((40, 668), note, font=font(18), fill=(190, 190, 190))
    if slider:
        name, fraction, value = slider
        draw.text((880, 624), f"{name}: {value}", font=font(20), fill=(255, 255, 255))
        draw.rounded_rectangle((880, 674, 1240, 680), 3, fill=(90, 90, 90))
        x = 880 + 360 * float(np.clip(fraction, 0, 1))
        draw.ellipse((x - 10, 667, x + 10, 687), fill=(86, 200, 135))
    return np.asarray(picture)[:, :, ::-1].copy()


def swing(count):
    """0 to 1 and back, slowing down at both ends."""
    return (1 - np.cos(np.linspace(0, 2 * np.pi, count))) / 2


def nearest(mask, x, y):
    ys, xs = np.nonzero(mask)
    i = np.argmin(np.hypot(xs - x, ys - y))
    return int(xs[i]), int(ys[i])


def free_space():
    scene = load_gallery(ROOT)["Ventanal"]
    h, w = scene.image.shape[:2]
    composition = Composition(scene)
    title = "¿Dónde cabe un sofá de 203 cm?"
    mask = free_centers(scene, [], "sofa_mostaza", 1., -90)
    green = paint_centers(scene.image, mask)
    yield from [page(scene.image, title, "Foto original")] * FPS
    yield from [page(green, title, "En verde, los centros donde cabe la base completa")] * (2 * FPS)
    ys, xs = np.nonzero(mask)
    for t in swing(8 * FPS):
        point = nearest(mask, xs.min() + t * np.ptp(xs), np.median(ys))
        try:
            shown = composition.render(composition.prepare("floor", "sofa_mostaza", point, angle=-90))
        except ValueError:
            continue
        yield page(shown, title, "La perspectiva y el tamaño cambian con la posición",
                   ("Posición", t, f"{100 * t:.0f} %"))


def turn():
    scene = load_gallery(ROOT)["Luz natural"]
    h, w = scene.image.shape[:2]
    composition = Composition(scene)
    point = nearest(free_centers(scene, [], "sillon_petroleo", 1., 45), .55 * w, .82 * h)
    for angle in np.linspace(-180, 180, 8 * FPS):
        try:
            layer = composition.prepare("floor", "sillon_petroleo", point, angle=float(angle))
        except ValueError:
            continue
        yield page(composition.render(layer), "Giro sobre el suelo",
                   "Malla con textura dibujada con nuestro rasterizador en NumPy",
                   ("Giro", (angle + 180) / 360, f"{angle:.0f}°"))


def height():
    scene = load_gallery(ROOT)["Estudio"]
    h, w = scene.image.shape[:2]
    estimated = scene.camera_height_m
    point = nearest(free_centers(scene, [], "sofa_gris", 1., 0), .42 * w, .74 * h)
    for t in swing(8 * FPS):
        scene.camera_height_m = 1.1 + .8 * t
        composition = Composition(scene)
        try:
            shown = composition.render(composition.prepare("floor", "sofa_gris", point))
        except ValueError:
            continue
        yield page(shown, "La altura de la cámara fija la escala",
                   f"El mismo sofá de 204 cm. Altura estimada en esta foto: {estimated:.2f} m",
                   ("Altura", t, f"{scene.camera_height_m:.2f} m"))


def occlusion():
    scene = load_nyu_scenes(ROOT, align_walls=True)["nyu_0900"]
    depth = occlusion_depth(scene)
    composition = Composition(scene)
    ys, xs = np.nonzero(scene.masks["floor"][0])
    for t in swing(9 * FPS):
        pair = []
        try:
            layer = composition.prepare("floor", "estanteria_nogal", (int(230 + 190 * t), 400))
        except ValueError:
            continue
        for occluders in (None, depth):
            composition.occluders = occluders
            pair.append(composition.render(layer))
        yield page(np.hstack(pair), "Qué queda delante del mueble",
                   "Izquierda, sin oclusión. Derecha, comparando profundidades",
                   ("Posición", t, f"{100 * t:.0f} %"))


def depth_cut():
    scene = load_nyu_scenes(ROOT, align_walls=True)["nyu_0900"]
    metres = scene.depth_units * scene.camera_height_m
    colour = cv.applyColorMap(np.uint8(255 * np.clip(1 - metres / 7, 0, 1)), cv.COLORMAP_VIRIDIS)
    for t in swing(8 * FPS):
        limit = 1 + 5.5 * t
        cut = np.where((metres < limit)[..., None], scene.image, scene.image // 5)
        yield page(np.hstack((colour, cut)), "Profundidad desde una sola foto",
                   "Izquierda, mapa estimado. Derecha, lo que está más cerca que el corte",
                   ("Corte", t, f"{limit:.1f} m"))


def rooms(names):
    scenes = load_gallery(ROOT)
    for name in names:
        before = scenes[name].image
        after = decorate(scenes[name], LAYOUTS[name]).render()
        for t in np.r_[np.zeros(6), np.linspace(0, 1, 3 * FPS), np.ones(18)]:
            edge = int(t * before.shape[1])
            shown = before.copy()
            shown[:, :edge] = after[:, :edge]
            if 0 < edge < before.shape[1]:
                shown[:, max(0, edge - 2):edge + 2] = 255
            yield page(shown, "Antes y después", "Productos de catálogo con sus medidas reales")


def rooms_a():
    yield from rooms(("Marfil", "Luz natural"))


def rooms_b():
    yield from rooms(("Ático", "Ventanal"))


PARTS = (depth_cut, free_space, turn, height, occlusion, rooms_a, rooms_b)


def frames(part):
    return part.__name__, [cv.imencode(".jpg", f, [cv.IMWRITE_JPEG_QUALITY, 95])[1] for f in part()]


def main():
    output = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/demo.mp4").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    video = cv.VideoWriter(str(output), cv.VideoWriter_fourcc(*"avc1"), FPS, (WIDTH, HEIGHT))
    if not video.isOpened():
        video = cv.VideoWriter(str(output), cv.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not video.isOpened():
        raise SystemExit("OpenCV no puede escribir MP4 en este equipo.")
    count = 0
    cover = page(cv.resize(decorate(load_gallery(ROOT)["Ventanal"], LAYOUTS["Ventanal"]).render(),
                           (960, 640)), "Decorador AR para interiores",
                 "José Galván de la Torre · David Llanes López · Andrea Dall'Ara")
    for _ in range(3 * FPS):
        video.write(cover)
        count += 1
    with ProcessPoolExecutor(4) as pool:
        for name, images in pool.map(frames, PARTS):
            print(name, len(images), flush=True)
            for image in images:
                video.write(cv.imdecode(image, cv.IMREAD_COLOR))
            count += len(images)
    video.release()
    print(f"{output}: {count / FPS:.0f} s, {output.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
