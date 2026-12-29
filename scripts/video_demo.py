"""Genera el vídeo de demostración moviendo los parámetros del editor.

    python scripts/video_demo.py demo.mp4

Necesita la galería y sus contornos (preparar_galeria.py, con y sin --contornos).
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
from decorador_ar.free_space import paint_centers  # noqa: E402
from decorador_ar.gallery import load_gallery  # noqa: E402
from decorador_ar.wall_snap import against_wall, wall_lines  # noqa: E402
from scripts.muestra_muebles import LAYOUTS, beside, decorate  # noqa: E402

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
    w = scene.image.shape[1]
    composition = decorate(scene, LAYOUTS["Ventanal"][:1])
    title = "Espacio libre para una mesa de centro"
    _, _, angle = beside(scene, composition.items[0][1], 0, 1.2)
    mask = composition.free_centers("mesa_centro_redonda", 1., angle)
    base = composition.render()
    yield from [page(base, title, "El sofá ya colocado resta espacio disponible")] * int(1.5 * FPS)
    yield from [page(paint_centers(base, mask), title,
                     "En verde, los centros donde cabe la base completa")] * (2 * FPS)
    for t in swing(7 * FPS):
        point, angle, _ = beside(scene, composition.items[0][1], .5 - t, 1.05 + .5 * t)
        try:
            shown = composition.render(composition.prepare("floor", "mesa_centro_redonda", point, angle=angle))
        except ValueError:
            continue
        yield page(shown, title, "La perspectiva y el tamaño cambian con la posición",
                   ("Posición", t, f"{100 * t:.0f} %"))


def turn():
    scene = load_gallery(ROOT)["Luz natural"]
    composition = decorate(scene, LAYOUTS["Luz natural"][:2])
    point, _, facing = beside(scene, composition.items[0][1], 1.55, 1.2)
    _, armchair = composition.prepare_near("sillon_petroleo", point, angle=facing)
    pixel = scene.intrinsics @ armchair.pose.translation.ravel()
    point = tuple(map(float, pixel[:2] / pixel[2]))
    for t in np.r_[swing(10 * FPS)[:5 * FPS], np.ones(2 * FPS)]:
        angle = facing + 70 * (1 - t)
        try:
            _, layer = composition.prepare("floor", "sillon_petroleo", point, angle=angle)
        except ValueError:
            continue
        yield page(composition.render(("", layer)), "Giro sobre el suelo",
                   "El sillón gira hasta mirar a la mesa",
                   ("Giro", t, f"{70 * t:.0f}°"))


def height():
    scene = load_gallery(ROOT)["Ventanal"]
    h, w = scene.image.shape[:2]
    estimated = scene.camera_height_m
    for t in swing(7 * FPS):
        scene.camera_height_m = .9 + .7 * t
        composition = Composition(scene)
        composition.hide_behind_objects()
        try:
            point, angle = against_wall(scene, "sofa_mostaza", (.47 * w, .66 * h), 1., composition.floor)
            shown = composition.render(composition.prepare("floor", "sofa_mostaza", point, angle=angle))
        except ValueError:
            continue
        yield page(shown, "La altura de la cámara fija la escala",
                   f"El mismo sofá de 203 cm. Altura estimada en esta foto: {estimated:.2f} m",
                   ("Altura", t, f"{scene.camera_height_m:.2f} m"))


def pointer(image, x, y):
    centre = int(x), int(y)
    cv.circle(image, centre, 17, (255, 255, 255), 7, cv.LINE_AA)
    cv.circle(image, centre, 17, (60, 60, 200), 4, cv.LINE_AA)
    return image


def wall():
    scene = load_gallery(ROOT)["Ático"]
    composition = Composition(scene)
    composition.hide_behind_objects()
    start, right, inward, length = max(wall_lines(scene), key=lambda line: line[0][0] + line[1][0] * line[3])

    def spot(along, metres):
        point = scene.intrinsics @ (start + along * length * right + metres / scene.camera_height_m * inward)
        return tuple(map(float, point[:2] / point[2]))

    _, angle = against_wall(scene, "sofa_mostaza", spot(.55, .5), 1., composition.floor)
    crooked = composition.render(composition.prepare("floor", "sofa_mostaza", spot(.55, 1.2), angle=angle + 18))
    yield from [page(crooked, "Colocación manual", "El sofá queda girado y separado de la pared")] * (2 * FPS)
    for t in swing(8 * FPS):
        cursor = spot(.30 + .42 * t, .5)
        try:
            point, angle = against_wall(scene, "sofa_mostaza", cursor, 1., composition.floor)
            shown = composition.render(composition.prepare("floor", "sofa_mostaza", point, angle=angle))
        except ValueError:
            continue
        yield page(pointer(shown, *cursor), "Pegar a la pared",
                   "El respaldo se alinea con el rodapié de la pared más cercana",
                   ("Cursor", t, f"{100 * t:.0f} %"))


def hidden_and_not(composition, layer):
    """The same piece drawn over the photograph and behind the real objects."""
    occluders, pair = composition.occluders, []
    for current in (None, occluders):
        composition.occluders = current
        pair.append(composition.render(layer))
    return pair


def occlusion():
    scene = load_gallery(ROOT)["Salón moderno"]
    h, w = scene.image.shape[:2]
    composition = Composition(scene)
    composition.hide_behind_objects()
    window = np.s_[int(.10 * h):int(.88 * h), int(.12 * w):int(.72 * w)]
    for t in swing(8 * FPS):
        try:
            layer = composition.prepare("floor", "lampara_tripode", ((.325 + .08 * t) * w, .52 * h))
        except ValueError:
            continue
        before, after = (image[window] for image in hidden_and_not(composition, layer))
        after[:, :4] = 255
        yield page(np.hstack((before, after)), "Muebles detrás de objetos reales",
                   "Izquierda, dibujada encima. Derecha, oculta por el sofá de la foto",
                   ("Posición", t, f"{100 * t:.0f} %"))


def behind():
    scene = load_gallery(ROOT)["Palacete"]
    h, w = scene.image.shape[:2]
    composition = Composition(scene)
    composition.hide_behind_objects()
    layer = composition.prepare_near("estanteria_nogal", (.29 * w, .609 * h), snap=True)
    before, after = hidden_and_not(composition, layer)
    title = "Muebles detrás de objetos reales"
    yield from [page(scene.image, title, "Foto original")] * int(1.5 * FPS)
    yield from [page(before, title, "Sin comparar profundidades, la estantería flota delante")] * (2 * FPS)
    for t in np.r_[np.linspace(0, 1, 2 * FPS), np.ones(2 * FPS)]:
        edge = int((.22 + .2 * t) * w)
        shown = before.copy()
        shown[:, :edge] = after[:, :edge]
        if t < 1:
            shown[:, edge - 2:edge + 2] = 255
        yield page(shown, title, "Al compararlas, queda junto a la pared y detrás del sofá")


def depth_cut():
    scene = load_gallery(ROOT)["Chimenea"]
    metres = scene.occluder_units * scene.camera_height_m
    near, far = np.percentile(metres, [1, 97])
    colour = cv.applyColorMap(np.uint8(255 * np.clip((far - metres) / (far - near), 0, 1)),
                              cv.COLORMAP_VIRIDIS)
    for t in swing(8 * FPS):
        limit = near + (far - near) * t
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
    yield from rooms(("Ático", "Roble", "Ventanal"))


PARTS = (depth_cut, free_space, wall, occlusion, behind, turn, height, rooms_a, rooms_b)


def frames(part):
    return part.__name__, [cv.imencode(".jpg", f, [cv.IMWRITE_JPEG_QUALITY, 95])[1] for f in part()]


def main():
    output = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/demo.mp4").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # H.264 plays in every browser. Windows provides the encoder through Media Foundation.
    for backend, code in ((cv.CAP_MSMF, "H264"), (cv.CAP_ANY, "avc1"), (cv.CAP_ANY, "mp4v")):
        video = cv.VideoWriter(str(output), backend, cv.VideoWriter_fourcc(*code), FPS, (WIDTH, HEIGHT))
        if video.isOpened():
            break
    else:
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
