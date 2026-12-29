"""Decora la galería con productos reales, colocados en el espacio libre detectado."""
from pathlib import Path
import sys
import time

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from decorador_ar.composition import Composition  # noqa: E402
from decorador_ar.gallery import load_gallery  # noqa: E402
from decorador_ar.image_io import write_image  # noqa: E402

# The first piece goes against the wall next to the wish, a fraction of the photograph. The rest are
# placed from it as (piece, metres to its left, metres in front, direction). The direction is
# "igual" (parallel to the first piece), "pared" (against the nearest wall), "frente" (looks at the first piece, slightly turned) or "centro" (looks at
# the point 1.2 m in front of the first piece). Left and right as seen when looking at it.
LAYOUTS = {
    "Luz natural": (("sofa_gris", (.84, .76)), ("mesa_centro_nogal", 0, 1.2, "igual"),
                    ("sillon_naranja", 1.6, 1.2, "centro"), ("lampara_cupula", 1.35, -.10, "igual")),
    "Ático": (("sofa_cuero", (.66, .70)), ("mesa_centro_industrial", 0, 1.15, "igual"),
              ("mesa_auxiliar_dorada", -1.3, -.10, "igual")),
    "Miel": (("cama_madera", (.62, .64)), ("mesa_auxiliar", 1.35, -.8, "igual"),
             ("mesa_auxiliar", -1.35, -.8, "igual")),
    "Ventanal": (("sofa_verde", (.47, .66)), ("mesa_centro_redonda", 0, 1.15, "igual"),
                 ("sillon_orejero", 1.6, 1.25, "centro"), ("lampara_nogal", 1.35, -.10, "igual")),
    "Gris": (("sofa_terciopelo", (.68, .82)), ("mesa_centro_roble", 0, 1.1, "igual"),
             ("lampara_doble", 1.45, -.05, "igual")),
    "Esquina": (("escritorio", (.36, .72)), ("silla_oficina", .15, .75, "frente"),
                ("estanteria_zigzag", -1.45, -.15, "igual")),
    "Zócalo": (("aparador_espiga", (.50, .72)), ("sillon_rosa", -1.15, 1.3, "centro"),
               ("lampara_globo", 1.2, 0, "igual")),
}


def beside(scene, layer, left, front):
    """Point of the photograph at some metres from a piece, and the turns to align with it or to face its table."""
    _, floor = scene.reference_planes
    k = scene.intrinsics
    normal = np.cross(*(np.linalg.solve(k, floor.to_image[:, i]) for i in (0, 1)))
    origin = np.linalg.solve(k, floor.to_image[:, 2])
    rays = np.linalg.solve(k, np.column_stack((layer.footprint, np.ones(4))).T).T
    corners = rays * (normal @ origin / (rays @ normal))[:, None]
    right = corners[1] - corners[0]
    right /= np.linalg.norm(right)
    ahead = corners[0] - corners[3]
    ahead /= np.linalg.norm(ahead)
    unit = scene.camera_height_m
    centre = corners.mean(axis=0)
    point = centre + (-left * right + front * ahead) / unit
    look = centre + 1.2 * ahead / unit - point
    x, up = np.linalg.solve(k, floor.to_image[:, 0]), np.cross(ahead, right)
    x /= np.linalg.norm(x)
    y = np.cross(up, x)

    def turn(facing):
        side = np.cross(up, facing)
        return float(np.degrees(np.arctan2(side @ y, side @ x)))

    pixel = k @ point
    return tuple(map(float, pixel[:2] / pixel[2])), turn(ahead), turn(look)


def decorate(scene, layout):
    composition = Composition(scene)
    composition.hide_behind_objects()
    (name, wish), *others = layout
    first = composition.prepare_near(name, tuple(np.array(wish) * scene.image.shape[1::-1]), snap=True)
    composition.items.append(first)
    for name, left, front, direction in others:
        point, parallel, centre = beside(scene, first[1], left, front)
        try:
            composition.items.append(composition.prepare_near(
                name, point, angle={"centro": centre, "frente": parallel + 215}.get(direction, parallel),
                snap=direction == "pared"))
        except ValueError as error:
            print(f"  {name}: {error}", flush=True)
    return composition


def main():
    output = ROOT / "results/muebles-reales"
    output.mkdir(parents=True, exist_ok=True)
    scenes = load_gallery(ROOT)
    for room, layout in LAYOUTS.items():
        if room not in scenes:
            continue
        composition = decorate(scenes[room], layout)
        start = time.perf_counter()
        image = composition.render()
        print(f"{room}: {len(composition.items)}/{len(layout)} muebles, "
              f"dibujados en {time.perf_counter() - start:.2f} s", flush=True)
        pair = np.hstack((scenes[room].image, image))
        write_image(output / f"{room}.jpg", image)
        write_image(output / f"{room} - antes y después.jpg",
                    cv.resize(pair, None, fx=.6, fy=.6, interpolation=cv.INTER_AREA))


if __name__ == "__main__":
    main()
