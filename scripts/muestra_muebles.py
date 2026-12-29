"""Decora la galería con productos reales, colocados en el espacio libre detectado."""
from pathlib import Path
import sys
import time

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from decorador_ar.composition import Composition  # noqa: E402
from decorador_ar.free_space import free_centers  # noqa: E402
from decorador_ar.gallery import load_gallery  # noqa: E402
from decorador_ar.image_io import write_image  # noqa: E402

# Habitación: (mueble, punto deseado en fracción de la foto, giro respecto a la pared de referencia)
LAYOUTS = {
    "Ventanal": (("sofa_mostaza", (.40, .68), -90), ("mesa_centro_redonda", (.42, .82), -90),
                 ("lampara_tripode", (.21, .69), 0), ("sillon_madera", (.72, .82), -20)),
    "Marfil": (("sofa_azul", (.38, .69), 90), ("mesa_centro", (.38, .85), 90),
               ("estanteria_nogal", (.64, .68), 90)),
    "Luz natural": (("aparador_nordico", (.38, .73), 0), ("sillon_petroleo", (.72, .82), -45),
                    ("lampara_tripode", (.58, .70), 0)),
    "Ático": (("sofa_cuero", (.27, .74), 90), ("mesa_centro_redonda", (.36, .86), 90),
              ("estanteria_blanca", (.70, .74), 0)),
    "Roble": (("mesa_comedor", (.50, .82), 0), ("silla_tapizada", (.30, .82), 90),
              ("silla_tapizada", (.70, .82), -90), ("mueble_tv", (.72, .70), 0)),
    "Estudio": (("sofa_gris", (.42, .72), 0), ("mesa_centro", (.40, .88), 0),
                ("lampara_tripode", (.60, .74), 0)),
}


def decorate(scene, layout):
    composition = Composition(scene)
    for name, wish, angle in layout:
        mask = free_centers(scene, composition.items, name, 1., angle)
        y, x = np.nonzero(mask)
        if not len(x):
            print(f"  {name}: no cabe", flush=True)
            continue
        target = np.array(wish) * scene.image.shape[1::-1]
        for i in np.argsort(np.hypot(x - target[0], y - target[1]))[::200][:20]:
            try:
                composition.add("floor", name, (int(x[i]), int(y[i])), angle=angle)
                break
            except ValueError as error:
                reason = error
        else:
            print(f"  {name}: {reason}", flush=True)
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
