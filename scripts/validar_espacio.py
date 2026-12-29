"""Sample suggested centres and reproduce the Ventanal comparison."""
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from decorador_ar.gallery import load_gallery
from decorador_ar.free_space import free_centers, paint_centers
from decorador_ar.composition import Composition
from decorador_ar.wall_snap import against_wall


def compare(scene, out):
    comp = Composition(scene)

    def view(model):
        centers = free_centers(scene, comp.items, model, 1.5, -90)
        return cv.resize(paint_centers(comp.render(), centers), (470, 314),
                         interpolation=cv.INTER_AREA)

    chair, sofa = view("silla"), view("sofa")
    comp.add("floor", "sofa", (835, 814), scale=1.5, angle=-90)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ventanal.jpg").write_bytes(
        cv.imencode(".jpg", np.hstack([chair, sofa, view("sofa")]))[1].tobytes()
    )


def snapped(views):
    """Ask for a wall placement at ten random floor points per room and model."""
    rng = np.random.default_rng(42)
    models = ("sofa_mostaza", "estanteria_nogal", "aparador_nordico", "mueble_tv")
    placed = total = 0
    for scene in views.values():
        y, x = np.nonzero(scene.masks["floor"][0])
        for model in models:
            for i in rng.choice(len(y), 10, replace=False):
                total += 1
                try:
                    point, angle = against_wall(scene, model, (int(x[i]), int(y[i])))
                    Composition(scene).prepare("floor", model, point, angle=angle)
                    placed += 1
                except ValueError:
                    pass
    print(f"Pegar a la pared: {placed}/{total} peticiones con sitio.")


def main():
    views = load_gallery(ROOT)
    if "Ventanal" not in views:
        raise SystemExit("Ejecuta primero scripts/preparar_galeria.py")
    rng = np.random.default_rng(42)
    total = failures = 0
    for name, scene in views.items():
        comp = Composition(scene)
        for model, scale, angle in [("sofa", 1.25, 0), ("estanteria", 1, 35), ("silla", 1, -90)]:
            y, x = np.nonzero(free_centers(scene, [], model, scale, angle))
            for i in rng.choice(len(y), min(len(y), 10), replace=False):
                total += 1
                anchor = (int(x[i]), int(y[i]))
                try:
                    comp.prepare("floor", model, anchor, scale=scale, angle=angle)
                except ValueError as exc:
                    failures += 1
                    print(name, model, anchor, exc)
    compare(views["Ventanal"], ROOT / "results/espacio")
    print(f"{len(views)} habitaciones. {total-failures}/{total} centros aceptados.")
    snapped(views)
    if failures or not total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
