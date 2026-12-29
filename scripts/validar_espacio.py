"""Sample suggested centres and reproduce the Ventanal comparison.

    python scripts/validar_espacio.py        # todas las habitaciones
    python scripts/validar_espacio.py 0 4    # la primera de cuatro partes
"""
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from decorador_ar.gallery import PHOTOS, load_gallery
from decorador_ar.free_space import free_centers, paint_centers
from decorador_ar.composition import Composition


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
    models = ("sofa_mostaza", "estanteria_nogal", "aparador_nordico", "mueble_tv")
    placed = total = 0
    reasons = {}
    for name, scene in views.items():
        rng = np.random.default_rng([42, PHOTOS[name]])
        composition = Composition(scene)
        composition.hide_behind_objects()
        y, x = np.nonzero(scene.masks["floor"][0])
        for model in models:
            for i in rng.choice(len(y), 10, replace=False):
                total += 1
                try:
                    composition.prepare_near(model, (int(x[i]), int(y[i])), snap=True)
                    placed += 1
                except ValueError as error:
                    reason = str(error)
                    reason = "sin suelo libre" if reason.startswith("Solo") else reason
                    reasons[reason] = reasons.get(reason, 0) + 1
    print(reasons)
    print(f"Pegar a la pared: {placed}/{total} peticiones con sitio.")


def main():
    views = load_gallery(ROOT)
    if "Ventanal" not in views:
        raise SystemExit("Ejecuta primero scripts/preparar_galeria.py")
    if len(sys.argv) == 3:
        part, parts = map(int, sys.argv[1:])
        views = {name: views[name] for name in list(views)[part::parts]}
    total = failures = covered = 0
    for name, scene in views.items():
        rng = np.random.default_rng([42, PHOTOS[name]])
        comp = Composition(scene)
        comp.hide_behind_objects()
        for model, scale, angle in [("sofa", 1.25, 0), ("estanteria", 1, 35), ("silla", 1, -90)]:
            y, x = np.nonzero(comp.free_centers(model, scale, angle))
            for i in rng.choice(len(y), min(len(y), 10), replace=False):
                total += 1
                anchor = (int(x[i]), int(y[i]))
                try:
                    comp.prepare("floor", model, anchor, scale=scale, angle=angle)
                except ValueError as exc:
                    if "oculto" in str(exc):  # free floor, but the piece would hardly be seen
                        covered += 1
                        continue
                    failures += 1
                    print(name, model, anchor, exc)
    if "Ventanal" in views:
        compare(views["Ventanal"], ROOT / "results/espacio")
    print(f"{len(views)} habitaciones. {total - failures - covered}/{total} centros aceptados, {covered} casi ocultos.")
    snapped(views)
    if failures or not total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
