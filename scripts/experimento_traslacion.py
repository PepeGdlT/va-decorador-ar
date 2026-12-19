"""Experimento de traslación: llevar un cuadro de una foto a otra tomada desde OTRO punto.

Usa pares de panoramas ZInD de la misma habitación cuya pose relativa es conocida
(floor_plan_transformation). La posición "real" del cuadro en la segunda foto se
calcula con esa pose (referencia geométrica) y se compara con tres estimaciones:

  1. giro_sin_traslacion: H = K R_b R_a^T K^-1 (lo que valdría si la cámara solo girase)
  2. orb_global:          ORB + RANSAC sobre toda la imagen (mezcla planos distintos)
  3. orb_pared:           ORB + RANSAC solo con puntos de la pared elegida (plano único)
  4. sift_pose_plano:     SIFT + matriz esencial (RANSAC) -> R, t; escala con la geometría
                          de la habitación vista en A; homografía inducida por la pared
                          H = K (R + t n^T / d) K^-1
  5. pnp_profundidad: profundidad monocular en A (corregida por la focal) + SIFT + PnP con
                      RANSAC -> R, t métricos; el cuadro se apoya en el plano estimado de la
                      pared. No usa la geometría anotada de ninguna de las dos vistas.

Uso (desde la raíz del repo):
    python scripts/experimento_traslacion.py --masks segformer   # con la red del proyecto
    python scripts/experimento_traslacion.py --masks layout      # máscaras del plano anotado
Escribe results/traslacion-<masks>/traslacion.csv y una figura por par.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decorador_ar.depth import estimate_depth, focal_correction  # noqa: E402
from decorador_ar.image_io import read_image  # noqa: E402
from decorador_ar.panorama import (EXTRA_VIEWS, FURNITURE_VIEWS, SUPPORT_VIEWS,  # noqa: E402
                                   ZIND_VIEWS, ZindLayout, prepare_zind_sample, view_camera)
from decorador_ar.placement import composite, default_asset  # noqa: E402
from decorador_ar.planes import fit_plane, pixel_rays  # noqa: E402
from decorador_ar.rectification import project  # noqa: E402

# Pares de vistas tomadas desde dos posiciones distintas de la misma habitación.
PAIRS = (("cocina_01", "cocina_02"), ("comedor_01", "comedor_02"),
         ("bonus_02", "bonus_03"), ("bonus_01", "bonus_03"),
         ("salon_01", "salon_03"), ("salon_03", "pasillo_01"), ("salon_01", "pasillo_01"),
         ("dormitorio_01", "dormitorio_03"), ("dormitorio_04", "pasillo_02"))
ALL_VIEWS = (*ZIND_VIEWS, *FURNITURE_VIEWS, *SUPPORT_VIEWS, *EXTRA_VIEWS)
SIZE = (960, 720)


class View:
    def __init__(self, layout, name):
        self.name = name
        source, yaw, pitch = layout.views[f"{name}.jpg"]
        self.pano = layout.panoramas[f"panos/{source}"]
        focal, cx, cy, self.rotation = view_camera(yaw, pitch)
        self.K = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
        self.camera = np.array([[focal, 0, cx], [0, -focal, cy], [0, 0, 1]]) @ self.rotation.T
        self.planes = layout.planes(f"{name}.jpg")
        self.image = read_image(ROOT / "data/processed/zind-rectified" / f"{name}.jpg")
        t = self.pano["floor_plan_transformation"]
        th = np.deg2rad(t["rotation"])
        self.R2 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        self.s, self.t = t["scale"], np.asarray(t["translation"])

    # ZInD: global = R (s * v) + t, con v = (-x, z) del sistema de cámara del proyecto.
    def to_global(self, X):
        v = np.column_stack((-X[:, 0], X[:, 2]))
        g = (self.s * v) @ self.R2.T + self.t
        return np.column_stack((g, X[:, 1]))

    def from_global(self, G):
        v = ((G[:, :2] - self.t) @ self.R2) / self.s
        return np.column_stack((-v[:, 0], G[:, 2], v[:, 1]))

    def pixels(self, X):
        q = X @ self.camera.T
        return q[:, :2] / q[:, 2:3], q[:, 2]

    def layout_hit(self, pixels):
        """Distancia horizontal a la que el rayo de cada píxel choca con el contorno anotado."""
        v = np.asarray(self.pano["layout_visible"]["vertices"], float)
        poly = np.column_stack((-v[:, 0], v[:, 1]))
        rays = np.column_stack(((pixels[:, 0] - self.K[0, 2]) / self.K[0, 0],
                                -(pixels[:, 1] - self.K[1, 2]) / self.K[0, 0],
                                np.ones(len(pixels)))) @ self.rotation.T
        best = np.full(len(pixels), np.inf)
        for a, b in zip(poly, np.roll(poly, -1, 0)):
            e = b - a
            den = rays[:, 0] * e[1] - rays[:, 2] * e[0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (a[0] * e[1] - a[1] * e[0]) / den
                s = (a[0] * rays[:, 2] - a[1] * rays[:, 0]) / den
            ok = (t > 0) & (s >= 0) & (s <= 1)
            best = np.where(ok & (t < best), t, best)
        return best * np.hypot(rays[:, 0], rays[:, 2]), rays


def layout_masks(view):
    W, H = SIZE
    x, y = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    dist, rays = view.layout_hit(np.column_stack((x.ravel(), y.ravel())))
    horiz = np.hypot(rays[:, 0], rays[:, 2])
    height = dist / horiz * rays[:, 1]
    h = view.pano["camera_height"]
    ceil = view.pano["ceiling_height"] - h
    finite = np.isfinite(dist)
    floor = finite & (height < -h)
    wall = finite & ~floor & (height <= ceil)
    return wall.reshape(H, W), floor.reshape(H, W)


def wall_points(plane, camera, uv):
    M = np.linalg.inv(camera) @ plane.to_image
    return np.column_stack((uv, np.ones(len(uv)))) @ M.T


def choose_picture(a, b):
    """Pared de A con más puntos visibles también (y sin oclusión) desde B."""
    best = None
    W, H = SIZE
    for wall, _ in a.planes:
        u, v = np.meshgrid(np.linspace(.1, .9, 17) * wall.width, np.linspace(.15, .7, 9) * wall.height)
        uv = np.column_stack((u.ravel(), v.ravel()))
        X = wall_points(wall, a.camera, uv)
        pa, da = a.pixels(X)
        Xb = b.from_global(a.to_global(X))
        pb, db = b.pixels(Xb)
        inside = lambda p, d: (d > 0) & np.all((p >= 20) & (p < [W - 20, H - 20]), axis=1)
        ok = inside(pa, da) & inside(pb, db)
        if ok.any():
            hit, _ = b.layout_hit(pb[ok])
            ok[np.flatnonzero(ok)] = np.abs(hit - np.hypot(Xb[ok, 0], Xb[ok, 2])) < .03 * hit
        if best is None or ok.sum() > best[0]:
            best = (int(ok.sum()), wall, uv[ok])
    if best is None or best[0] < 6:
        return None
    _, wall, good = best
    centre = np.median(good, axis=0)
    w, h = .45, .32  # unidades de altura de cámara
    flat = centre + np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2
    X = wall_points(wall, a.camera, flat)
    quad_a, _ = a.pixels(X)
    quad_b, _ = b.pixels(b.from_global(a.to_global(X)))
    return wall, quad_a, quad_b


def orb_homography(a_img, b_img, mask_a=None, mask_b=None, region_a=None):
    orb = cv.ORB_create(nfeatures=3000)
    ka, da = orb.detectAndCompute(cv.cvtColor(a_img, cv.COLOR_BGR2GRAY), mask_a)
    kb, db = orb.detectAndCompute(cv.cvtColor(b_img, cv.COLOR_BGR2GRAY), mask_b)
    if da is None or db is None or len(da) < 4 or len(db) < 4:
        return None, 0, 0
    matches = [p[0] for p in cv.BFMatcher(cv.NORM_HAMMING).knnMatch(da, db, k=2)
               if len(p) == 2 and p[0].distance < .8 * p[1].distance]
    if region_a is not None:
        matches = [m for m in matches
                   if cv.pointPolygonTest(region_a, ka[m.queryIdx].pt, False) >= 0]
    if len(matches) < 4:
        return None, len(matches), 0
    src = np.float32([ka[m.queryIdx].pt for m in matches])
    dst = np.float32([kb[m.trainIdx].pt for m in matches])
    cv.setRNGSeed(42)
    H, inl = cv.findHomography(src, dst, cv.RANSAC, 3.0)
    return H, len(matches), int(inl.sum()) if inl is not None else 0


F = np.diag([1., -1., 1.])


def pose_plane_homography(a, b, wall, wall_mask_a, floor_mask_a):
    """Relative pose from the essential matrix, scaled with A's room geometry."""
    sift = cv.SIFT_create(nfeatures=4000)
    ka, da = sift.detectAndCompute(cv.cvtColor(a.image, cv.COLOR_BGR2GRAY), None)
    kb, db = sift.detectAndCompute(cv.cvtColor(b.image, cv.COLOR_BGR2GRAY), None)
    if da is None or db is None:
        return None, 0, 0
    matches = [p[0] for p in cv.BFMatcher(cv.NORM_L2).knnMatch(da, db, k=2)
               if len(p) == 2 and p[0].distance < .75 * p[1].distance]
    if len(matches) < 8:
        return None, len(matches), 0
    pa = np.float64([ka[m.queryIdx].pt for m in matches])
    pb = np.float64([kb[m.trainIdx].pt for m in matches])
    cv.setRNGSeed(42)
    E, inl = cv.findEssentialMat(pa, pb, a.K, method=cv.RANSAC, prob=.999, threshold=1.0)
    if E is None or E.shape != (3, 3):
        return None, len(matches), 0
    n_inl, R, t, pose_mask = cv.recoverPose(E, pa, pb, a.K, mask=inl.copy())
    good = pose_mask.ravel() > 0
    if good.sum() < 8:
        return None, len(matches), int(good.sum())
    P1 = a.K @ np.hstack((np.eye(3), np.zeros((3, 1))))
    P2 = a.K @ np.hstack((R, t))
    Xh = cv.triangulatePoints(P1, P2, pa[good].T, pb[good].T)
    X = (Xh[:3] / Xh[3]).T                      # cámara A (OpenCV), escala desconocida
    est = np.linalg.norm(X, axis=1)
    px = pa[good].astype(int)
    on_room = wall_mask_a[px[:, 1], px[:, 0]] | floor_mask_a[px[:, 1], px[:, 0]]
    hit, rays = a.layout_hit(pa[good])
    true = hit / np.hypot(rays[:, 0], rays[:, 2]) * np.linalg.norm(rays, axis=1)
    use = on_room & np.isfinite(true) & (X[:, 2] > 0)
    floor_px = floor_mask_a[px[:, 1], px[:, 0]]
    # Puntos del suelo: altura conocida (altura de cámara = 1) -> escala.
    if use.sum() < 3:
        return None, len(matches), int(good.sum())
    scale = float(np.median(true[use] / est[use]))
    # Plano de la pared en coordenadas OpenCV de la cámara A.
    M = np.linalg.inv(a.camera) @ wall.to_image
    pts = np.column_stack(([0, wall.width, 0], [0, 0, wall.height], [1, 1, 1])) @ M.T
    cv_pts = pts @ (F @ a.rotation.T).T
    n = np.cross(cv_pts[1] - cv_pts[0], cv_pts[2] - cv_pts[0]); n /= np.linalg.norm(n)
    d = float(n @ cv_pts[0])
    H = b.K @ (R + scale * t.reshape(3, 1) @ n.reshape(1, 3) / d) @ np.linalg.inv(a.K)
    return H, len(matches), int(good.sum())


def pnp_depth(a, b, depth, quad_a):
    """Metric pose from A's monocular depth, then move the picture through its wall plane."""
    sift = cv.SIFT_create(nfeatures=4000)
    ka, da = sift.detectAndCompute(cv.cvtColor(a.image, cv.COLOR_BGR2GRAY), None)
    kb, db = sift.detectAndCompute(cv.cvtColor(b.image, cv.COLOR_BGR2GRAY), None)
    if da is None or db is None:
        return None, 0, 0
    matches = [p[0] for p in cv.BFMatcher(cv.NORM_L2).knnMatch(da, db, k=2)
               if len(p) == 2 and p[0].distance < .8 * p[1].distance]
    if len(matches) < 6:
        return None, len(matches), 0
    pa = np.float64([ka[m.queryIdx].pt for m in matches])
    pb = np.float64([kb[m.trainIdx].pt for m in matches])
    x, y = np.rint(pa).astype(int).T
    points = pixel_rays(pa, a.K) * depth[y, x, None]
    cv.setRNGSeed(42)
    ok, rvec, tvec, inliers = cv.solvePnPRansac(points, pb, a.K, None, reprojectionError=6.,
                                                iterationsCount=2000, flags=cv.SOLVEPNP_EPNP)
    count = 0 if inliers is None else len(inliers)
    if not ok or count < 6:
        return None, len(matches), count
    # Plane of the depth under the picture: that is where the picture hangs.
    region = cv.fillConvexPoly(np.zeros(depth.shape, np.uint8), np.int32(quad_a), 1)
    v, u = np.nonzero(region)
    wall = pixel_rays(np.column_stack((u, v)), a.K) * depth[v, u, None]
    normal, offset = fit_plane(wall)
    rays = pixel_rays(quad_a, a.K)
    corners = rays * (-offset / (rays @ normal))[:, None]
    moved = corners @ cv.Rodrigues(rvec)[0].T + tvec.ravel()
    if np.any(moved[:, 2] <= .05):
        return None, len(matches), count
    projected = moved @ b.K.T
    H = cv.getPerspectiveTransform(np.float32(quad_a),
                                   np.float32(projected[:, :2] / projected[:, 2:]))
    return H, len(matches), count


def visible_wall_polygon(wall, view):
    corners = np.array([[0, 0], [wall.width, 0], [wall.width, wall.height], [0, wall.height]])
    # Recorte en el plano de la pared antes de proyectar, para evitar el horizonte.
    uv = np.array([[x, y] for x in np.linspace(0, wall.width, 40) for y in np.linspace(0, wall.height, 20)])
    X = wall_points(wall, view.camera, uv)
    p, d = view.pixels(X)
    ok = (d > 0) & np.all((p >= 0) & (p < SIZE), axis=1)
    if ok.sum() < 3:
        return None
    return cv.convexHull(p[ok].astype(np.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--masks", choices=("segformer", "layout"), default="segformer")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or ROOT / "results" / f"traslacion-{args.masks}"
    out.mkdir(parents=True, exist_ok=True)
    prepare_zind_sample(ROOT, views=ALL_VIEWS)
    layout = ZindLayout(ROOT)
    segmenter = None
    if args.masks == "segformer":
        from decorador_ar.photo import Segmenter
        segmenter = Segmenter()

    def masks(view):
        if segmenter is None:
            return layout_masks(view)
        m = segmenter.predict(view.image)
        return m["wall"][0], m["floor"][0]

    art = default_asset("wall", read_image)
    rows = []
    for name_a, name_b in PAIRS:
        a, b = View(layout, name_a), View(layout, name_b)
        baseline = np.linalg.norm(a.to_global(np.zeros((1, 3)))[0, :2] - b.to_global(np.zeros((1, 3)))[0, :2]) / a.s
        choice = choose_picture(a, b)
        if choice is None:
            print(f"{name_a}->{name_b}: sin pared común visible")
            continue
        wall, quad_a, quad_b = choice
        wall_a, _ = masks(a)
        wall_b, _ = masks(b)
        region = visible_wall_polygon(wall, a)
        Rrel = (np.diag([1, -1, 1]) @ b.rotation.T @ a.rotation @ np.diag([1, -1, 1]))
        # Las dos vistas tienen giros distintos de panorama además de su yaw/pitch.
        dth = np.deg2rad(b.pano["floor_plan_transformation"]["rotation"] - a.pano["floor_plan_transformation"]["rotation"])
        Ry = np.array([[np.cos(dth), 0, -np.sin(dth)], [0, 1, 0], [np.sin(dth), 0, np.cos(dth)]])
        Rrel = np.diag([1, -1, 1]) @ b.rotation.T @ Ry @ a.rotation @ np.diag([1, -1, 1])
        estimates = {"giro_sin_traslacion": (b.K @ Rrel @ np.linalg.inv(a.K), None, None)}
        Hg, mg, ig = orb_homography(a.image, b.image)
        estimates["orb_global"] = (Hg, mg, ig)
        Hw, mw, iw = orb_homography(a.image, b.image, wall_a.astype(np.uint8) * 255,
                                    wall_b.astype(np.uint8) * 255, region)
        estimates["orb_pared"] = (Hw, mw, iw)
        _, floor_a = masks(a)
        estimates["sift_pose_plano"] = pose_plane_homography(a, b, wall, wall_a, floor_a)
        depth_a = estimate_depth(a.image) * focal_correction(a.K, a.image.shape)
        estimates["pnp_profundidad"] = pnp_depth(a, b, depth_a, quad_a)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
        shown_a = a.image.copy()
        composite(shown_a, art, quad_a.astype(np.float32), np.ones(SIZE[::-1], bool), "wall")
        axes[0].imshow(shown_a[:, :, ::-1]); axes[0].set_title(f"{name_a}: cuadro colocado")
        axes[1].imshow(b.image[:, :, ::-1]); axes[1].set_title(f"{name_b}: otra posición (~{baseline:.2f} alt. cámara)")
        axes[1].plot(*quad_b[[0, 1, 2, 3, 0]].T, "c-", lw=3, label="referencia (pose ZInD)")
        styles = {"giro_sin_traslacion": "r:", "orb_global": "m--", "orb_pared": "y-", "sift_pose_plano": "g-", "pnp_profundidad": "b-"}
        for method, (H, m, i) in estimates.items():
            err = None
            if H is not None:
                moved = project(H, quad_a)
                err = float(np.linalg.norm(moved - quad_b, axis=1).mean())
                axes[1].plot(*moved[[0, 1, 2, 3, 0]].T, styles[method], lw=2, label=f"{method}: {err:.1f}px")
            rows.append({"par": f"{name_a}->{name_b}", "baseline_alt_camara": round(baseline, 3),
                         "metodo": method, "matches": m, "inliers": i,
                         "error_medio_esquinas_px": None if err is None else round(err, 2),
                         "mascaras": args.masks})
            print(rows[-1])
        for ax in axes:
            ax.set_xlim(0, SIZE[0]); ax.set_ylim(SIZE[1], 0); ax.axis("off")
        axes[1].legend(loc="lower left", fontsize=8)
        fig.savefig(out / f"traslacion_{name_a}_{name_b}.png", dpi=120)
        plt.close(fig)
    with (out / "traslacion.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    print("Resultados en", out)


if __name__ == "__main__":
    main()
