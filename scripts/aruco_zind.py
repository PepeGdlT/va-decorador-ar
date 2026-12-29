"""Ensayo con marcador proyectado. Las anotaciones solo generan el estímulo y la referencia."""

import csv
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluar_planos import (
    VIEWS,
    ZindLayout,
    prepare_zind_sample,
    zind_depth,
    zind_truth,
)
from scripts.evaluar_aruco import evaluate, summarize
from decorador_ar.depth import estimate_depth, focal_correction
from decorador_ar.geometry import Camera
from decorador_ar.image_io import read_image, write_image
from decorador_ar.marker import MarkerDetector, marker_image
from decorador_ar.photo import Segmenter
from decorador_ar.planes import plausible_scale
from decorador_ar.rectification import project

SIDE = 0.17
UNIT = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)


def place(planes, hit, mask, metres):
    """Centro con mayor margen en pared segmentada y anotada. Sin filtrar por éxito."""
    best = None
    for i, (plane, _) in enumerate(planes):
        allowed = (hit == i) & mask
        if allowed.sum() < 400:
            continue
        dist = cv.distanceTransform(np.pad(allowed.astype("uint8"), 1), cv.DIST_L2, 5)[
            1:-1, 1:-1
        ]
        for _ in range(12):
            _, margin, _, center = cv.minMaxLoc(dist)
            if margin < 10 or (best and margin <= best[0]):
                break
            uv = plane.coordinates([center])[0]
            offsets = UNIT * SIDE / (2 * metres)
            border = uv + offsets * 1.25
            quad = project(plane.to_image, border)
            if (
                np.all(border >= 0)
                and np.all(border <= [plane.width, plane.height])
                and np.max(np.linalg.norm(quad - center, axis=1)) < 0.95 * margin
                and cv.contourArea(np.float32(quad), oriented=True) > 0
            ):
                best = margin, i, quad, project(plane.to_image, uv + offsets)
                break
            cv.circle(dist, center, int(margin * 0.6), 0, -1)
    if not best:
        raise ValueError("Sin espacio despejado para la hoja")
    return best[1:]


def render(image, quad):
    """Rasteriza un identificador exacto, con sobremuestreo local y borde blanco."""
    marker = marker_image(0, 480)
    x, y, w, h = cv.boundingRect(np.float32(quad))
    out = image.copy()
    patch = out[y : y + h, x : x + w]
    src = (UNIT + 1) * len(marker) / 2 - 0.5
    dst = (quad - [x, y] + 0.5) * 4 - 0.5
    transform = cv.getPerspectiveTransform(np.float32(src), np.float32(dst))
    high = cv.resize(patch, (4 * w, 4 * h), interpolation=cv.INTER_NEAREST)
    gray = cv.warpPerspective(marker, transform, (4 * w, 4 * h), borderValue=128)
    inside = (
        cv.warpPerspective(np.full_like(marker, 255), transform, (4 * w, 4 * h)) > 127
    )
    high[inside] = gray[inside, None]
    patch[:] = cv.resize(high, (w, h), interpolation=cv.INTER_AREA)
    return out


def sensitivity(rows):
    """Evaluate the same paired observations. Never discard an extreme error."""
    lines = ["Control exploratorio en ZInD (media / mediana en cm)"]
    for key in ("altura", "pared"):
        pairs = [
            r
            for r in rows
            if r.get("factor") is not None
            and all(f"error_{key}_{mode}_cm" in r for mode in ("con", "sin"))
        ]
        if not pairs:
            continue
        for limit in (1.25, 1.5, 2.0, 3.0):
            accepted = [plausible_scale(float(r["factor"]), limit) for r in pairs]
            errors = [
                float(r[f"error_{key}_{'con' if ok else 'sin'}_cm"])
                for r, ok in zip(pairs, accepted)
            ]
            lines.append(
                f"{key} límite {limit:g}, escala aplicada {sum(accepted)}/{len(pairs)}: "
                f"{np.mean(errors):.2f} / {np.median(errors):.2f}"
            )
    return "\n".join(lines)


def main():
    out = ROOT / "results/aruco-zind"
    out.mkdir(parents=True, exist_ok=True)
    prepare_zind_sample(ROOT, views=VIEWS)
    model = Segmenter()
    layout = ZindLayout(ROOT)
    rows = []
    for *_, name in VIEWS:
        row = dict(foto=name)
        rows.append(row)
        image = read_image(ROOT / "data/processed/zind-rectified" / name)
        k, walls, up, metres = zind_truth(layout, name)
        _, hit = zind_depth(k, walls, up, image.shape[:2])
        try:
            index, quad, black = place(
                layout.planes(name), hit, model.predict(image)["wall"][0], metres
            )
        except ValueError as error:
            row["exclusion"] = str(error)
            print(name, error, flush=True)
            continue
        marked = render(image, quad)
        write_image(out / (Path(name).stem + "_entrada.png"), marked)
        corners = MarkerDetector(0).detect(marked)
        row.update(
            altura_real_cm=100 * metres,
            pared_real_cm=100 * walls[index][1] * metres,
            lado_min_px=np.linalg.norm(black - np.roll(black, 1, axis=0), axis=1).min(),
            detectado=corners is not None,
        )
        if corners is not None:
            row["esquinas_px"] = np.linalg.norm(corners - black, axis=1).mean()
        cam = Camera(k, np.zeros(5), marked.shape[1::-1])
        depth = estimate_depth(marked) * focal_correction(k, marked.shape)
        evaluate(marked, cam, model.predict(marked), depth, SIDE, row, out)
        print(name, row["detectado"], row.get("fallo_con", ""), flush=True)
    summary = (
        f"ZInD con marcador proyectado. ArUco virtual de {SIDE * 100:g} cm. "
        f"Detectados {sum(bool(r.get('detectado')) for r in rows)} de "
        f"{sum('detectado' in r for r in rows)} insertados.\n" + summarize(rows)
    )
    summary += "\n" + sensitivity(rows)
    with (out / "comparacion.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            delimiter=";",
        )
        writer.writeheader()
        writer.writerows(rows)
    (out / "resumen.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
