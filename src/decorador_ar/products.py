"""Real products with textures and published dimensions (Amazon Berkeley Objects, CC BY 4.0)."""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import cv2 as cv
import numpy as np

FOLDER = Path(__file__).resolve().parents[2] / "assets/muebles"
# Used only when a scene does not say how high its camera was.
DEFAULT_CAMERA_HEIGHT = 1.5
SHADOW_PPM = 80
SHADOW_MARGIN = .45


def _read_catalog():
    path = FOLDER / "catalogo.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


CATALOG = _read_catalog()


@dataclass(frozen=True, eq=False)
class Mesh:
    """Triangles in metres. Origin at the centre of the base, Z up, front towards -Y."""
    points: np.ndarray
    normals: np.ndarray
    uv: np.ndarray
    faces: np.ndarray
    groups: np.ndarray
    materials: tuple     # one (colour, normal, metal-roughness) pyramid triple per group
    tangents: np.ndarray
    bitangents: np.ndarray


def _pyramid(image):
    levels = [image]
    while min(levels[-1].shape[:2]) > 8:
        levels.append(cv.pyrDown(levels[-1]))
    return tuple(levels)


def tangent_frame(points, uv, faces):
    """Directions of growing u and of upward v (glTF counts v downwards) for each triangle."""
    a, b, c = np.moveaxis(points[faces], 1, 0)
    ua, ub, uc = np.moveaxis(uv[faces], 1, 0)
    e1, e2, d1, d2 = b - a, c - a, ub - ua, uc - ua
    sign = np.sign(d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1])[:, None]
    tangent = sign * (e1 * d2[:, 1:] - e2 * d1[:, 1:])
    bitangent = -sign * (e2 * d1[:, :1] - e1 * d2[:, :1])
    return tuple(np.float32(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12))
                 for v in (tangent, bitangent))


@lru_cache(maxsize=None)
def load_mesh(name):
    if name not in CATALOG:
        raise ValueError(f"Producto desconocido: {name}.")
    with np.load(FOLDER / f"{name}.npz", allow_pickle=False) as data:
        points, uv, faces = data["points"], data["uv"], data["faces"]
        materials = tuple(
            tuple(_pyramid(cv.imdecode(data[f"{kind}{i}"], cv.IMREAD_COLOR))
                  for kind in ("color", "normal", "material"))
            for i in range(int(data["groups"].max()) + 1)
        )
        return Mesh(points, np.float32(data["normals"]) / 127, uv, faces, data["groups"],
                    materials, *tangent_frame(points, uv, faces))


@lru_cache(maxsize=None)
def contact_shadow(name):
    """Darkening of the floor around the product, seen from above.

    Each slab adds the outline of what lies below a height, blurred in proportion to
    that height: legs leave a narrow dark mark and a raised seat a wide faint one.
    """
    mesh = load_mesh(name)
    low = mesh.points[:, :2].min(axis=0) - SHADOW_MARGIN
    size = np.ceil((np.ptp(mesh.points[:, :2], axis=0) + 2 * SHADOW_MARGIN) * SHADOW_PPM).astype(int)
    flat = np.rint((mesh.points[:, :2] - low) * SHADOW_PPM).astype(np.int32)[mesh.faces]
    bottom = mesh.points[mesh.faces][:, :, 2].min(axis=1)
    light = np.ones(size[::-1], np.float32)
    for level, strength in ((.03, .48), (.15, .34), (.45, .32), (1.0, .12)):
        slab = np.zeros(size[::-1], np.uint8)
        for triangle in flat[bottom <= level]:
            cv.fillConvexPoly(slab, triangle, 1)
        light *= 1 - strength * cv.GaussianBlur(slab.astype(np.float32), (0, 0),
                                               max(1.2, .28 * level * SHADOW_PPM))
    return 1 - light, low


def draw_contact_shadow(image, receiver, name, unit, pose, camera):
    """Darken the visible floor under a product. ``unit`` is scene units per metre."""
    shadow, low = contact_shadow(name)
    rotation = cv.Rodrigues(pose.rotation)[0]
    to_floor = np.array([[unit / SHADOW_PPM, 0, unit * low[0]],
                         [0, unit / SHADOW_PPM, unit * low[1]], [0, 0, 1]])
    to_image = camera.matrix @ np.column_stack((rotation[:, :2], pose.translation.ravel())) @ to_floor
    warped = cv.warpPerspective(shadow, to_image, image.shape[1::-1])
    # The mask ends a few pixels before the wall. A soft edge avoids a jagged end of the shadow.
    warped *= cv.GaussianBlur(np.float32(receiver.astype(bool)), (0, 0), 2)
    y, x = np.nonzero(warped > .003)
    # Discard the mirrored copy of the plane behind the camera.
    ahead = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(to_image)[2] > 0
    y, x = y[ahead], x[ahead]
    image[y, x] = np.rint(image[y, x] * (1 - warped[y, x, None])).astype(np.uint8)


def label(name):
    entry = CATALOG[name]
    width, depth, height = (round(100 * v) for v in entry["medidas_m"])
    return f"{entry['titulo']} · {width}×{depth}×{height} cm"
