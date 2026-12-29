"""High resolution photos for visual inspection only. Focal length is approximate."""

import cv2 as cv
import numpy as np
from .image_io import read_image
from .notebook_workflow import Scene
from .planes import anchors, fit_room, room_planes, vertical_direction
from .manhattan import align_room, horizontal_axes
from .raised_surfaces import sharp_units
from .rectification import select_wall

PHOTOS = {
    "Luz natural": 8583903,
    "Ventanal": 39383570,
    "Roble": 3935327,
    "Galería": 8146320,
    "Estudio": 8146330,
    "Parqué": 7027845,
    "Patio": 7028101,
    "Terraza": 8146213,
    "Marfil": 35493911,
    "Ático": 7031603,
    "Salón abierto": 19878541,
    "Comedor": 19889118,
    "Doble altura": 6587824,
    "Arena": 8092165,
    "Loft": 35430098,
    "Salón blanco": 30211356,
    "Salón amplio": 35419464,
    "Salón moderno": 30211378,
    "Palacete": 8143678,
    "Chimenea": 8143679,
    "Comedor clásico": 8143700,
}


def _wall_anchor(pairs, mask, anchor):
    """Keep the stored anchor if it lies on a fitted wall. Otherwise take the inmost pixel that does."""
    try:
        select_wall(pairs, anchor)
        return anchor
    except ValueError:
        pass
    distance = cv.distanceTransform(np.pad(np.uint8(mask), 1), cv.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.mgrid[20:mask.shape[0]:40, 20:mask.shape[1]:40].reshape(2, -1)
    for index in np.argsort(-distance[y, x]):
        point = int(x[index]), int(y[index])
        try:
            select_wall(pairs, point)
            return point
        except ValueError:
            continue
    return anchor


def load_gallery(root):
    scenes = {}
    for title, photo in PHOTOS.items():
        path = root / f"data/raw/interiores/{photo}.jpg"
        cache = root / f"data/processed/interiores/{photo}.npz"
        if not path.exists() or not cache.exists():
            continue
        image = read_image(path)
        h, w = image.shape[:2]
        with np.load(cache) as data:
            masks = {
                key: (
                    cv.resize(data[key], (w, h), interpolation=cv.INTER_NEAREST) > 0,
                    None,
                )
                for key in ("floor", "wall")
            }
            masks["support"] = (
                cv.resize(data["support"], (w, h), interpolation=cv.INTER_NEAREST) > 0
            )
            if "openings" in data:
                masks["openings"] = cv.resize(data["openings"], (w, h), interpolation=cv.INTER_NEAREST) > 0
            depth = cv.resize(data["depth"], (w, h))
            k = data["k"]
            planes = data["planes"]
            camera_height = float(data["camera_height"]) if "camera_height" in data else None
            wall_anchor, floor_anchor = data["anchors"]
        from .rectification import Plane

        pairs = [
            tuple(Plane(p[:9].reshape(3, 3), float(p[9]), float(p[10])) for p in pair)
            for pair in planes
        ]
        scenes[title] = Scene(
            image,
            masks,
            pairs,
            _wall_anchor(pairs, masks["wall"][0], tuple(map(int, wall_anchor))),
            tuple(map(int, floor_anchor)),
            0.4,
            k,
            depth_units=depth,
            camera_height_m=camera_height,
        )
        sharp = root / f"data/processed/interiores/{photo}.pro.npz"
        if sharp.exists():
            with np.load(sharp) as data:
                detail = data["depth"].astype(np.float32)
            scenes[title].occluder_units = sharp_units(scenes[title], detail)
    return scenes


def add_openings(image, segmenter, cache):
    """Complete a photo processed before windows, doors and screens were kept."""
    small = cv.resize(image, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
    with np.load(cache) as stored:
        data = dict(stored)
    masks = segmenter.predict(small, supports=True)
    np.savez_compressed(cache, **data, openings=np.uint8(masks["openings"]))


def prepare_photo(image, segmenter, cache):
    from .depth import estimate_depth, focal_correction

    h, w = image.shape[:2]
    small = cv.resize(image, (w // 2, h // 2), interpolation=cv.INTER_AREA)
    sh, sw = small.shape[:2]
    k = np.array([[0.62 * w, 0, (w - 1) / 2], [0, 0.62 * w, (h - 1) / 2], [0, 0, 1.0]])
    transform = np.array(
        [[sw / w, 0, (sw / w - 1) / 2], [0, sh / h, (sh / h - 1) / 2], [0, 0, 1.0]]
    )
    low = transform @ k
    masks = segmenter.predict(small, supports=True)
    wall, floor = masks["wall"][0], masks["floor"][0]
    depth = estimate_depth(small) * focal_correction(low, small.shape)
    room = fit_room(depth, low, floor, wall, up=vertical_direction(small, low))
    room = align_room(room, horizontal_axes(small, low, room.up), low, depth)
    pairs = room_planes(room, k)
    planes = np.array(
        [[np.r_[p.to_image.ravel(), p.width, p.height] for p in pair] for pair in pairs]
    )
    centers = np.rint(
        (np.array(anchors(room, wall, floor)) + 0.5) * [w / sw, h / sh] - 0.5
    )
    np.savez_compressed(
        cache,
        wall=np.uint8(wall),
        floor=np.uint8(floor),
        support=np.uint8(masks["support"]),
        openings=np.uint8(masks["openings"]),
        depth=np.float32(depth / room.camera_height),
        camera_height=room.camera_height,
        k=k,
        planes=planes,
        anchors=centers,
    )
