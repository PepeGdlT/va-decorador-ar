"""Turn an arbitrary photograph into an editor scene, without annotations."""
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from .depth import estimate_depth, focal_correction
from .geometry import Camera
from .image_io import read_image
from .notebook_workflow import Scene
from .planes import plausible_scale
from .planes import anchors, fit_room, marker_scale, room_planes, vertical_direction

MAX_SIDE = 960


def exif_intrinsics(path, size):
    """Pinhole matrix from the 35 mm equivalent focal length stored by phones.

    shortcut: assumes a centred principal point and no distortion; calibrate with
    the chessboard (``decorador_ar calibrate``) when metric accuracy matters.
    """
    with Image.open(path) as picture:
        focal35 = picture.getexif().get_ifd(0x8769).get(41989)
    if not focal35:
        raise ValueError(f"{Path(path).name} no indica su focal. Pasa una calibración .npz.")
    width, height = size
    focal = float(focal35) * np.hypot(width, height) / np.hypot(36, 24)
    return np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])


def load_photo(path, calibration=None):
    """Return the image reduced to MAX_SIDE and its pinhole camera."""
    image = read_image(path)
    size = image.shape[1::-1]
    if calibration is None:
        matrix = exif_intrinsics(path, size)
    else:
        camera = Camera.load(calibration)
        if camera.size != size:
            raise ValueError(f"La foto debe tener la resolución calibrada {camera.size}.")
        image, matrix = cv.undistort(image, camera.matrix, camera.distortion), camera.matrix
    factor = min(1., MAX_SIDE / max(size))
    small = (round(size[0] * factor), round(size[1] * factor))
    image = cv.resize(image, small, interpolation=cv.INTER_AREA)
    # Pixel centres: u' = (u + .5) * s - .5.
    sx, sy = small[0] / size[0], small[1] / size[1]
    matrix = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]) @ matrix
    return image, Camera(matrix, np.zeros(5), small)


def build_scene(image, camera, segmenter, *, depth=None, marker_side=None, marker_id=0):
    """Scene whose planes come from the photograph itself. Returns (scene, room, info)."""
    masks = segmenter.predict(image, supports=True)
    if depth is None:
        depth = estimate_depth(image) * focal_correction(camera.matrix, image.shape)
    info = {"escala_aruco": None}
    if marker_side is not None:
        factor, _ = marker_scale(image, depth, camera, marker_side, marker_id)
        info["factor_propuesto"] = factor
        if plausible_scale(factor):
            depth = depth * factor
            info["escala_aruco"] = factor
        else:
            info["aviso"] = f"Escala ArUco dudosa ({factor:.2f}x). Se conserva la profundidad inicial."
    floor, wall = masks["floor"][0], masks["wall"][0]
    up = vertical_direction(image, camera.matrix)
    room = fit_room(depth, camera.matrix, floor, wall, up=up)
    info["vertical_por_punto_de_fuga"] = up is not None
    wall_anchor, floor_anchor = anchors(room, wall, floor)
    scene = Scene(image, masks, room_planes(room, camera.matrix), wall_anchor, floor_anchor,
                  .4, camera.matrix)
    info.update(altura_camara_m=room.camera_height, paredes=len(room.walls))
    return scene, room, info


def draw_room(image, room, intrinsics):
    """Overlay the inliers and the floor line of every estimated wall."""
    out = image.copy()
    colors = ((40, 185, 250), (240, 140, 40), (200, 80, 220), (80, 220, 240))
    for pixels, color in ((room.floor_pixels, (80, 215, 100)),
                          *((w.pixels, c) for w, c in zip(room.walls, colors))):
        for point in pixels[::3]:
            cv.circle(out, tuple(map(int, point)), 2, color, -1)
    for wall in room.walls:
        ends = wall.start + np.outer(np.linspace(0, wall.width, 50), wall.right)
        ends = ends[ends[:, 2] > .2]
        if len(ends) > 1:
            line = ends @ intrinsics.T
            line = line[:, :2] / line[:, 2:]
            cv.polylines(out, [np.int32(np.clip(line, -5000, 5000))], False, (0, 255, 255), 3)
    return out


def load_own_scenes(folder, segmenter, calibration=None, *, marker_side=None):
    """Editor scenes for every photo in ``folder`` whose geometry can be estimated."""
    scenes = {}
    for path in sorted(Path(folder).glob("*.jpg")):
        try:
            image, camera = load_photo(path, calibration)
            scenes[path.stem], _, info = build_scene(image, camera, segmenter,
                                                     marker_side=marker_side)
        except ValueError as error:
            print(f"{path.name}: {error}")
        else:
            if "aviso" in info:
                print(path.name, info["aviso"])
            print(f"{path.name}: {info['paredes']} paredes, cámara a "
                  f"{info['altura_camara_m']:.2f} m (estimado)")
    return scenes
