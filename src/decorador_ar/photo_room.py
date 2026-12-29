"""Turn an arbitrary photograph into an editor scene, without annotations."""
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from .depth import estimate_depth, focal_correction
from .focal import camera as pinhole, estimate_camera
from .geometry import Camera
from .manhattan import align_room, horizontal_axes
from .image_io import read_image
from .notebook_workflow import Scene
from .planes import anchors, fit_room, marker_scale, plausible_scale, room_planes, vertical_direction

MAX_SIDE = 960
# NYU Depth V2 RGB camera intrinsics
NYU_K = np.array([[518.8579, 0, 325.5824], [0, 519.4696, 253.7362], [0, 0, 1]])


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
    """Return the image reduced to MAX_SIDE and its pinhole camera.

    Without calibration or EXIF focal, the camera comes from the vanishing points.
    """
    image = read_image(path)
    size = image.shape[1::-1]
    if calibration is None:
        try:
            matrix = exif_intrinsics(path, size)
        except ValueError:
            matrix = None
    else:
        camera = Camera.load(calibration)
        if camera.size != size:
            raise ValueError(f"La foto debe tener la resolución calibrada {camera.size}.")
        image, matrix = cv.undistort(image, camera.matrix, camera.distortion), camera.matrix
    factor = min(1., MAX_SIDE / max(size))
    small = (round(size[0] * factor), round(size[1] * factor))
    image = cv.resize(image, small, interpolation=cv.INTER_AREA)
    if matrix is None:
        ratio, shift = estimate_camera(image)
        if ratio is None:
            raise ValueError(f"{Path(path).name} no indica su focal y sus líneas no permiten estimarla. "
                             "Pasa una calibración .npz.")
        return image, Camera(pinhole(ratio, image.shape, shift), np.zeros(5), small)
    # Pixel centres: u' = (u + .5) * s - .5.
    sx, sy = small[0] / size[0], small[1] / size[1]
    matrix = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]) @ matrix
    return image, Camera(matrix, np.zeros(5), small)


def build_scene(image, camera, segmenter, *, depth=None, marker_side=None, marker_id=0, align_walls=False):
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
    if align_walls:
        axes = horizontal_axes(image, camera.matrix, room.up)
        room = align_room(room, axes, camera.matrix, depth)
        info["ejes_horizontales"] = axes is not None
    info["vertical_por_punto_de_fuga"] = up is not None
    wall_anchor, floor_anchor = anchors(room, wall, floor)
    scene = Scene(image, masks, room_planes(room, camera.matrix), wall_anchor, floor_anchor,
                  .4, camera.matrix, depth_units=np.float32(depth / room.camera_height),
                  camera_height_m=room.camera_height)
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


def load_nyu_scenes(root, *, align_walls=False, depths=None):
    """Read prepared RGB and predictions only. Never expose Kinect or labels to the editor.

    ``depths`` maps scene names to metric depth from another model.
    """
    import csv
    folder = Path(root) / "data/processed/vision"
    manifest = Path(root) / "results/vision-nyu/comparacion.csv"
    if not manifest.exists():
        return {}
    with manifest.open(encoding="utf-8-sig") as file:
        names = [Path(row["foto"]).name for row in csv.DictReader(file)]
    scenes = {}
    for name in names:
        stem = Path(name).stem
        path = folder / (name + ".npz")
        rgb = folder / (stem + ".png")
        if not (path.exists() and rgb.exists()):
            continue
        image = read_image(rgb)
        with np.load(path) as arrays:
            floor, wall = arrays["floor"], arrays["wall"]
            masks = {"floor": (floor, None), "wall": (wall, None)}
            if "support" in arrays:
                masks["support"] = arrays["support"]
            depth = (arrays["depth"] * focal_correction(NYU_K, image.shape)
                     if depths is None else depths[stem])
        shifted = NYU_K.copy()
        shifted[:2, 2] -= 16
        crop = image[16:-16,16:-16]
        try:
            room = fit_room(depth, NYU_K, floor, wall, up=vertical_direction(crop, shifted))
            if align_walls:
                room = align_room(room, horizontal_axes(crop, shifted, room.up), NYU_K, depth)
            a, b = anchors(room, wall, floor)
            scenes[stem] = Scene(image, masks, room_planes(room, NYU_K), a, b, .4, NYU_K,
                                 depth_units=depth/room.camera_height, camera_height_m=room.camera_height)
        except ValueError as exc:
            print(f"{stem}: {exc}")
    return scenes
