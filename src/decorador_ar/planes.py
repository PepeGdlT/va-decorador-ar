"""Room geometry from one photograph: monocular depth, semantic masks and RANSAC planes.

Camera coordinates follow OpenCV (x right, y down, z forward). Fitting works in the
units of the depth map (metres); the planes handed to the editor are expressed in
camera heights, the unit the rest of the project already uses.
"""
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .geometry import estimate_pose, marker_points
from .marker import MarkerDetector
from .rectification import Plane


# Two parallel slabs closer than this fraction of their distance are one wall.
MERGE_OFFSET = .03  # tuned on the ZInD views; NYU is the held-out check


@dataclass(frozen=True)
class Wall:
    normal: np.ndarray    # unit, horizontal, pointing into the room
    offset: float         # normal @ X + offset = 0, in depth units
    pixels: np.ndarray    # (x, y) of the inlier samples
    tilt_deg: float       # lean of an unconstrained fit of the same inliers
    start: np.ndarray     # left end of the wall on the floor
    right: np.ndarray
    width: float
    height: float


@dataclass(frozen=True)
class Room:
    up: np.ndarray        # floor normal, towards the camera
    camera_height: float  # floor offset, in depth units
    floor_pixels: np.ndarray
    walls: tuple[Wall, ...]


def pixel_rays(pixels, intrinsics):
    """Rays with unit z, so that ray * z-depth is the 3D point."""
    pixels = np.asarray(pixels, float).reshape(-1, 2)
    return np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(intrinsics).T


def _sample(mask, depth, limit, rng):
    y, x = np.nonzero(mask & np.isfinite(depth) & (depth > .05))
    if len(x) > limit:
        keep = rng.choice(len(x), limit, replace=False)
        y, x = y[keep], x[keep]
    return np.column_stack((x, y))


def _tolerance(points):
    return .02 + .01 * points[:, 2]


def _ransac(points, size, fit, rng, accept=lambda model: True, iterations=300):
    """Return the inliers of the best model; ``fit`` maps points to (normal, offset)."""
    limit = _tolerance(points)
    best = np.zeros(len(points), bool)
    for _ in range(iterations):
        model = fit(points[rng.choice(len(points), size, replace=False)])
        if model is None or not accept(model):
            continue
        inliers = np.abs(points @ model[0] + model[1]) < limit
        if inliers.sum() > best.sum():
            best = inliers
    return best


def fit_plane(points):
    center = points.mean(axis=0)
    normal = np.linalg.svd(points - center, full_matrices=False)[2][-1]
    # The camera (origin) lies on the positive side.
    if -normal @ center < 0:
        normal = -normal
    return normal, float(-normal @ center)


def vertical_direction(image, intrinsics, initial=(0., -1., 0.), *, max_deg=40):
    """Up direction from the vanishing point of the scene's vertical lines.

    ``initial`` is a rough up vector (image-up: a roughly upright camera), independent of
    the depth so that a barely visible floor cannot spoil it. None when lines are too few.
    """
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    segments = cv.createLineSegmentDetector().detect(gray)[0]
    if segments is None:
        return None
    ends = segments.reshape(-1, 4)
    length = np.hypot(ends[:, 2] - ends[:, 0], ends[:, 3] - ends[:, 1])
    keep = length > .03 * max(gray.shape)
    return upright(ends[keep], length[keep], intrinsics, initial, max_deg=max_deg)


def upright(ends, length, intrinsics, initial=(0., -1., 0.), *, max_deg=40):
    """Up direction supported by a set of segments. See ``vertical_direction``."""
    if len(ends) < 6:
        return None
    # Each segment and the optical centre span a plane; vertical lines contain "up".
    normals = np.cross(pixel_rays(ends[:, :2], intrinsics), pixel_rays(ends[:, 2:], intrinsics))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    up = np.asarray(initial, float)
    for limit in np.sin(np.radians((20, 10, 5, 2.5, 1.5, 1.5))):
        inliers = np.abs(normals @ up) < limit
        if inliers.sum() < 6:
            return None
        axis = np.linalg.svd(normals[inliers] * length[inliers, None], full_matrices=False)[2][-1]
        up = axis if axis @ up > 0 else -axis
    if up @ initial < np.cos(np.radians(max_deg)):
        return None
    return up


def fit_room(depth, intrinsics, floor_mask, wall_mask, *, up=None, max_walls=4, seed=42):
    """Fit the floor and then vertical walls (lines in the floor's top view).

    With a known ``up`` direction only the floor height is taken from the depth.
    """
    depth = np.asarray(depth, float)
    if depth.shape != floor_mask.shape or depth.shape != wall_mask.shape:
        raise ValueError("Profundidad y máscaras deben tener el mismo tamaño.")
    rng = np.random.default_rng(seed)
    erode = np.ones((5, 5), np.uint8)
    floor_mask, wall_mask = (cv.erode(m.astype(np.uint8), erode) > 0 for m in (floor_mask, wall_mask))

    floor_pixels = _sample(floor_mask, depth, 4000, rng)
    if len(floor_pixels) < 200:
        raise ValueError("Se ve demasiado poco suelo para estimar su plano.")
    points = pixel_rays(floor_pixels, intrinsics) * depth[floor_pixels[:, 1], floor_pixels[:, 0], None]
    if up is None:
        # A floor is below a roughly upright camera: its normal points to image-up.
        inliers = _ransac(points, 3, fit_plane, rng, accept=lambda model: -model[0][1] > .6)
    else:
        # Known orientation: only the height is left to find, one point per hypothesis.
        inliers = _ransac(points, 1, lambda p: (up, float(-p[0] @ up)), rng)
    if inliers.sum() < 200:
        raise ValueError("No se encontró un plano de suelo compatible con una cámara erguida.")
    if up is None:
        up, camera_height = fit_plane(points[inliers])
    else:
        camera_height = float(-np.median(points[inliers] @ up))
    floor_pixels = floor_pixels[inliers]
    if camera_height <= 0:
        raise ValueError("El plano del suelo no queda por debajo de la cámara.")

    pixels = _sample(wall_mask, depth, 6000, rng)
    points = pixel_rays(pixels, intrinsics) * depth[pixels[:, 1], pixels[:, 0], None]
    e1 = np.cross(up, [0., 0., 1.])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)

    def vertical(sample):
        along = (sample[-1] - sample[0]) - up * (up @ (sample[-1] - sample[0]))
        if len(sample) > 2:
            flat = (sample - sample.mean(axis=0)) @ np.column_stack((e1, e2))
            axis = np.linalg.svd(flat, full_matrices=False)[2][0]
            along = axis[0] * e1 + axis[1] * e2
        length = np.linalg.norm(along)
        if length < 1e-3:
            return None
        normal = np.cross(up, along / length)
        offset = float(-normal @ sample.mean(axis=0))
        return (normal, offset) if offset >= 0 else (-normal, -offset)

    found = []  # [normal, offset, 3D points, pixels]
    minimum = max(150, len(points) // 12)
    while len(found) < 2 * max_walls and len(points) >= minimum:
        inliers = _ransac(points, 2, vertical, rng)
        if inliers.sum() < minimum:
            break
        inside, where = points[inliers], pixels[inliers]
        points, pixels = points[~inliers], pixels[~inliers]
        normal, offset = vertical(inside)
        # Depth noise splits one wall into parallel slabs: put them back together.
        same = next((w for w in found if w[0] @ normal > np.cos(np.radians(10))
                     and abs(w[1] - offset) < MERGE_OFFSET * max(offset, w[1])), None)
        if same is None:
            found.append([normal, offset, inside, where])
        else:
            same[2], same[3] = np.vstack((same[2], inside)), np.vstack((same[3], where))
            same[0], same[1] = vertical(same[2])

    walls = []
    for normal, offset, inside, where in found[:max_walls]:
        right = np.cross(normal, -up)
        along = inside @ right
        lower, upper = np.quantile(along, (.005, .995))
        height = np.quantile(inside @ up + camera_height, .995)
        if upper - lower < .25 * camera_height or height < .5 * camera_height:
            continue
        # Point of the wall's floor line at the left end.
        start = -offset * normal - camera_height * (up - (up @ normal) * normal) + right * (
            lower - right @ (-offset * normal - camera_height * up))
        tilt = np.degrees(np.arcsin(min(1., abs(fit_plane(inside)[0] @ up))))
        walls.append(Wall(normal, offset, where, float(tilt), start, right,
                          float(upper - lower), float(height)))
    if not walls:
        raise ValueError("No se encontró ninguna pared vertical.")
    return Room(up, camera_height, floor_pixels, tuple(walls))


def room_planes(room, intrinsics):
    """(wall, floor) homography pairs in camera-height units, like the ZInD layout."""
    unit = room.camera_height
    down = -room.up
    pairs = []
    for wall in room.walls:
        start = wall.start / unit
        width, height = wall.width / unit, wall.height / unit
        top = start - height * down
        pairs.append((
            Plane(intrinsics @ np.column_stack((wall.right, down, top)), width, height),
            Plane(intrinsics @ np.column_stack((wall.right, wall.normal, start)), width, width),
        ))
    return pairs


def _clearest_pixel(pixels, mask):
    """The inlier sample farthest from the mask's edge: room to hang or stand something."""
    clearance = cv.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv.DIST_L2, 5)[1:-1, 1:-1]
    return tuple(map(int, pixels[np.argmax(clearance[pixels[:, 1], pixels[:, 0]])]))


def anchors(room, wall_mask, floor_mask):
    return (_clearest_pixel(room.walls[0].pixels, wall_mask),
            _clearest_pixel(room.floor_pixels, floor_mask))


def marker_scale(image, depth, camera, side, marker_id=0):
    """Metric correction for a depth map from one ArUco marker of known side.

    Returns (factor, marker normal towards the camera).
    """
    corners = MarkerDetector(marker_id).detect(image)
    if corners is None:
        raise ValueError(f"No se ve el marcador ArUco {marker_id}.")
    points = marker_points(side)
    pose, error = estimate_pose(points, corners, camera)
    if pose is None or error > 3:
        raise ValueError("No se puede calcular una pose fiable del marcador.")
    region = cv.fillConvexPoly(np.zeros(depth.shape, np.uint8), np.int32(corners), 1)
    y, x = np.nonzero(region & (depth > .05))
    if not len(x):
        raise ValueError("No hay profundidad sobre el marcador.")
    normal = cv.Rodrigues(pose.rotation)[0][:, 2]
    if normal @ pose.translation.ravel() > 0:
        normal = -normal
    rays = pixel_rays(cv.undistortPoints(np.float32(np.column_stack((x, y))).reshape(-1, 1, 2),
                                         camera.matrix, camera.distortion,
                                         P=camera.matrix).reshape(-1, 2), camera.matrix)
    true_depth = (normal @ pose.translation.ravel()) / (rays @ normal)
    return float(np.median(true_depth / depth[y, x])), normal


def plausible_scale(factor, limit=2.0):
    """Exploratory bound on multiplicative change, tuned on ZInD development views."""
    if not 1 <= limit < np.inf:
        raise ValueError("El límite debe ser finito y al menos uno.")
    return bool(1 / limit <= factor <= limit)
