"""Place furniture with its back parallel to the nearest wall and touching it."""
import cv2 as cv
import numpy as np

from .photo_furniture import model_size, prepare_furniture

# Pieces that people normally push against a wall. The editor snaps them by default.
BACKED = ("sofa", "estanteria", "aparador", "mueble_tv", "comoda", "consola", "escritorio", "cama")
CLEARANCE_M = .02  # skirting board
MAX_GAP_M = .30
# Correction of the floor line of a wall. The depth error grows with the distance, and so do the
# largest shift and the tolerance. The turn is a tangent and the stretch is in camera heights.
MAX_SHIFT, MAX_TURN, TOLERANCE, STRETCH = .3, .09, .01, .05


def has_back(model):
    return model.startswith(BACKED)


def _floor_frames(scene):
    """Start, direction, inward normal and length of the floor line of every wall."""
    inverse = np.linalg.inv(scene.intrinsics)
    for _, floor in scene.planes:
        right, inward, start = (inverse @ floor.to_image).T
        yield start, right / np.linalg.norm(right), inward / np.linalg.norm(inward), floor.width


def _floor_edge(scene):
    """Points of the floor plane where the visible floor meets a wall, in camera heights."""
    floor, wall = (np.asarray(scene.masks[name][0], bool) for name in ("floor", "wall"))
    reach = max(3, round(.012 * floor.shape[0]))
    near_wall = cv.dilate(np.uint8(wall), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0
    # Pixels of the border of the photograph are not an edge of the floor.
    inside = cv.erode(np.uint8(floor), np.ones((3, 3), np.uint8), borderType=cv.BORDER_CONSTANT,
                      borderValue=1) > 0
    y, x = np.nonzero(floor & ~inside & near_wall)
    if not len(x):
        return np.empty((0, 3))
    _, plane = scene.reference_planes
    axes = np.linalg.inv(scene.intrinsics) @ plane.to_image
    normal = np.cross(axes[:, 0], axes[:, 1])
    rays = np.linalg.solve(scene.intrinsics, np.stack((x, y, np.ones(len(x)))).astype(float)).T
    points = rays * (normal @ axes[:, 2] / (rays @ normal))[:, None]
    return points[(points[:, 2] > 0) & (points[:, 2] < 12)]


def _refine(frame, edge, focal):
    """Move the floor line of a wall to the visible edge of the floor, if there is enough of it."""
    start, right, inward, length = frame
    along, off = (edge - start) @ right, (edge - start) @ inward
    margin = .15 * length
    away = np.linalg.norm(edge, axis=1)
    near = (np.abs(off) < MAX_SHIFT * away) & (along > -margin) & (along < length + margin)
    along, off, away = along[near], off[near], away[near]
    if len(along) < 40:
        return frame
    # One median per stretch: near pixels are many more than far ones.
    cells = np.floor(along / STRETCH).astype(int)
    chosen = [cells == cell for cell in np.unique(cells)]
    along, off, away = (np.array([np.median(v[c]) for c in chosen])
                        for v in (along, off, away))
    if len(along) < 5:
        return frame
    # Half a pixel of the photograph covers more floor the further away it is.
    tolerance = TOLERANCE * away + .5 * away ** 2 / focal
    best = None
    for i in range(len(along)):
        for j in range(i + 1, len(along)):
            if along[j] - along[i] < .25 * length:
                continue
            slope = (off[j] - off[i]) / (along[j] - along[i])
            if abs(slope) > MAX_TURN:
                continue
            inliers = np.abs(off - off[i] - slope * (along - along[i])) < tolerance
            if best is None or inliers.sum() > best.sum():
                best = inliers
    if best is None or best.sum() < 5:
        return frame
    slope, shift = np.polyfit(along[best], off[best], 1)
    # A large correction needs most of the wall in sight.
    needed = .3 if abs(slope) < .1 and np.abs(off[best]).max() < .5 else .5
    if abs(slope) > MAX_TURN or best.sum() * STRETCH < needed * length:
        return frame
    turned = right + slope * inward
    turned /= np.linalg.norm(turned)
    low, high = min(0., along[best].min()), max(length, along[best].max())
    first = start + low * right + (shift + slope * low) * inward
    facing = inward - slope * right
    return first, turned, facing / np.linalg.norm(facing), (high - low) * np.hypot(1, slope)


def wall_lines(scene):
    """Floor line of every wall. The depth places it and the visible floor edge corrects it."""
    key = id(scene.masks["floor"][0]), len(scene.planes)
    stored = getattr(scene, "_wall_lines", None)
    if stored is None or stored[0] != key:
        edge = _floor_edge(scene) if scene.planes else np.empty((0, 3))
        stored = key, [_refine(frame, edge, scene.intrinsics[1, 1]) for frame in _floor_frames(scene)]
        scene._wall_lines = stored
    return stored[1]


def against_wall(scene, model, anchor, scale=1., floor=None):
    """Return the image point and the turn that leave ``model`` against the nearest wall.

    The fitted floor line may be some centimetres off. The piece is moved away from it only
    until its whole base lies on visible floor, never further than ``MAX_GAP_M``.
    """
    reference_wall, reference_floor = scene.reference_planes
    inverse = np.linalg.inv(scene.intrinsics)
    x, y = reference_floor.coordinates([anchor])[0]
    clicked = inverse @ reference_floor.to_image @ [x, y, 1.]
    axis = inverse @ reference_floor.to_image[:, 0]
    axis /= np.linalg.norm(axis)
    up = -inverse @ reference_wall.to_image[:, 1]
    up /= np.linalg.norm(up)

    def distance(frame):
        start, right, inward, length = frame
        offset = clicked - start
        outside = max(0., -(offset @ right), offset @ right - length)
        return np.hypot(outside, offset @ inward)

    start, right, inward, length = min(wall_lines(scene), key=distance)
    unit = scene.camera_height_m or 1.5
    width, depth, _ = model_size(model, scale, scene.camera_height_m)
    if length < width:
        raise ValueError("La pared visible es más estrecha que el mueble.")
    # Mesh axes: X along the wall, Y towards it (the front looks at -Y), Z up.
    along = np.cross(-inward, up)
    angle = np.degrees(np.arctan2(along @ np.cross(up, axis), along @ axis))
    position = np.clip((clicked - start) @ right, width / 2, length - width / 2)
    height, wide = scene.image.shape[:2]
    reason = ValueError("El mueble quedaría fuera de la foto.")
    for gap in np.arange(CLEARANCE_M, MAX_GAP_M + .001, .02):
        point = scene.intrinsics @ (start + position * right + (depth / 2 + gap / unit) * inward)
        if point[2] <= .05:
            continue
        pixel = point[:2] / point[2]
        if not (0 <= pixel[0] < wide and 0 <= pixel[1] < height):
            continue
        try:
            prepare_furniture(scene.masks["floor"][0] if floor is None else floor, reference_floor, reference_wall,
                              scene.intrinsics, pixel, model=model, scale=scale, yaw=angle,
                              camera_height_m=scene.camera_height_m)
        except ValueError as error:
            reason = error
            continue
        return tuple(map(float, pixel)), float(angle)
    raise reason
