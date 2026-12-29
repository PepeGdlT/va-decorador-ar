"""Place furniture with its back parallel to the nearest wall and touching it."""
import numpy as np

from .photo_furniture import model_size, prepare_furniture

# Pieces that people normally push against a wall. The editor snaps them by default.
BACKED = ("sofa", "estanteria", "aparador", "mueble_tv")
CLEARANCE_M = .02  # skirting board
MAX_GAP_M = .30


def has_back(model):
    return model.startswith(BACKED)


def _floor_frames(scene):
    """Start, direction, inward normal and length of the floor line of every wall."""
    inverse = np.linalg.inv(scene.intrinsics)
    for _, floor in scene.planes:
        right, inward, start = (inverse @ floor.to_image).T
        yield start, right / np.linalg.norm(right), inward / np.linalg.norm(inward), floor.width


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

    start, right, inward, length = min(_floor_frames(scene), key=distance)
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
