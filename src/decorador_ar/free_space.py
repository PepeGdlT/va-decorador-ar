"""Visible floor eroded in the plane of the furniture, in camera-height units."""

import cv2 as cv
import numpy as np
from .render import draw_furniture_depth
from .photo_furniture import MODELS, FurnitureLayer, ground_pose, model_size


THICKNESS_M = .35  # assumed depth of an object behind the surface that the camera sees


def object_points(scene, occluders=None):
    """Sample non-structural pixels in the same camera frame as the furniture.

    With ``occluders`` only the pixels that can hide furniture count.
    """
    z = scene.depth_units if occluders is None else occluders
    sample = (
        np.isfinite(z)
        & (z > 0.05)
    )
    if occluders is None:
        sample &= ~scene.masks["floor"][0].astype(bool) & ~scene.masks["wall"][0].astype(bool)
    yy, xx = np.nonzero(sample[::3, ::3])
    xx, yy = xx * 3, yy * 3
    rays = (
        np.column_stack((xx, yy, np.ones(len(xx)))) @ np.linalg.inv(scene.intrinsics).T
    )
    return rays * z[yy, xx, None]


def with_thickness(scene, points):
    """Repeat the points a little further along their rays, where the object must continue."""
    reach = THICKNESS_M / (scene.camera_height_m or 1.5)
    length = np.linalg.norm(points, axis=1, keepdims=True)
    return np.vstack([points * (1 + step * reach / length) for step in (0, .25, .5, .75, 1)])


def possible_collision(scene, layer, model, scale, occluders=None):
    """Furniture bounding box contains a cluster of observed points."""
    if scene.depth_units is None:
        return False
    points = object_points(scene, occluders)
    if occluders is not None:
        points = with_thickness(scene, points)
    local = (points - layer.pose.translation.ravel()) @ cv.Rodrigues(
        layer.pose.rotation
    )[0]
    width, length, height = model_size(
        model, scale, getattr(scene, "camera_height_m", None)
    )
    inside = (
        (np.abs(local[:, 0]) < 0.47 * width)
        & (np.abs(local[:, 1]) < 0.47 * length)
        & (local[:, 2] > 0.08)
        & (local[:, 2] < height)
    )
    if inside.sum() < 8:
        return False
    cells = np.floor((local[inside, :2] + [width / 2, length / 2]) * 64).astype(int)
    return len(np.unique(cells, axis=0)) >= 4


def free_centers(scene, items, model, scale=1.0, angle=0.0, floor=None, occluders=None):
    """Green denotes candidate *centres*, not the whole footprint. Keep manual placement separate."""
    if model not in MODELS or not 0.25 <= scale <= 1.6 or not -180 <= angle <= 180:
        raise ValueError("Selecciona un mueble de suelo, su escala y su giro.")
    wall, plane = scene.reference_planes
    pose = ground_pose(plane, wall, scene.intrinsics, scene.floor_anchor)
    axes = cv.Rodrigues(pose.rotation)[0]
    up = axes[:, 2]
    theta = np.radians(angle)
    basis = axes[:, :2] @ np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    width, length, height = model_size(model, scale, scene.camera_height_m)
    ppm, origin = 64, 640
    size = origin * 2 + 1
    # The origin in world coordinates is the point directly below the lens.
    world = np.column_stack((basis / ppm, -up - basis.sum(axis=1) * origin / ppm))
    transform = scene.intrinsics @ world
    floor_mask = (scene.masks["floor"][0] if floor is None else floor).astype(np.uint8)
    image_free = floor_mask.copy()
    for _, layer in items:
        if isinstance(layer, FurnitureLayer) and layer.attached_to is None:
            cv.fillConvexPoly(image_free, np.rint(layer.footprint).astype(np.int32), 0)
    grid = cv.warpPerspective(
        image_free,
        transform,
        (size, size),
        flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP,
    )
    y, x = np.ogrid[:size, :size]
    grid[world[2, 0] * x + world[2, 1] * y + world[2, 2] < 0.1] = 0
    if scene.depth_units is not None:
        # Project visible objects (including tabletops) down onto the floor.
        points = object_points(scene, occluders)
        if occluders is not None:
            points = with_thickness(scene, points)
        level = 1 + points @ up
        coords = np.rint(
            points[(level > 0.08) & (level < height + 0.04)] @ basis * ppm + origin
        ).astype(int)
        coords = coords[((coords >= 0) & (coords < size)).all(axis=1)]
        blocked = np.zeros_like(grid)
        blocked[coords[:, 1], coords[:, 0]] = 1
        # Reject isolated depth samples; allow for small gaps between pixels.
        blocked = cv.boxFilter(blocked, cv.CV_32F, (5, 5), normalize=False) >= 3
        grid[blocked] = 0
    # Include a buffer of two cells for rasterisation uncertainty.
    half = np.ceil(np.array([width, length]) * ppm / 2).astype(int) + 2
    kernel = cv.getStructuringElement(cv.MORPH_RECT, tuple(2 * half + 1))
    candidates = cv.erode(grid, kernel, borderType=cv.BORDER_CONSTANT, borderValue=0)
    h, w = floor_mask.shape
    visible = (
        cv.warpPerspective(candidates, transform, (w, h), flags=cv.INTER_NEAREST)
        & image_free
    )
    if items:
        buffer = np.zeros_like(floor_mask, dtype=np.float32)
        blank = np.zeros_like(scene.image)
        for _, layer in items:
            if isinstance(layer, FurnitureLayer):
                draw_furniture_depth(
                    blank, layer.parts, layer.pose, layer.camera, inverse_depth=buffer
                )
        visible[buffer > 0] = 0
    return visible


def paint_centers(image, centers):
    output = image.copy()
    mask = centers.astype(bool)
    output[mask] = np.rint(
        0.55 * output[mask] + 0.45 * np.array([115, 217, 27])
    ).astype(np.uint8)
    contours, _ = cv.findContours(centers, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    cv.drawContours(
        output, contours, -1, (135, 255, 86), max(1, image.shape[1] // 600), cv.LINE_AA
    )
    return output
