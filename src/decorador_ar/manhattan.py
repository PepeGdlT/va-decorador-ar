"""Dominant orthogonal horizontal axes from line segments in a calibrated view."""

from dataclasses import replace
import cv2 as cv
import numpy as np

from .planes import pixel_rays


def horizontal_axes(image, k, up):
    """Vote modulo 90 degrees. Vertical edges give no horizontal bearing."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    segments = cv.createLineSegmentDetector().detect(gray)[0]
    if segments is None:
        return None
    xy = segments.reshape(-1, 4)
    length = np.linalg.norm(xy[:, :2] - xy[:, 2:], axis=1)
    normals = np.cross(pixel_rays(xy[:, :2], k), pixel_rays(xy[:, 2:], k))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
    vertical_part = np.abs(normals @ up)
    keep = (
        (length > 0.035 * max(gray.shape))
        & (vertical_part > 0.12)
        & (vertical_part < 0.9998)
    )
    if keep.sum() < 5:
        return None
    e1 = np.cross(up, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    n = normals[keep]
    a = np.arctan2(n @ e2, n @ e1)
    w = length[keep] * np.sqrt(1 - vertical_part[keep] ** 2)
    # A line parallel to either room axis supports the same frame.
    phase = np.exp(4j * a)
    support = np.real(phase[:, None] * phase.conj()) > np.cos(np.radians(4 * 6))
    idx = np.argmax(support @ w)
    votes = support[idx]
    if votes.sum() < 5 or w[votes].sum() < 0.40 * w.sum():
        return None
    angle = np.angle(w[votes] @ phase[votes]) / 4
    first = np.cos(angle) * e1 + np.sin(angle) * e2
    return np.array([first, np.cross(up, first)])


def align_room(room, axes, k, depth, max_angle=15.0):
    """Keep the original inlier sets. Refit distances in the inferred frame."""
    if axes is None:
        return room
    walls = []
    for wall in room.walls:
        scores = axes @ wall.normal
        i = np.argmax(abs(scores))
        if abs(scores[i]) < np.cos(np.radians(max_angle)):
            walls.append(wall)
            continue
        normal = axes[i] * np.sign(scores[i])
        x, y = wall.pixels.T
        points = pixel_rays(wall.pixels, k) * depth[y, x, None]
        offset = float(-np.median(points @ normal))
        right = np.cross(normal, -room.up)
        lo, hi = np.quantile(points @ right, [0.005, 0.995])
        if offset <= 0 or hi - lo < 0.25 * room.camera_height:
            walls.append(wall)
            continue
        start = -offset * normal - room.camera_height * room.up + lo * right
        walls.append(
            replace(
                wall,
                normal=normal,
                offset=offset,
                right=right,
                start=start,
                width=float(hi - lo),
            )
        )
    return replace(room, walls=tuple(walls))
