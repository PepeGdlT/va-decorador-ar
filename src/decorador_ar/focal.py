"""Focal length of an uncalibrated photo from the right angles of the room.

Two horizontal directions of a room are perpendicular. Their vanishing points only
form a right angle seen from the camera when the focal length is the correct one.
Interior photographers also straighten the verticals, which moves the horizon away from
the middle of the picture, so the row of the optical centre is searched as well.
"""

import cv2 as cv
import numpy as np

from .planes import pixel_rays, upright

RATIOS = np.arange(.34, 1.06, .02)   # focal / longest side: about 111 to 51 degrees
SHIFTS = np.arange(-.12, .121, .02)  # of the optical centre, over the image height
SHIFT_SPREAD = .06
SPREAD = .6                          # angular tolerance of a line, in degrees
DEFAULT_RATIO = .62                  # used when nothing in the photo determines the focal
PRIOR_SPREAD = .6                    # of the logarithm of the learned focal
MIN_SECOND = .10                     # share of line length supporting the weaker direction


def camera(ratio, shape, shift=0.):
    h, w = shape[:2]
    f = ratio * max(h, w)
    return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2 + shift * h], [0, 0, 1.]])


def _support(shape, ends, length, ratio, shift, angles):
    """Length share explained by the best right-angled pair, and by its weaker member."""
    k = camera(ratio, shape, shift)
    up = upright(ends, length, k)
    if up is None:
        return 0., 0.
    n = np.cross(pixel_rays(ends[:, :2], k), pixel_rays(ends[:, 2:], k))
    n /= np.linalg.norm(n, axis=1)[:, None]
    keep = np.abs(n @ up) > .12
    n, w = n[keep], length[keep]
    if len(n) < 5:
        return 0., 0.
    e1 = np.cross(up, [0., 0., 1.])
    e1 /= np.linalg.norm(e1)
    first = np.outer(np.cos(angles), e1) + np.outer(np.sin(angles), np.cross(up, e1))
    second = np.cross(up, first)
    a, b = (np.exp(-(np.degrees(np.arcsin(np.clip(np.abs(d @ n.T), 0, 1))) / SPREAD) ** 2)
            for d in (first, second))
    share = np.maximum(a, b) @ w / w.sum()
    weaker = np.minimum((a * (a > b)) @ w, (b * (b >= a)) @ w) / w.sum()
    share = np.where(weaker >= MIN_SECOND, share, 0.)
    i = int(share.argmax())
    return float(share[i]), float(weaker[i])


def _segments(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    found = cv.createLineSegmentDetector().detect(gray)[0]
    if found is None:
        return np.empty((0, 4)), np.empty(0)
    ends = found.reshape(-1, 4)
    length = np.hypot(ends[:, 2] - ends[:, 0], ends[:, 3] - ends[:, 1])
    keep = length > .035 * max(gray.shape)
    return ends[keep], length[keep]


def estimate_camera(image, learned=None):
    """Focal over longest side and vertical shift of the optical centre over the height.

    ``learned`` is the focal given by a network. It weighs the candidates, so that a chance alignment
    of lines far from it needs much more support, and replaces them when the lines do not decide,
    that is, when only one direction of the room is visible. Without it that case returns None.
    """
    ends, length = _segments(image)
    fallback = (learned, 0.)
    if len(ends) < 8:
        return fallback
    angles = np.radians(np.arange(0, 90, 1.))

    def score(ratios, shifts, angles):
        table = np.array([[_support(image.shape, ends, length, r, s, angles)[0] for s in shifts]
                          for r in ratios])
        table *= np.exp(-.5 * (shifts / SHIFT_SPREAD) ** 2)
        if learned is not None:
            table *= np.exp(-.5 * (np.log(ratios / learned) / PRIOR_SPREAD) ** 2)[:, None]
        return table

    table = score(RATIOS, SHIFTS, angles)
    if table.max() == 0:
        return fallback
    i, j = np.unravel_index(table.argmax(), table.shape)
    ratios, shifts = RATIOS[i] + np.arange(-.015, .0151, .005), SHIFTS[j] + np.arange(-.015, .0151, .005)
    # A maximum at the end of the range, or a flat curve, does not determine the focal.
    if i in (0, len(RATIOS) - 1) or np.ptp(RATIOS[table[:, j] > .95 * table[i, j]]) > .121:
        if learned is None:
            return fallback
        ratios = np.array([learned])
    fine = score(ratios, shifts, np.radians(np.arange(0, 90, .5)))
    if fine.max() == 0:
        return fallback
    i, j = np.unravel_index(fine.argmax(), fine.shape)
    return float(ratios[i]), float(shifts[j])
