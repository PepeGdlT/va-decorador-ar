import sys
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from decorador_ar.focal import camera, estimate_camera


def drawn_room(ratio, shift, turn=35., shape=(800, 1200)):
    """Lines of a box-shaped room seen from inside, with doors and tiles to give enough of them."""
    image = np.full((*shape, 3), 235, np.uint8)
    k = camera(ratio, shape, shift)
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    axes = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def line(a, b):
        points = np.linspace(a, b, 200) @ axes
        points = points[points[:, 2] > .3] @ k.T
        if len(points) > 1:
            cv.polylines(image, [np.rint(16 * points[[0, -1], :2] / points[[0, -1], 2:]).astype(np.int32)], False, (40, 40, 40), 2,
                         cv.LINE_AA, 4)

    for y in (-1.4, -.6, 0., .7, 1.2):
        line((-2, y, 3), (2.5, y, 3))
        line((2.5, y, -2), (2.5, y, 3))
    for u in np.arange(-2, 2.6, .75):
        line((u, -1.4, 3), (u, 1.2, 3))
        line((2.5, -1.4, u), (2.5, 1.2, u))
    return image


class FocalTest(unittest.TestCase):
    def test_right_angles_give_the_focal_and_the_optical_centre(self):
        for ratio, shift in ((.42, 0.), (.60, -.06), (.80, .04)):
            found, moved = estimate_camera(drawn_room(ratio, shift))
            self.assertAlmostEqual(found / ratio, 1, delta=.06)
            self.assertAlmostEqual(moved, shift, delta=.02)

    def test_without_lines_only_the_learned_focal_is_left(self):
        blank = np.full((400, 600, 3), 200, np.uint8)
        self.assertEqual(estimate_camera(blank), (None, 0.))
        self.assertEqual(estimate_camera(blank, .5), (.5, 0.))


if __name__ == "__main__":
    unittest.main()
