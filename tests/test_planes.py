import unittest

import cv2 as cv
import numpy as np

from decorador_ar.geometry import Camera, Pose, marker_points
from decorador_ar.marker import marker_image
from decorador_ar.photo_furniture import ground_pose
from decorador_ar.planes import anchors, fit_room, marker_scale
from decorador_ar.planes import pixel_rays, room_planes, vertical_direction
from decorador_ar.rectification import project, select_wall

K = np.array([[500., 0, 319.5], [0, 500, 239.5], [0, 0, 1]])


def synthetic_room(pitch_deg=12, height=1.4):
    """Exact depth of a corner: floor, a front wall at 3.5 m and a side wall 1.4 m to the right."""
    a = np.deg2rad(pitch_deg)
    # Camera pitched down: world (x right, y down, z forward) -> camera.
    rotation = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    y, x = np.mgrid[:480, :640]
    rays = pixel_rays(np.column_stack((x.ravel(), y.ravel())), K) @ rotation
    surfaces = []
    for axis, value in ((1, height), (2, 3.5), (0, 1.4)):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = value / rays[:, axis]
        surfaces.append(np.where(t > 0, t, np.inf))
    surfaces = np.array(surfaces)
    depth = surfaces.min(axis=0).reshape(480, 640)
    which = surfaces.argmin(axis=0).reshape(480, 640)
    return depth, which == 0, which > 0, rotation


class RoomPlanesTest(unittest.TestCase):
    def test_recovers_floor_and_walls_from_noisy_depth(self):
        depth, floor, wall, rotation = synthetic_room()
        noisy = depth * (1 + np.random.default_rng(0).normal(0, .004, depth.shape))
        room = fit_room(noisy, K, floor, wall)
        self.assertAlmostEqual(room.camera_height, 1.4, delta=.02)
        self.assertGreater(room.up @ (rotation @ [0, -1, 0]), np.cos(np.deg2rad(.5)))
        self.assertEqual(len(room.walls), 2)
        for expected_normal, expected_offset in (((0, 0, -1), 3.5), ((-1, 0, 0), 1.4)):
            best = max(room.walls, key=lambda w: w.normal @ (rotation @ expected_normal))
            self.assertGreater(best.normal @ (rotation @ expected_normal), np.cos(np.deg2rad(1)))
            self.assertAlmostEqual(best.offset, expected_offset, delta=.04)
            self.assertLess(best.tilt_deg, 1.5)

    def test_planes_feed_the_editor_geometry(self):
        depth, floor, wall, _ = synthetic_room()
        room = fit_room(depth, K, floor, wall)
        pairs = room_planes(room, K)
        wall_anchor, floor_anchor = anchors(room, wall, floor)
        wall_plane, floor_plane = select_wall(pairs, wall_anchor)
        u, v = wall_plane.coordinates([wall_anchor])[0]
        self.assertTrue(0 <= u <= wall_plane.width and 0 <= v <= wall_plane.height)
        # The wall's bottom edge lies on the floor plane: both homographies agree there.
        base = project(wall_plane.to_image, [[.5 * wall_plane.width, wall_plane.height]])
        np.testing.assert_allclose(project(floor_plane.to_image, [[.5 * wall_plane.width, 0]]),
                                   base, atol=1)
        pose = ground_pose(floor_plane, wall_plane, K, floor_anchor)
        up = cv.Rodrigues(pose.rotation)[0][:, 2]
        self.assertAlmostEqual(float(-pose.translation.ravel() @ up), 1., delta=.01)

    def test_vertical_lines_give_the_up_direction(self):
        rotation = synthetic_room(pitch_deg=18)[3]
        image = np.full((480, 640), 200, np.uint8)
        for x in np.linspace(-1.5, 1.5, 9):
            ends = np.array([[x, -.6, 3.], [x, 1., 3.]]) @ rotation.T @ K.T
            a, b = np.int32(np.rint(ends[:, :2] / ends[:, 2:]))
            cv.line(image, a, b, 20, 3, cv.LINE_AA)
        up = vertical_direction(image, K)
        self.assertGreater(up @ (rotation @ [0, -1, 0]), np.cos(np.deg2rad(.7)))

    def test_marker_corrects_a_wrongly_scaled_depth(self):
        camera = Camera(K, np.zeros(5), (640, 480))
        side = .3
        pose = Pose(np.array([[2.4], [0.], [0.]]), np.array([[0.], [.15], [1.2]]))
        padded = marker_image(0, 400)
        edge = padded.shape[0]
        half = side / 2 * edge / 400
        outline = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
        corners = np.float32([[0, 0], [edge, 0], [edge, edge], [0, edge]]) - .5
        transform = cv.getPerspectiveTransform(corners, pose.project(outline, camera).astype(np.float32))
        image = cv.warpPerspective(padded, transform, (640, 480), borderValue=200)
        y, x = np.mgrid[:480, :640]
        normal = cv.Rodrigues(pose.rotation)[0][:, 2]
        rays = pixel_rays(np.column_stack((x.ravel(), y.ravel())), K)
        depth = ((normal @ pose.translation.ravel()) / (rays @ normal)).reshape(480, 640)
        factor, found = marker_scale(cv.cvtColor(image, cv.COLOR_GRAY2BGR), depth * 1.3, camera, side)
        self.assertAlmostEqual(factor, 1 / 1.3, delta=.01)
        self.assertGreater(abs(found @ normal), .999)
        self.assertEqual(len(marker_points(side)), 4)


if __name__ == "__main__":
    unittest.main()
