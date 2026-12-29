import unittest

import cv2 as cv
import numpy as np

from decorador_ar.manhattan import horizontal_axes, align_room
from decorador_ar.editor_web import EditorSession
from decorador_ar.geometry import Camera, Pose
from decorador_ar.notebook_workflow import Scene
from decorador_ar.photo_furniture import FurnitureLayer
from decorador_ar.render import box


class VisionTest(unittest.TestCase):
    def test_horizontal_votes_and_fallback(self):
        image = np.zeros((480, 640, 3), np.uint8)
        k = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
        up = np.array([0.0, -1.0, 0.0])
        self.assertIsNone(horizontal_axes(image, k, up))
        self.assertIsNone(align_room(None, None, k, None))
        for y in range(10, 160, 20):
            cv.line(image, (50, y), (550, y), (255, 255, 255), 2)
        axes = horizontal_axes(image, k, up)
        np.testing.assert_allclose(axes @ axes.T, np.eye(2), atol=1e-6)
        np.testing.assert_allclose(axes @ up, [0, 0], atol=1e-6)
        self.assertGreater(np.max(np.abs(axes[:, 2])), 0.999)

    def test_editor_occlusion_is_reversible_and_local(self):
        shape = (96, 96)
        camera = Camera(
            np.array([[80.0, 0, 48], [0, 80.0, 48], [0, 0, 1.0]]), np.zeros(5), (96, 96)
        )
        depth = np.full(shape, 4.0, dtype=np.float32)
        depth[:, :48] = 1.0
        wall = np.zeros(shape, bool)
        wall[45:47, :] = True
        masks = {"floor": (np.zeros(shape, bool), None), "wall": (wall, None)}
        scene = Scene(
            np.zeros((96, 96, 3), np.uint8),
            masks,
            [],
            (0, 0),
            (0, 0),
            0.4,
            camera.matrix,
            depth,
        )
        editor = EditorSession({"a": scene}, ".")
        layer = FurnitureLayer(
            (box(-0.3, -0.3, 2.0, 0.6, 0.6, 0.2, (0, 0, 255)),),
            Pose(np.zeros((3, 1)), np.zeros((3, 1))),
            camera,
            np.zeros((4, 2)),
            1.0,
        )
        editor.rooms["a"].items.append(("test", layer))
        args = {"room": "a", "lighting": False}
        before = editor.dispatch("photo", args)
        state = editor.dispatch("occlusion", dict(args, enabled=True))
        self.assertTrue(state["occlusion"])
        self.assertNotEqual(before, editor.dispatch("photo", args))
        output = editor.rooms["a"].render(lighting=False)
        self.assertFalse(output[48, 42].any())
        self.assertTrue(output[45, 42].any())
        self.assertTrue(output[48, 54].any())
        editor.dispatch("occlusion", dict(args, enabled=False))
        self.assertEqual(before, editor.dispatch("photo", args))
        self.assertEqual(len(editor.rooms["a"].items), 1)

    def test_free_centers_follow_furniture(self):
        from decorador_ar.composition import Composition
        from decorador_ar.free_space import free_centers
        from decorador_ar.rectification import room_planes

        k = np.array([[200., 0, 160], [0, 200., 120], [0, 0, 1]])
        ground = np.array([[-2.,-1,1],[2,-1,1],[2,-1,6],[-2,-1,6]])
        planes = room_planes(ground, 2.5, k @ np.diag([1.,-1.,1.]), [1,0,0])
        floor = np.indices((240, 320))[0] >= 155
        scene = Scene(np.zeros((240,320,3), np.uint8),
                      {"floor":(floor,None), "wall":(~floor,None)},
                      planes, (160,90), (160,185), .4, k)
        comp = Composition(scene)
        mask = free_centers(scene, [], "silla")
        self.assertTrue(mask[185, 160])
        self.assertFalse(mask[~floor].any())
        self.assertGreater(mask.sum(), free_centers(scene, [], "silla", 1.5).sum())
        comp.add("floor", "silla", (160,185))
        self.assertFalse(free_centers(scene, comp.items, "silla")[185,160])
        with self.assertRaises(ValueError):
            free_centers(scene, [], "sofa", -1)

    def test_collision_needs_multiple_distinct_points(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from decorador_ar.free_space import possible_collision

        scene = SimpleNamespace(depth_units=True)
        layer = SimpleNamespace(pose=Pose(np.zeros((3,1)), np.zeros((3,1))))
        points = np.array([[x, y, .12] for x in (-.04, 0, .04) for y in (-.04, 0, .04)])
        with patch("decorador_ar.free_space.object_points", return_value=points):
            self.assertTrue(possible_collision(scene, layer, "sofa", 1.))
            points[:] = points[0]
            self.assertFalse(possible_collision(scene, layer, "sofa", 1.))
