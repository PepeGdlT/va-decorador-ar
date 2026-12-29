import unittest

import cv2 as cv
import numpy as np

from decorador_ar.manhattan import horizontal_axes, align_room
from decorador_ar.editor_web import EditorSession
from decorador_ar.geometry import Camera, Pose
from decorador_ar.notebook_workflow import Scene
from decorador_ar.photo_furniture import FurnitureLayer
from decorador_ar.raised_surfaces import match_floor, occlusion_depth, sharp_units, structure_depth
from decorador_ar.rectification import room_planes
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

    def test_mislabelled_floor_in_front_of_plane_hides_furniture(self):
        k = np.array([[300., 0, 240], [0, 300., 180], [0, 0, 1]])
        ground = np.array([[-4., -1, 1], [4, -1, 1], [4, -1, 8], [-4, -1, 8]])
        planes = room_planes(ground, 2.5, k @ np.diag([1., -1., 1.]), [1, 0, 0])
        floor = np.indices((360, 480))[0] >= 222
        scene = Scene(np.zeros((360, 480, 3), np.uint8), {"floor": (floor, None), "wall": (~floor, None)},
                      planes, (240, 120), (240, 290), .4, k)
        scene.depth_units = np.minimum(np.nan_to_num(structure_depth(scene)[0], posinf=8), 8).astype(np.float32)
        self.assertFalse(occlusion_depth(scene)[230:].any())
        scene.depth_units[260:300, 200:210] *= .6
        self.assertTrue((occlusion_depth(scene)[260:300, 200:210] > 0).all())

    def test_smooth_depth_error_on_the_floor_is_not_an_object(self):
        scene, screen = self.room_with_screen()
        ground = structure_depth(scene)[0]
        x = np.indices(ground.shape)[1]
        with np.errstate(divide="ignore"):
            drift = 1 / (1 / ground + .08 * x / 480)
        floor = scene.masks["floor"][0]
        scene.depth_units[floor] = np.minimum(drift, 8)[floor]
        scene.depth_units[screen] = 2.
        self.assertTrue((scene.depth_units < .75 * ground)[floor].any())
        occluders = occlusion_depth(scene)
        self.assertFalse(occluders[floor & (x > 320)].any())
        self.assertTrue((occluders[screen] == 2).all())

    def room_with_screen(self):
        """A room with a real screen, low enough to see over it, standing in the middle."""
        k = np.array([[300., 0, 240], [0, 300., 180], [0, 0, 1]])
        ground = np.array([[-4., -1, -1], [4, -1, -1], [4, -1, 8], [-4, -1, 8]])
        planes = room_planes(ground, 2.5, k @ np.diag([1., -1., 1.]), [1, 0, 0])
        y, x = np.indices((360, 480))
        floor = y >= 222
        screen = (abs(x - 240) < 70) & (y >= 212) & (y < 280)
        masks = {"floor": (floor & ~screen, None), "wall": (~floor & ~screen, None)}
        scene = Scene(np.zeros((360, 480, 3), np.uint8), masks, planes, (240, 150), (240, 290), .4, k)
        scene.camera_height_m = 1.5
        scene.depth_units = np.minimum(np.nan_to_num(structure_depth(scene)[0], posinf=8), 8).astype(np.float32)
        scene.depth_units[screen] = 3.
        return scene, screen

    def test_furniture_can_stand_behind_a_real_object(self):
        from decorador_ar.composition import Composition

        scene, screen = self.room_with_screen()
        composition = Composition(scene)
        behind = (240, 240)  # ray that meets the floor 5 camera heights away
        with self.assertRaises(ValueError):
            composition.prepare("floor", "estanteria", behind)
        composition.hide_behind_objects()
        self.assertTrue(composition.floor[behind[::-1]])
        output = composition.render(composition.prepare("floor", "estanteria", behind))
        self.assertFalse(output[screen].any())
        self.assertTrue(output[:212].any())
        self.assertTrue(composition.free_centers("estanteria")[behind[::-1]])
        with self.assertRaises(ValueError):
            composition.prepare("floor", "estanteria", (240, 270))  # inside the screen

    def test_furniture_moves_to_the_nearest_free_place(self):
        from decorador_ar.composition import Composition

        scene, _ = self.room_with_screen()
        composition = Composition(scene)
        composition.hide_behind_objects()
        inside = (240, 270)
        with self.assertRaises(ValueError):
            composition.prepare("floor", "estanteria", inside)
        _, layer = composition.prepare_near("estanteria", inside)
        self.assertEqual(composition.prepare_near("estanteria", (240, 240))[1].pose.translation[2].round(3), 5)
        self.assertGreater(np.linalg.norm(layer.footprint.mean(axis=0) - inside), 5)

    def test_editor_page_loads_and_places_furniture(self):
        import json
        from urllib.request import Request, urlopen
        from decorador_ar.editor_web import start_editor

        scene, _ = self.room_with_screen()
        scene.occluder_units = scene.depth_units
        server = start_editor({"sala": scene}, "sala", ".")
        try:
            with urlopen(server.url + "config", timeout=10) as reply:
                config = json.load(reply)
            self.assertEqual(config["rooms"], ["sala"])
            self.assertIn("estanteria", config["models"])
            body = dict(room="sala", surface="floor", piece="estanteria", point=[240, 240],
                        scale=1, angle=0, snap=False)
            request = Request(server.url + "add", json.dumps(body).encode(),
                              {"Content-Type": "application/json"})
            with urlopen(request, timeout=10) as reply:
                self.assertEqual(len(json.load(reply)["items"]), 1)
        finally:
            server.shutdown()
            server.server_close()

    def test_sharp_depth_is_scaled_to_the_fitted_floor(self):
        scene, screen = self.room_with_screen()
        sharp = match_floor(scene, scene.depth_units * 7)
        np.testing.assert_allclose(sharp, scene.depth_units, rtol=1e-5)
        scene.occluder_units = np.where(screen, 2., sharp)
        self.assertTrue((occlusion_depth(scene)[screen] == 2).all())

    def test_sharp_depth_that_swaps_near_and_far_is_ignored(self):
        scene, _ = self.room_with_screen()
        self.assertIsNotNone(sharp_units(scene, scene.depth_units * 7))
        self.assertIsNone(sharp_units(scene, 1 / scene.depth_units))

    def test_flat_patch_on_the_floor_does_not_hide_furniture(self):
        scene, _ = self.room_with_screen()
        rug = np.zeros(scene.image.shape[:2], bool)
        rug[300:330, 60:150] = True
        scene.masks["floor"][0][rug] = False
        scene.depth_units[rug] *= .96
        self.assertFalse(occlusion_depth(scene)[rug].any())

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
