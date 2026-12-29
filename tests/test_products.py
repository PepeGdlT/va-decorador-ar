import unittest

import cv2 as cv
import numpy as np

from decorador_ar.composition import Composition
from decorador_ar.editor_web import EditorSession
from decorador_ar.geometry import Camera, Pose
from decorador_ar.notebook_workflow import Scene
from decorador_ar.photo_furniture import model_size
from decorador_ar.products import CATALOG, Mesh, load_mesh, tangent_frame
from decorador_ar.rectification import room_planes
from decorador_ar.textured import draw_textured, rasterize
from decorador_ar.wall_snap import against_wall, has_back, wall_lines


def room(height=1.25):
    k = np.array([[300., 0, 240], [0, 300., 180], [0, 0, 1]])
    ground = np.array([[-4., -1, 1], [4, -1, 1], [4, -1, 8], [-4, -1, 8]])
    planes = room_planes(ground, 2.5, k @ np.diag([1., -1., 1.]), [1, 0, 0])
    floor = np.indices((360, 480))[0] >= 222
    return Scene(np.full((360, 480, 3), 200, np.uint8), {"floor": (floor, None), "wall": (~floor, None)},
                 planes, (240, 120), (240, 290), .4, k, camera_height_m=height)


def quad_mesh(texture):
    points = np.float32([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
    uv = np.float32([[0, 1], [1, 1], [1, 0], [0, 0]])
    faces = np.int32([[0, 1, 2], [0, 2, 3]])
    flat = np.full((8, 8, 3), (255, 128, 128), np.uint8)
    rough = np.full((8, 8, 3), (0, 255, 0), np.uint8)
    return Mesh(points, np.float32([[0, 0, 1]] * 4), uv, faces, np.zeros(2, np.uint8),
                (((texture,), (flat,), (rough,)),), *tangent_frame(points, uv, faces))


class ProductsTest(unittest.TestCase):
    def test_meshes_match_the_catalogue(self):
        self.assertGreaterEqual(len(CATALOG), 15)
        for name, entry in CATALOG.items():
            points = load_mesh(name).points
            np.testing.assert_allclose(np.ptp(points, axis=0), entry["medidas_m"], atol=1e-3)
            self.assertAlmostEqual(float(points[:, 2].min()), 0, places=4)

    def test_rasterizer_agrees_with_reference_and_keeps_shared_edges_closed(self):
        square = np.array([[2., 2.], [28., 3.], [27., 25.], [3., 26.]])
        xy = square[[[0, 1, 2], [0, 2, 3]]]
        owner, _ = rasterize(xy, np.ones((2, 3)), 32, 32)
        y, x = np.mgrid[:32, :32]
        inside = np.ones((32, 32), bool)
        for a, b in zip(square, np.roll(square, -1, 0)):
            inside &= (b[0]-a[0]) * (y-a[1]) - (b[1]-a[1]) * (x-a[0]) >= -1e-6
        np.testing.assert_array_equal(owner >= 0, inside)
        near, depth = rasterize(np.concatenate((xy, xy)), np.repeat([[1.], [1.], [2.], [2.]], 3, 1), 32, 32)
        self.assertTrue((near[inside] >= 2).all())
        np.testing.assert_allclose(depth[inside], 2)

    def test_texture_is_upright_and_perspective_correct(self):
        texture = np.zeros((64, 64, 3), np.uint8)
        texture[:32, :, 2] = 255   # upper half red
        texture[32:, :, 0] = 255   # lower half blue
        k = np.array([[100., 0, 80], [0, 100., 80], [0, 0, 1]])
        camera = Camera(k, np.zeros(5), (160, 160))
        tilt = cv.Rodrigues(np.array([np.pi - .9, 0., 0.]))[0]   # far edge = upper half
        pose = Pose(cv.Rodrigues(tilt)[0], np.array([[0.], [0.], [4.]]))
        image = np.zeros((160, 160, 3), np.uint8)
        mesh = quad_mesh(texture)
        draw_textured(image, mesh.points, mesh, pose, camera, inverse_depth=np.zeros((160, 160), np.float32))
        column = image[:, 80]
        seam = pose.project(np.zeros((1, 3)), camera)[0, 1]
        upper, lower = column[:, 2] > column[:, 0], column[:, 0] > column[:, 2]
        self.assertTrue(upper.any() and lower.any())
        self.assertLess(np.nonzero(upper)[0].max(), np.nonzero(lower)[0].min())
        self.assertLess(abs(np.nonzero(lower)[0].min() - seam), 2)

    def test_real_size_follows_the_camera_height(self):
        np.testing.assert_allclose(model_size("sofa_gris", 1, 1.25) * 1.25, CATALOG["sofa_gris"]["medidas_m"])
        np.testing.assert_allclose(model_size("sofa", 1, 1.25), model_size("sofa", 1, 2.))
        widths = []
        for height in (1., 2.):
            composition = Composition(room(height))
            composition.add("floor", "sofa_gris", (240, 290))
            layer = composition.items[0][1]
            widths.append(np.linalg.norm(layer.footprint[1] - layer.footprint[0]))
        self.assertGreater(widths[0], 1.8 * widths[1])

    def test_occlusion_and_supports(self):
        scene = room()
        composition = Composition(scene)
        composition.add("floor", "mesa_comedor", (240, 290))
        support = composition.items[0][1].supports[-1]
        composition.add("raised", "taza", tuple(support.center), support=support)
        drawn = composition.render(lighting=False)
        self.assertTrue((drawn != scene.image).any())
        composition.occluders = np.full(scene.image.shape[:2], .1, np.float32)
        scene.masks["floor"] = (np.zeros((360, 480), bool), None)
        np.testing.assert_array_equal(composition.render(lighting=False), scene.image)

    def test_snapped_furniture_is_parallel_and_close_to_its_wall(self):
        scene = room()
        scene.masks["floor"][0][217:] = True
        # Click near the back wall, where the visible floor ends (row 217), and near the right-hand
        # one (x = 4), whose edge is not visible.
        for click, wall_axis, wall_at in (((240, 224), 2, 300 / 37), ((425, 226), 0, 4.)):
            point, angle = against_wall(scene, "sofa_mostaza", click)
            _, layer = Composition(scene).prepare("floor", "sofa_mostaza", point, angle=angle)
            rotation = cv.Rodrigues(layer.pose.rotation)[0]
            back = rotation[:, 1]
            self.assertAlmostEqual(back[wall_axis], 1., places=5)
            half = model_size("sofa_mostaza", 1., 1.25)[1] / 2
            gap = wall_at - (layer.pose.translation[wall_axis, 0] + half)
            self.assertGreater(gap * 1.25, .01)
            self.assertLess(gap * 1.25, .1)

    def test_editor_snaps_only_when_asked(self):
        editor = EditorSession({"a": room()}, ".")
        data = {"room": "a", "surface": "floor", "piece": "estanteria_nogal", "point": [240, 235],
                "scale": 1, "angle": 30}
        editor.rooms["a"].scene.masks["floor"][0][217:] = True
        editor.dispatch("add", data)
        rotation = cv.Rodrigues(editor.rooms["a"].items[0][1].pose.rotation)[0]
        self.assertLess(rotation[2, 1], .9)
        editor.dispatch("remove", {**data, "index": 0})
        self.assertTrue(has_back("estanteria_nogal") and not has_back("mesa_centro"))
        editor.dispatch("add", {**data, "snap": True})
        rotation = cv.Rodrigues(editor.rooms["a"].items[0][1].pose.rotation)[0]
        self.assertAlmostEqual(rotation[2, 1], 1., places=5)

    def test_wall_line_follows_the_visible_floor_edge(self):
        scene = room()
        # The real back wall is 10 degrees off the fitted one and 0.8 camera heights closer.
        y, x = np.indices((360, 480))
        with np.errstate(divide="ignore"):
            z = 300 / np.maximum(y - 180., 1e-6)
        across = (x - 240) / 300 * z
        real = 7.2 - np.tan(np.radians(10)) * across
        floor = (y > 185) & (z < real) & (np.abs(across) < 4)
        scene.masks["floor"], scene.masks["wall"] = (floor, None), (~floor, None)
        self.assertEqual(len(wall_lines(scene)), len(scene.planes))
        start, right, _, length = max(wall_lines(scene), key=lambda line: (line[0] + line[1] * line[3] / 2)[2])
        for part in (.3, .5, .7):
            point = start + part * length * right
            self.assertAlmostEqual(point[2], 7.2 - np.tan(np.radians(10)) * point[0], delta=.15)

    def test_snapping_leaves_openings_in_sight(self):
        scene = room()
        scene.masks["floor"][0][217:] = True
        click = 240, 224
        composition = Composition(scene)
        _, blocked = composition.prepare_near("estanteria_nogal", click, snap=True)
        self.assertFalse(composition.covers_opening(blocked))
        window = np.zeros((360, 480), bool)
        window[140:200, 235:245] = True
        scene.masks["openings"] = window
        self.assertTrue(composition.covers_opening(blocked))
        _, moved = composition.prepare_near("estanteria_nogal", click, snap=True)
        self.assertFalse(composition.covers_opening(moved))
        # With no better place nearby the piece still goes where it was asked.
        window[:] = True
        _, layer = composition.prepare_near("estanteria_nogal", click, snap=True)
        np.testing.assert_allclose(layer.footprint, blocked.footprint)
        editor = EditorSession({"a": scene}, ".")
        state = editor.dispatch("add", {"room": "a", "surface": "floor", "piece": "estanteria_nogal",
                                        "point": list(click), "scale": 1, "angle": 0, "snap": True})
        self.assertIn("ventana", state["warning"])

    def test_editor_keeps_real_products_at_real_size(self):
        editor = EditorSession({"a": room()}, ".")
        data = {"room": "a", "surface": "floor", "piece": "sofa_gris", "point": [240, 290],
                "scale": 1.6, "angle": 180}
        state = editor.dispatch("height", {**data, "metres": 1.4})
        self.assertEqual(state["camera_height"], 1.4)
        editor.dispatch("add", data)
        height = np.ptp(editor.rooms["a"].items[0][1].parts[0][0][:, 2]) * 1.4
        self.assertAlmostEqual(height, CATALOG["sofa_gris"]["medidas_m"][2], places=3)
        with self.assertRaisesRegex(ValueError, "Quita los productos"):
            editor.dispatch("height", {**data, "metres": 1.})


if __name__ == "__main__":
    unittest.main()
