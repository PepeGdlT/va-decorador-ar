from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from decorador_ar.panorama import perspective_view, prepare_zind_sample
from decorador_ar.image_io import read_image, write_image


class PanoramaTest(unittest.TestCase):
    def test_zero_yaw_looks_at_equirectangular_center(self):
        panorama = np.zeros((180, 360, 3), np.uint8)
        panorama[:, :, 0] = np.arange(360, dtype=np.uint16) % 256
        view = perspective_view(panorama, 0, size=(101, 81))
        self.assertLess(abs(int(view[40, 50, 0]) - 180), 2)

    def test_yaw_rotates_center_ray(self):
        panorama = np.zeros((180, 360, 3), np.uint8)
        panorama[:, :, 0] = np.arange(360, dtype=np.uint16) % 256
        positive = perspective_view(panorama, 90, size=(101, 81))
        negative = perspective_view(panorama, -90, size=(101, 81))
        self.assertLess(abs(int(positive[40, 50, 0]) - 14), 2)
        self.assertLess(abs(int(negative[40, 50, 0]) - 90), 2)

    def test_changed_view_is_rendered_again(self):
        panorama = np.zeros((90, 180, 3), np.uint8)
        panorama[:, 90:] = 255
        with TemporaryDirectory() as folder:
            raw = Path(folder) / "data/raw/zind-sample"
            raw.mkdir(parents=True)
            (raw / "zind_data.json").write_text("{}")
            write_image(raw / "pano.png", panorama)
            path, = prepare_zind_sample(folder, views=[("pano.png", 60, 0, "vista.jpg")])
            self.assertGreater(read_image(path).mean(), 200)
            stamp = path.stat().st_mtime_ns
            prepare_zind_sample(folder, views=[("pano.png", 60, 0, "vista.jpg")])
            self.assertEqual(path.stat().st_mtime_ns, stamp)
            prepare_zind_sample(folder, views=[("pano.png", -60, 0, "vista.jpg")])
            self.assertLess(read_image(path).mean(), 55)


if __name__ == "__main__":
    unittest.main()
