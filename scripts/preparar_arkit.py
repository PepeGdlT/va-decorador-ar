"""Descarga una foto por espacio de ARKitScenes con su cámara, vertical y profundidad láser.

    python scripts/preparar_arkit.py --espacios 60

Los ZIP originales ocupan cientos de megas por vídeo. Aquí se leen por rangos HTTP y solo
se traen los fotogramas necesarios. De cada espacio se prueban doce fotogramas repartidos por
el primer vídeo con la cámara poco inclinada. El suelo es el nivel más bajo de todos ellos y
se elige la foto que muestra más suelo y pared según el láser, sin primeros planos. La elección no usa ninguna predicción nuestra. Datos de Apple, uso no comercial:
https://github.com/apple/ARKitScenes
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from pathlib import Path
import sys
from urllib.request import Request, urlopen
import zipfile

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from decorador_ar.planes import pixel_rays  # noqa: E402

BASE = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw/Validation"
SPLITS = ("https://raw.githubusercontent.com/apple/ARKitScenes/main/"
          "depth_upsampling/upsampling_train_val_splits.csv")
FOLDER = ROOT / "data/raw/arkitscenes"
SIZE = (960, 720)   # las originales miden 1920 x 1440


def fetch(url, start=None, stop=None):
    headers = {"User-Agent": "decorador-ar"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{stop}"
    with urlopen(Request(url, headers=headers), timeout=60) as response:
        return response.read(), response.headers


class RemoteFile(io.RawIOBase):
    """Read-only file over HTTP ranges, with one read-ahead block."""

    def __init__(self, url, block=1 << 18):
        self.url, self.block, self.position = url, block, 0
        self.start, self.data = 0, b""
        with urlopen(Request(url, method="HEAD", headers={"User-Agent": "decorador-ar"}),
                     timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def read(self, count=-1):
        stop = self.size if count < 0 else min(self.size, self.position + count)
        if stop <= self.position:
            return b""
        if not (self.start <= self.position and stop <= self.start + len(self.data)):
            last = min(self.size, max(stop, self.position + self.block)) - 1
            self.data, _ = fetch(self.url, self.position, last)
            self.start = self.position
        result = self.data[self.position - self.start:stop - self.start]
        self.position = stop
        return result


def decode(archive, name, flags):
    return cv.imdecode(np.frombuffer(archive.read(name), np.uint8), flags)


def stamps(archive, suffix):
    return {float(Path(n).stem.rsplit("_", 1)[1]): n
            for n in archive.namelist() if n.endswith(suffix)}


def trajectory(url):
    """Times, world-to-camera rotations and camera heights. World z points up."""
    rows = np.array([[float(v) for v in line.split()]
                     for line in fetch(url)[0].decode().splitlines() if line.strip()])
    levels = [-(cv.Rodrigues(row[1:4])[0].T @ row[4:7])[2] for row in rows]
    return rows[:, 0], rows[:, 1:4], np.array(levels)


def surfaces(depth, k, up):
    """Floor and wall masks, floor height and points measured by the laser."""
    h, w = depth.shape
    y, x = np.indices(depth.shape)
    points = (pixel_rays(np.column_stack((x.ravel(), y.ravel())), k)
              * depth.ravel()[:, None]).reshape(h, w, 3)
    s = 4
    dx, dy = np.zeros_like(points), np.zeros_like(points)
    dx[:, s:-s] = points[:, 2 * s:] - points[:, :-2 * s]
    dy[s:-s] = points[2 * s:] - points[:-2 * s]
    normal = np.cross(dx, dy)
    normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-9)
    valid = cv.erode((depth > .1).astype(np.uint8), np.ones((2 * s + 1,) * 2, np.uint8)) > 0
    # Holes and depth edges give meaningless normals.
    valid &= (np.linalg.norm(dx, axis=2) < .1 * depth) & (np.linalg.norm(dy, axis=2) < .2 * depth)
    rise = abs(normal @ up)
    level = points @ up
    flat = valid & (rise > np.cos(np.radians(12))) & (level < 0)
    if flat.sum() < .02 * depth.size:
        return None
    # The floor is the lowest large horizontal surface.
    bins = np.arange(level[flat].min(), .03, .03)
    if len(bins) < 2:
        return None
    count, _ = np.histogram(level[flat], bins)
    big = np.nonzero(count > max(.25 * count.max(), .005 * depth.size))[0][0]
    near = flat & (abs(level - (bins[big] + .015)) < .06)
    if not near.any():
        return None
    height = -float(np.median(level[near]))
    floor = flat & (abs(level + height) < .04)
    wall = valid & (rise < np.sin(np.radians(12))) & (level > -height + .1)
    return floor, wall, height


def prepare(row):
    visit, video = row
    target = FOLDER / f"arkit_{visit}.npz"
    if target.exists():
        return visit, "ya estaba"
    root = f"{BASE}/{video}"
    depths = zipfile.ZipFile(RemoteFile(f"{root}/highres_depth.zip"))
    cameras = zipfile.ZipFile(RemoteFile(f"{root}/wide_intrinsics.zip"))
    depth_at, camera_at = stamps(depths, ".png"), stamps(cameras, ".pincam")
    times, rotations, levels = trajectory(f"{root}/lowres_wide.traj")
    options = []
    for stamp in sorted(depth_at.keys() & camera_at.keys()):
        near = np.argmin(abs(times - stamp))
        if abs(times[near] - stamp) > .05:
            continue
        up = cv.Rodrigues(rotations[near])[0][:, 2]
        # The phone may be held in any of four orientations.
        sides = [-up[1], up[0], up[1], -up[0]]
        turn = int(np.argmax(sides))
        upright = sides[turn] / np.hypot(up[0], up[1]) > np.cos(np.radians(12))
        # up[2] is minus the sine of the downward tilt.
        if upright and -np.sin(np.radians(35)) < up[2] < 0:
            options.append((stamp, up, turn, levels[near]))
    if not options:
        return visit, "sin fotogramas con la cámara erguida"
    chosen = [options[i] for i in np.unique(np.linspace(0, len(options) - 1, 12).astype(int))]
    views = []
    for stamp, up, turn, level in chosen:
        values = [float(v) for v in cameras.read(camera_at[stamp]).split()]
        w, h, fx, fy, cx, cy = values
        depth = decode(depths, depth_at[stamp], cv.IMREAD_UNCHANGED).astype(np.float32) / 1000
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
        scale = np.array([[SIZE[0] / w, 0, (SIZE[0] / w - 1) / 2],
                          [0, SIZE[1] / h, (SIZE[1] / h - 1) / 2], [0, 0, 1]])
        depth = cv.resize(depth, SIZE, interpolation=cv.INTER_NEAREST)
        k, depth, up = rotate(scale @ k, depth, up, turn)
        found = surfaces(depth, k, up)
        if found is None:
            continue
        floor, wall, height = found
        views.append((min(floor.mean(), wall.mean()), level - height, np.median(depth[depth > .1]),
                      stamp, turn, k, depth, up, height, floor, wall))
    # A sofa can be the lowest surface of one photograph, not of the whole video.
    ground = min((view[1] for view in views), default=0)
    views = [view for view in views
             if view[0] >= .05 and view[1] < ground + .08 and view[2] >= 1.5]
    if not views:
        return visit, "sin suelo y pared suficientes"
    *_, stamp, turn, k, depth, up, height, floor, wall = max(views, key=lambda view: view[0])
    pictures = zipfile.ZipFile(RemoteFile(f"{root}/wide.zip"))
    names = stamps(pictures, ".png")
    image = cv.resize(decode(pictures, names[stamp], cv.IMREAD_COLOR), SIZE,
                      interpolation=cv.INTER_AREA)
    image = np.ascontiguousarray(np.rot90(image, turn))
    cv.imwrite(str(target.with_suffix(".png")), image)
    np.savez_compressed(target, k=k, depth=depth, up=up, height=height, floor=floor, wall=wall,
                        video=video, stamp=stamp, turn=turn)
    return visit, f"foto {stamp:.3f}, cámara a {height:.2f} m"


def rotate(k, array, up, turn):
    """Turn the photograph ``turn`` times 90 degrees anticlockwise, with its camera."""
    for _ in range(turn):
        width = array.shape[1]
        array = np.rot90(array)
        # (x, y) -> (y, width - 1 - x)
        k = np.array([[k[1, 1], 0, k[1, 2]], [0, k[0, 0], width - 1 - k[0, 2]], [0, 0, 1]])
        up = np.array([up[1], -up[0], up[2]])
    return k, np.ascontiguousarray(array), up


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--espacios", type=int, default=107)
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    visits = {}
    for row in csv.DictReader(io.StringIO(fetch(SPLITS)[0].decode())):
        if row["fold"] == "Validation":
            visits.setdefault(row["visit_id"], row["video_id"])
    names = sorted(visits)
    order = np.random.default_rng(42).permutation(len(names))[:args.espacios]

    def safe(row):
        try:
            return prepare(row)
        except (OSError, zipfile.BadZipFile, KeyError) as error:
            return row[0], f"ERROR {error!r}"

    with ThreadPoolExecutor(12) as pool:
        for visit, note in pool.map(safe, [(names[i], visits[names[i]]) for i in order]):
            print(visit, note, flush=True)
    print(len(list(FOLDER.glob("*.npz"))), "espacios preparados")


if __name__ == "__main__":
    main()
