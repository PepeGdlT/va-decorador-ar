"""Suggest visible horizontal supports using depth and the calibrated ground plane."""
import cv2 as cv
import numpy as np

from .depth import estimate_depth
from .photo_furniture import Support, ground_pose
from .supported_objects import support_plane, support_points


def _geometry(scene, depth):
    wall, floor = scene.reference_planes
    ground = ground_pose(floor, wall, scene.intrinsics, scene.floor_anchor)
    ground_normal = cv.Rodrigues(ground.rotation)[0][:, 2]
    camera_height = -ground.translation.ravel() @ ground_normal
    if camera_height <= 0:
        raise ValueError("La referencia del suelo no deja la cámara por encima de él.")

    y, x = np.indices(depth.shape, dtype=np.float32)
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(scene.intrinsics).T
    downward = -(rays @ ground_normal)
    valid = np.isfinite(depth) & (depth > .05)
    floor_mask = cv.erode(scene.masks["floor"][0].astype(np.uint8), np.ones((9, 9), np.uint8))
    samples = (floor_mask != 0) & valid & (downward > .18)
    if np.count_nonzero(samples) < 400:
        raise ValueError("Se ve demasiado poco suelo para estimar alturas en esta foto.")
    factors = camera_height / (depth * downward)[samples]
    scale = np.median(factors)
    if np.quantile(abs(factors / scale - 1), .75) > .28:
        raise ValueError("La profundidad estimada no encaja suficientemente bien con el suelo.")
    points = rays * np.where(valid, depth * scale / camera_height, 0)[..., None]
    height = 1 + points @ ground_normal
    return points, height, valid


def _horizontal(points, height):
    stride = max(2, round(height.shape[1] / 192))
    dx = points[:, 2 * stride:] - points[:, :-2 * stride]
    dy = points[2 * stride:, :] - points[:-2 * stride, :]
    dz_x = height[:, 2 * stride:] - height[:, :-2 * stride]
    dz_y = height[2 * stride:, :] - height[:-2 * stride, :]
    dx_len = np.linalg.norm(dx, axis=-1)
    dy_len = np.linalg.norm(dy, axis=-1)
    x_flat = (abs(dz_x) <= .004 + .25 * dx_len) & (dx_len < .20) & (dx_len > .002)
    y_flat = (abs(dz_y) <= .004 + .25 * dy_len) & (dy_len < .20) & (dy_len > .002)
    return np.pad(x_flat[stride:-stride] & y_flat[:, stride:-stride], stride)


def _largest_rectangle(mask, min_side):
    """Return the largest fully occupied grid rectangle as exclusive bounds."""
    heights = np.zeros(mask.shape[1] + 1, dtype=int)
    best = None
    best_area = 0
    for y, row in enumerate(mask):
        heights[:-1] = (heights[:-1] + 1) * row
        stack = []
        for x, height in enumerate(heights):
            start = x
            while stack and stack[-1][1] > height:
                start, top = stack.pop()
                width = x - start
                if width >= min_side and top >= min_side and width * top > best_area:
                    best_area = width * top
                    best = start, y + 1 - top, x, y + 1
            if height and (not stack or stack[-1][1] < height):
                stack.append((start, height))
    return best


def _fit_support(scene, region, height, name):
    pose, camera = support_plane(scene, height)
    y, x = np.nonzero(region)
    pixels = np.column_stack((x, y))
    plane = support_points(pose, camera, pixels)
    lower, upper = plane.min(axis=0), plane.max(axis=0)
    density = 150
    grid_size = np.ceil((upper - lower) * density).astype(int) + 1
    if np.any(grid_size < 12) or np.any(grid_size > 500):
        return None
    rotation = cv.Rodrigues(pose.rotation)[0]
    projection = camera.matrix @ np.column_stack((rotation[:, :2], pose.translation))
    grid_transform = np.array([[density, 0, -density * lower[0]],
                               [0, density, -density * lower[1]], [0, 0, 1]])
    grid = cv.warpPerspective(region, grid_transform @ np.linalg.inv(projection), tuple(grid_size),
                              flags=cv.INTER_NEAREST)
    grid = cv.erode(grid, np.ones((5, 5), np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0)
    box = _largest_rectangle(grid, min_side=12)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    if (x1 - x0) * (y1 - y0) < .012 * density**2:
        return None
    corners = np.float32([[x0, y0], [x1 - 1, y0], [x1 - 1, y1 - 1], [x0, y1 - 1]])
    return Support(name, pose, camera, (corners / density + lower).astype(np.float32))


# A pixel labelled floor or wall is an object when it lies this much nearer than its plane.
# Chosen on 16 NYU scenes and half of the ARKitScenes homes, and checked on the other halves.
STRUCTURE_MARGIN = .80
# Anything else this close to a plane is flat: a rug, a window, a television or a missed patch.
FLAT_MARGIN = .93
# Correlation of 1/z that a second depth map needs with the first one to be trusted.
MIN_AGREEMENT = .7


# Agreement and share of the floor needed to trust the plane that the depth map draws.
OWN_TOLERANCE, OWN_SUPPORT = .06, .5


def structure_depth(scene):
    """Depth of the floor and of the nearest wall plane along every ray, in camera heights."""
    h, w = scene.image.shape[:2]
    if not scene.planes:  # nothing to compare with: trust the labels
        return np.zeros((h, w)), np.zeros((h, w))
    y, x = np.indices((h, w), dtype=np.float32)
    inverse = np.linalg.inv(scene.intrinsics)
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ inverse.T
    up = -inverse @ scene.planes[0][0].to_image[:, 1]
    planes = [(up / np.linalg.norm(up), -1.)]
    for wall, _ in scene.planes:
        right, down, origin = (inverse @ wall.to_image).T
        normal = np.cross(right, down)
        planes.append((normal, normal @ origin))
    depths = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for normal, distance in planes:
            z = distance / (rays @ normal)
            depths.append(np.where(z > 0, z, np.inf))
    return depths[0], np.min(depths[1:], axis=0)


def match_floor(scene, depth):
    """Scale another depth map so that its visible floor lies on the fitted floor plane."""
    floor = cv.erode(scene.masks["floor"][0].astype(np.uint8), np.ones((9, 9), np.uint8)) != 0
    floor &= np.isfinite(depth) & (depth > 0)
    if np.count_nonzero(floor) < 400:
        raise ValueError("Se ve demasiado poco suelo para ajustar la profundidad.")
    return np.float32(depth * np.median(structure_depth(scene)[0][floor] / depth[floor]))


def sharp_units(scene, depth):
    """Sharper depth map in the units of the scene, or None if it contradicts the first one.

    Depth Pro draws finer contours, but in some phone photographs it swaps near and far.
    """
    matched = match_floor(scene, depth)
    valid = np.isfinite(matched) & (matched > 0) & (scene.depth_units > 0)
    agreement = np.corrcoef(1 / matched[valid], 1 / scene.depth_units[valid])[0, 1]
    return matched if agreement >= MIN_AGREEMENT else None


def _own_plane(z, region, plane):
    """Nearer of the fitted plane and the plane that the depth map itself draws in ``region``.

    The inverse depth of a plane is linear in the image. Where the map and the fitted plane
    disagree, a smooth stretch of floor must not be taken for an object standing on it.
    """
    y, x = np.nonzero(region & np.isfinite(z) & (z > .05))
    if len(x) < 500:
        return plane
    step = max(1, len(x) // 4000)
    y, x = y[::step], x[::step]
    h, w = z.shape
    design = np.column_stack((x / w, y / h, np.ones(len(x))))
    target = 1 / z[y, x].astype(float)
    generator, best = np.random.default_rng(0), None
    for _ in range(200):
        sample = generator.choice(len(x), 3, replace=False)
        try:
            model = np.linalg.solve(design[sample], target[sample])
        except np.linalg.LinAlgError:
            continue
        inliers = np.abs(design @ model / target - 1) < OWN_TOLERANCE
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None or best.mean() < OWN_SUPPORT:
        return plane
    a, b, c = np.linalg.lstsq(design[best], target[best], rcond=None)[0]
    inverse = a * np.arange(w) / w + (b * np.arange(h) / h)[:, None] + c
    own = np.where(inverse > 1e-3, 1 / np.maximum(inverse, 1e-3), np.inf)
    return np.minimum(plane, own)


def occlusion_depth(scene):
    """Match real z to furniture units. Keep structural surfaces out of the object depth buffer.

    The segmentation often labels chair legs or the gaps of a backrest as floor or wall. Those
    pixels count as objects when their depth is clearly in front of the fitted plane.
    """
    if scene.depth_units is None:
        points, _, _ = _geometry(scene, estimate_depth(scene.image))
        scene.depth_units = np.float32(points[:, :, 2])
    z = scene.depth_units if scene.occluder_units is None else scene.occluder_units
    if z.shape != scene.image.shape[:2]:
        raise ValueError("La profundidad debe estar alineada con la foto.")
    floor, wall = (scene.masks[name][0].astype(bool) for name in ("floor", "wall"))
    floor_depth, wall_depth = structure_depth(scene)
    objects = ~(floor | wall)
    for plane in (floor_depth, wall_depth):
        objects &= (z < FLAT_MARGIN * plane) | (plane == 0)
    objects |= floor & (z < STRUCTURE_MARGIN * _own_plane(z, floor, floor_depth))
    objects |= wall & (z < STRUCTURE_MARGIN * wall_depth)
    return np.where(objects & np.isfinite(z) & (z > .05), z, 0).astype(np.float32)


def usable_floor(scene, occluders):
    """Visible floor, and the floor where a base may stand, also behind a real object.

    A hidden pixel counts when its ray meets the floor well behind the object and before
    the walls. Whether the base touches the object is checked apart, in the ground plane.
    """
    floor = scene.masks["floor"][0].astype(bool)
    z = scene.depth_units if scene.occluder_units is None else scene.occluder_units
    if z is None:
        return floor, floor
    ground, wall = structure_depth(scene)
    reachable = np.isfinite(ground) & (ground > 0) & (ground < 1.02 * wall)
    flat = ~scene.masks["wall"][0].astype(bool) & (abs(z / np.where(reachable, ground, 1) - 1) < .12)
    hidden = (occluders > 0) & (occluders < STRUCTURE_MARGIN * ground)
    seen = floor | (reachable & flat & (occluders == 0))
    return seen, seen | (reachable & hidden)


def detect_supports(scene, depth=None):
    furniture = scene.masks.get("support")
    if furniture is None or not furniture.any():
        return ()
    if depth is None:
        depth = scene.depth_units
    depth = estimate_depth(scene.image) if depth is None else np.asarray(depth)
    if depth.shape != scene.image.shape[:2]:
        raise ValueError("La profundidad debe estar alineada con la foto.")
    points, height, valid = _geometry(scene, depth)
    eligible = valid & furniture & (height >= .18) & (height <= .94)
    mask = (_horizontal(points, height) & eligible).astype(np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask &= eligible
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    minimum = max(450, int(mask.size * .0012))
    supports = []
    for index in np.argsort(-stats[1:, cv.CC_STAT_AREA]) + 1:
        if stats[index, cv.CC_STAT_AREA] < minimum or len(supports) == 5:
            break
        region = (labels == index).astype(np.uint8)
        level = float(np.median(height[region != 0]))
        region[abs(height - level) > .045] = 0
        if np.count_nonzero(region) < minimum:
            continue
        try:
            support = _fit_support(scene, region, level, f"Apoyo detectado {len(supports) + 1}")
        except (ValueError, np.linalg.LinAlgError):
            continue
        if support is not None:
            supports.append(support)
    return tuple(supports)
