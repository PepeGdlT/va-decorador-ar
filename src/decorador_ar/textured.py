"""Software rasteriser for textured triangle meshes: z-buffer, normal maps and antialiasing."""
import cv2 as cv
import numpy as np

SAMPLES = 2             # subpixels per side
GAMMA = 2.2
KEY_LIGHT = np.array([-.40, -.55, .73])   # in furniture axes: front, left and above
KEY_LIGHT = KEY_LIGHT / np.linalg.norm(KEY_LIGHT)


def _cross(u, v):
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def _spans(xy, width, height):
    """Expand triangles of positive area into the pixels whose centre they cover."""
    top = np.maximum(np.ceil(xy[:, :, 1].min(axis=1)), 0).astype(np.int64)
    bottom = np.minimum(np.floor(xy[:, :, 1].max(axis=1)), height - 1).astype(np.int64)
    rows = np.maximum(bottom - top + 1, 0)
    triangle = np.repeat(np.arange(len(xy)), rows)
    y = np.arange(len(triangle)) - np.repeat(np.cumsum(rows) - rows, rows) + top[triangle]
    left = np.zeros(len(triangle))
    right = np.full(len(triangle), width - 1.)
    for i in range(3):
        a, b = xy[:, i], xy[:, (i + 1) % 3]
        # Each edge keeps the half plane slope * x + offset >= 0.
        slope = (a[:, 1] - b[:, 1])[triangle]
        offset = ((b[:, 0] - a[:, 0])[triangle] * (y - a[triangle, 1])
                  + (b[:, 1] - a[:, 1])[triangle] * a[triangle, 0])
        with np.errstate(divide="ignore", invalid="ignore"):
            cut = -offset / slope
        left = np.where(slope > 0, np.maximum(left, cut), left)
        right = np.where(slope < 0, np.minimum(right, cut), right)
        right = np.where((slope == 0) & (offset < 0), -1., right)
    start = np.ceil(left - 1e-7).astype(np.int64)
    count = np.maximum(np.floor(right + 1e-7).astype(np.int64) - start + 1, 0)
    row = np.repeat(np.arange(len(triangle)), count)
    x = np.arange(len(row)) - np.repeat(np.cumsum(count) - count, count) + start[row]
    return triangle[row], x, y[row]


def rasterize(xy, inverse_z, width, height):
    """Nearest triangle (-1 if none) and its 1/z for every pixel of front-facing triangles."""
    nearest = np.zeros(width * height)
    owner = np.full(width * height, -1, np.int64)
    origin, u, v = xy[:, 0], xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    area = _cross(u, v)
    valid = np.flatnonzero(area > 1e-9)
    # 1/z is affine on the image: value = origin + gx * x + gy * y.
    d1, d2 = inverse_z[:, 1] - inverse_z[:, 0], inverse_z[:, 2] - inverse_z[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        gx = (d1 * v[:, 1] - d2 * u[:, 1]) / area
        gy = (d2 * u[:, 0] - d1 * v[:, 0]) / area
    triangle, x, y = _spans(xy[valid], width, height)
    triangle = valid[triangle]
    value = (inverse_z[triangle, 0] + gx[triangle] * (x - origin[triangle, 0])
             + gy[triangle] * (y - origin[triangle, 1]))
    pixel = y * width + x
    np.maximum.at(nearest, pixel, value)
    front = value >= nearest[pixel]
    owner[pixel[front]] = triangle[front]
    return owner.reshape(height, width), nearest.reshape(height, width)


def _sample(pyramid, uv, footprint):
    """Bilinear lookup in the level whose texels are about as large as the pixels."""
    level = np.round(np.log2(max(footprint, 1e-6) * pyramid[0].shape[0]))
    image = pyramid[int(np.clip(level, 0, len(pyramid) - 1))]
    h, w = image.shape[:2]
    # remap limits each side to 32767 values.
    padded = -len(uv) % 4096
    grid = [np.pad(np.float32((uv[:, axis] % 1) * side - .5), (0, padded)).reshape(-1, 4096)
            for axis, side in ((0, w), (1, h))]
    return cv.remap(image, *grid, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP).reshape(-1, 3)[:len(uv)]


def _shade(mesh, faces, weights, positions, eye, unit, footprint):
    uv = np.einsum("ij,ijk->ik", weights, mesh.uv[mesh.faces[faces]])
    normal = np.einsum("ij,ijk->ik", weights, mesh.normals[mesh.faces[faces]])
    groups = mesh.groups[faces]
    albedo, relief, surface = (np.empty((len(faces), 3), np.float32) for _ in range(3))
    for index, material in enumerate(mesh.materials):
        chosen = groups == index
        if chosen.any():
            for target, pyramid in zip((albedo, relief, surface), material):
                target[chosen] = _sample(pyramid, uv[chosen], footprint)
    # Files are BGR: channel 2 is the tangent, 1 the bitangent and 0 the normal.
    bump = relief / 127.5 - 1
    normal = (mesh.tangents[faces] * bump[:, 2:] + mesh.bitangents[faces] * bump[:, 1:2]
              + normal * np.maximum(bump[:, :1], .05))
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    metal, rough = surface[:, 0] / 255, np.clip(surface[:, 1] / 255, .08, 1)
    view = eye - positions
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    half = view + KEY_LIGHT
    half /= np.maximum(np.linalg.norm(half, axis=1, keepdims=True), 1e-9)
    diffuse = np.maximum(normal @ KEY_LIGHT, 0)
    # Broad ambient light, weaker for surfaces that face the floor or lie close to it.
    ambient = .62 + .26 * normal[:, 2] + .12 * np.maximum(np.einsum("ij,ij->i", normal, view), 0)
    ambient *= 1 - .45 * np.exp(-np.maximum(positions[:, 2], 0) / (.10 * unit))
    gloss = (np.maximum(np.einsum("ij,ij->i", normal, half), 0) ** (2 / rough ** 2)
             * (.10 + .25 * metal) * (1 - rough) * (diffuse > 0))
    linear = (albedo / 255) ** GAMMA * (.72 * ambient + .52 * diffuse)[:, None] + gloss[:, None]
    return np.clip(linear, 0, 1) ** (1 / GAMMA) * 255


def draw_textured(frame, points, mesh, pose, camera, *, inverse_depth, light=1.):
    """Draw ``points`` (the vertices of ``mesh`` in scene units) in front of ``inverse_depth``."""
    local = pose.camera_points(points)
    pixels = pose.project(points, camera)
    x0, y0 = np.maximum(np.floor(pixels.min(axis=0)).astype(int) - 1, 0)
    x1, y1 = np.minimum(np.ceil(pixels.max(axis=0)).astype(int) + 2, frame.shape[1::-1])
    if x1 <= x0 or y1 <= y0:
        return
    width, height = (x1 - x0) * SAMPLES, (y1 - y0) * SAMPLES
    fine = (pixels - [x0, y0] + .5) * SAMPLES - .5
    corners = local[mesh.faces]
    outward = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    facing = np.einsum("ij,ij->i", outward, corners[:, 0]) < 0
    front = np.flatnonzero(facing & (corners[:, :, 2] > .02).all(axis=1))
    # Reversed so that front faces have positive area once y points down.
    order = mesh.faces[front][:, [0, 2, 1]]
    xy = fine[order]
    inverse_z = 1 / local[order, 2]
    owner, nearest = rasterize(xy, inverse_z, width, height)
    behind = np.repeat(np.repeat(inverse_depth[y0:y1, x0:x1], SAMPLES, 0), SAMPLES, 1)
    visible = (owner >= 0) & (nearest > behind)
    y, x = np.nonzero(visible)
    if not len(x):
        return
    chosen = owner[y, x]
    origin, u, v = xy[:, 0], xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    area = _cross(u, v)
    offset = np.column_stack((x, y)) - origin[chosen]
    second = _cross(offset, v[chosen]) / area[chosen]
    third = _cross(u[chosen], offset) / area[chosen]
    # Perspective-correct weights, back in the order of mesh.faces.
    weights = np.column_stack((1 - second - third, second, third)) * inverse_z[chosen]
    weights = np.clip(weights / weights.sum(axis=1, keepdims=True), 0, 1)[:, [0, 2, 1]]
    faces = front[chosen]
    positions = np.einsum("ij,ijk->ik", weights, points[mesh.faces[faces]])
    # Median size of a subpixel on the texture, to pick the pyramid level.
    uv = mesh.uv[order]
    texels = np.abs(_cross(uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]))
    footprint = np.sqrt(np.median((texels / np.maximum(area, 1e-6))[chosen]))
    eye = -cv.Rodrigues(pose.rotation)[0].T @ pose.translation.ravel()
    unit = np.linalg.norm(np.ptp(points, axis=0)) / np.linalg.norm(np.ptp(mesh.points, axis=0))
    color = np.clip(_shade(mesh, faces, weights, positions, eye, unit, footprint) * light, 0, 255)

    canvas = np.zeros((height, width, 3), np.float32)
    canvas[y, x] = color
    shape = (y1 - y0, SAMPLES, x1 - x0, SAMPLES)
    alpha = visible.reshape(shape).mean(axis=(1, 3))
    tile = frame[y0:y1, x0:x1]
    tile[:] = np.rint(tile * (1 - alpha[..., None]) + canvas.reshape(*shape, 3).mean(axis=(1, 3)))
    covered = alpha >= .5
    depth = np.where(visible, nearest, 0).reshape(shape).max(axis=(1, 3))
    inverse_depth[y0:y1, x0:x1][covered] = depth[covered]
