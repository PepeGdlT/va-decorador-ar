"""Accumulate planar decorations and floor furniture in one photograph."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .catalog import ART, RUGS, texture
from .photo_furniture import (MODELS, FurnitureLayer, Support, is_product, prepare_furniture,
                              render_furniture_layers)
from .free_space import free_centers, possible_collision
from .placement import composite, polygon_coverage
from .products import CATALOG, label as product_label
from .raised_surfaces import occlusion_depth, usable_floor
from .wall_snap import against_wall
from .supported_objects import ACCESSORIES, mark_support, prepare_accessory

MAX_HIDDEN = .65  # share of a piece that real objects may cover

MAX_COVERED = .06  # share of a piece against the wall that may overlap a window, door or screen

CHOICES = {
    "wall": tuple((name.capitalize(), name) for name in ART),
    "floor": (*((product_label(name), name) for name in CATALOG),
              *((f"Alfombra · {name}", name) for name in RUGS),
              *((name.replace("_", " ").capitalize() + " · geométrico", name)
                for name in MODELS if not is_product(name))),
    "raised": tuple((name.capitalize(), name) for name in ACCESSORIES),
}


@dataclass(frozen=True)
class FlatLayer:
    surface: str
    asset: np.ndarray
    quad: np.ndarray


class Composition:
    def __init__(self, scene):
        self.scene = scene
        self.occluders = None
        self._floor = None, None  # occluders they were computed with, and the mask
        self.items: list[tuple[str, FlatLayer | FurnitureLayer | Support]] = []
        self.detected_supports: tuple[Support, ...] = ()

    @property
    def floor(self):
        """Pixels where furniture may stand. Grows behind real objects when they can hide it."""
        return self._floors()[1]

    def _floors(self):
        if self.occluders is None or not self.scene.planes:
            return (self.scene.masks["floor"][0],) * 2
        if self._floor[0] is not self.occluders:
            self._floor = self.occluders, usable_floor(self.scene, self.occluders)
        return self._floor[1]

    def hide_behind_objects(self, enabled=True):
        self.occluders = occlusion_depth(self.scene) if enabled else None

    def free_centers(self, model, scale=1., angle=0.):
        return free_centers(self.scene, self.items, model, scale, angle,
                            floor=self.floor, occluders=self.occluders)

    def supports(self):
        for support in self.detected_supports:
            yield f"Foto · {support.name}", support
        for index, (label, layer) in enumerate(self.items):
            if isinstance(layer, Support):
                yield f"{index + 1}. {layer.name}", layer
            elif isinstance(layer, FurnitureLayer):
                for support in layer.supports:
                    yield f"{index + 1}. {label} · {support.name}", support

    def add_marked_support(self, corners, height):
        self.items.append(("Superficie marcada", mark_support(self.scene, corners, height)))

    def prepare(self, surface, name, anchor, *, scale=1., angle=0., vertical=False, support=None):
        if surface not in CHOICES or name not in dict(CHOICES[surface]).values():
            raise ValueError("Esa pieza no corresponde a la superficie elegida.")
        if surface == "raised":
            if not any(candidate is support for _, candidate in self.supports()):
                raise ValueError("Selecciona un apoyo de esta vista.")
            layer = prepare_accessory(name, anchor, support, scale=scale, angle=angle)
        elif name in MODELS:
            wall, floor = self.scene.reference_planes
            layer = prepare_furniture(
                self.floor, floor, wall, self.scene.intrinsics, anchor,
                model=name, scale=scale, yaw=angle,
                camera_height_m=self.scene.camera_height_m,
            )
            if self.occluders is not None:
                self._check_hidden(layer, name, scale)
        else:
            asset = texture(surface, name)
            if surface == "floor" and vertical:
                asset = cv.rotate(asset, cv.ROTATE_90_CLOCKWISE)
            placement, _ = self.scene.place(surface, anchor, .45 * scale, angle=angle, asset=asset)
            layer = FlatLayer(surface, asset, placement.quad)
        if isinstance(layer, FurnitureLayer):
            for _, existing in self.items:
                if isinstance(existing, FurnitureLayer) and existing.attached_to is layer.attached_to:
                    area, _ = cv.intersectConvexConvex(layer.footprint, existing.footprint)
                    if area > 1:
                        raise ValueError("La base coincide con otra pieza del mismo apoyo.")
        label = {"raised": "Objeto", "wall": "Cuadro"}.get(
            surface, "Mueble" if name in MODELS else "Alfombra"
        )
        return f"{label} · {name.replace('_', ' ')}", layer

    def prepare_near(self, name, anchor, *, scale=1., angle=0., snap=False):
        """Furniture at the valid position closest to the anchor, up to 80 cm away.

        Against a wall, positions that leave windows, doors and screens in sight go first.
        """
        def attempt(point):
            turn = angle
            if snap:
                point, turn = against_wall(self.scene, name, point, scale, self.floor)
            return self.prepare("floor", name, point, scale=scale, angle=turn)

        found = reason = None
        try:
            found = attempt(anchor)
            if not snap or not self.covers_opening(found[1]):
                return found
        except ValueError as error:
            reason = error
        _, floor = self.scene.reference_planes
        axes = np.linalg.inv(self.scene.intrinsics) @ floor.to_image[:, :2]
        start = floor.coordinates([anchor])[0]
        unit = (self.scene.camera_height_m or 1.5) * np.linalg.norm(axes, axis=0)
        height, width = self.scene.image.shape[:2]
        for metres in (.15, .3, .5, .8):
            for theta in np.arange(4 if snap else 8) * (np.pi / 2 if snap else np.pi / 4):
                point = floor.to_image @ [*(start + metres * np.array([np.cos(theta), np.sin(theta)]) / unit), 1]
                if point[2] <= .05:
                    continue
                pixel = point[:2] / point[2]
                if not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
                    continue
                try:
                    candidate = attempt(tuple(map(float, pixel)))
                except ValueError:
                    continue
                if not snap or not self.covers_opening(candidate[1]):
                    return candidate
                found = found or candidate
        if found is None:
            raise reason
        return found

    def covers_opening(self, layer):
        """Whether the piece hides a window, a door or a screen of the photograph."""
        openings = self.scene.masks.get("openings")
        if openings is None or not openings.any():
            return False
        drawn, hidden = self._silhouette(layer)
        shown = drawn & ~hidden
        return np.count_nonzero(shown & openings) > MAX_COVERED * np.count_nonzero(drawn)

    def _silhouette(self, layer):
        """Outline of the bounding box of a piece, and the part that real objects hide."""
        points = np.vstack([part[0] for part in layer.parts])
        low, high = points.min(axis=0), points.max(axis=0)
        corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1])
                            for z in (low[2], high[2])])
        outline = cv.convexHull(np.float32(layer.pose.project(corners, layer.camera)))
        drawn = cv.fillConvexPoly(np.zeros(self.scene.image.shape[:2], np.uint8),
                                  np.rint(outline).astype(np.int32), 1) > 0
        if self.occluders is None:
            return drawn, np.zeros_like(drawn)
        distance = layer.pose.camera_points([(low + high) / 2]).ravel()[2]
        return drawn, drawn & (self.occluders > 0) & (self.occluders < distance)

    def _check_hidden(self, layer, name, scale):
        """A base that is not fully in sight must not touch the object that hides it.

        When all of it is on visible floor the editor only warns, since the depth may be off.
        """
        if (polygon_coverage(layer.footprint, self._floors()[0]) < .96
                and possible_collision(self.scene, layer, name, scale, self.occluders)):
            raise ValueError("Ahí chocaría con un objeto de la foto.")
        drawn, hidden = self._silhouette(layer)
        if np.count_nonzero(hidden) > MAX_HIDDEN * np.count_nonzero(drawn):
            raise ValueError("Ahí quedaría casi todo oculto detrás de un objeto.")

    def add(self, surface, name, anchor, **options):
        self.items.append(self.prepare(surface, name, anchor, **options))

    def remove(self, index):
        _, removed = self.items.pop(index)
        supports = (removed,) if isinstance(removed, Support) else getattr(removed, "supports", ())
        self.items[:] = [(label, layer) for label, layer in self.items
                         if not any(getattr(layer, "attached_to", None) is support
                                    for support in supports)]

    def render(self, pending=None, *, lighting=True):
        output = self.scene.image.copy()
        furniture = []
        items = self.items if pending is None else [*self.items, pending]
        for _, layer in items:
            if isinstance(layer, FurnitureLayer):
                furniture.append(layer)
            elif isinstance(layer, FlatLayer):
                composite(output, layer.asset, layer.quad,
                          self.scene.masks[layer.surface][0], layer.surface)
        if furniture:
            output = render_furniture_layers(output, self._floors()[0], furniture,
                                             lighting=lighting, depth_map=self.occluders)
        return output
