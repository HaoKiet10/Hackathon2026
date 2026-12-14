"""Load the competition schema while retaining every source vertex."""

from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path

import numpy as np
from shapely import Polygon

from .features import Features, measure
from .geometry import Circle, Transform, polygon


@dataclass(frozen=True)
class PieceType:
    id: str
    quantity: int
    vertices: np.ndarray | None
    radius: float | None
    features: Features
    anchor: tuple[float, float]

    @cached_property
    def local_vertices(self):
        if self.vertices is not None:
            result = self.vertices - self.anchor
            result.setflags(write=False)
            return result
        return None

    @cached_property
    def preferred_angle(self):
        """Orient a minimum-area bounding rectangle on the axes."""
        if self.radius is not None:
            return 0.0
        hull = np.asarray(Polygon(self.local_vertices).convex_hull.exterior.coords)
        edges = np.diff(hull, axis=0)
        angles = np.degrees(np.arctan2(-edges[:, 1], edges[:, 0])) % 90
        rotated = [Transform(float(angle)).apply(hull) for angle in angles]
        areas = [np.ptp(points, axis=0).prod() for points in rotated]
        return float(angles[np.argmin(areas)])

    def geometry(self, transform=Transform()):
        if self.radius is not None:
            return Circle(transform.x, transform.y, self.radius)
        return Polygon(transform.apply(self.local_vertices))

    def original_transform(self, transform):
        """Convert a transform of local coordinates into a transform of source coordinates."""
        return Transform(x=-self.anchor[0], y=-self.anchor[1]).then(transform)


@dataclass(frozen=True)
class Problem:
    length: float
    width: float
    pieces: tuple[PieceType, ...]

    @cached_property
    def by_id(self):
        return {piece.id: piece for piece in self.pieces}

    @cached_property
    def set_area(self):
        return sum(piece.features.area * piece.quantity for piece in self.pieces)

    @property
    def fabric_area(self):
        return self.length * self.width

    @property
    def area_bound(self):
        return int(self.fabric_area / self.set_area + 1e-10)


def coordinate_array(value, shape):
    if not isinstance(value, (list, tuple)) or np.asarray(value, dtype=object).shape != shape:
        raise ValueError(f"expected numeric coordinates of shape {shape}")
    if any(type(item) not in (int, float) for item in np.asarray(value, dtype=object).flat):
        raise ValueError("coordinates must be JSON numbers")
    result = np.asarray(value, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("coordinates must be finite")
    return result


def positive_number(value):
    if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
        raise ValueError("expected a finite positive number")
    return float(value)


def problem_from_dict(data):
    if not isinstance(data, dict):
        raise ValueError("input must be an object")
    length, width = positive_number(data.get("L")), positive_number(data.get("W"))
    records = data.get("pieces")
    if not isinstance(records, list) or not records:
        raise ValueError("pieces must be a non-empty array")
    result, seen = [], set()
    for index, record in enumerate(records):
        try:
            if not isinstance(record, dict):
                raise ValueError("piece must be an object")
            piece_id, quantity = record.get("id"), record.get("quantity")
            if not isinstance(piece_id, str) or not piece_id or piece_id in seen:
                raise ValueError("expected a unique nonempty piece ID")
            if type(quantity) is not int or quantity < 1:
                raise ValueError("quantity must be a positive integer")
            if ("radius" in record) == ("vertices" in record):
                raise ValueError("provide exactly one of vertices or radius")
            if "radius" in record:
                radius = positive_number(record["radius"])
                features = measure(Circle(0.0, 0.0, radius))
                result.append(PieceType(piece_id, quantity, None, radius, features, (0.0, 0.0)))
            else:
                vertices = record["vertices"]
                if not isinstance(vertices, list) or len(vertices) < 3:
                    raise ValueError("polygon needs at least three vertices")
                vertices = coordinate_array(vertices, (len(vertices), 2))
                anchor = tuple(map(float, vertices[0]))
                features = measure(polygon(vertices - anchor), len(vertices))
                features = Features(features.area, features.perimeter, features.width, features.height,
                                    features.aspect_ratio, tuple(np.asarray(features.centroid) + anchor),
                                    features.convex_hull_area, features.vertex_count, features.concavity)
                vertices.setflags(write=False)
                result.append(PieceType(piece_id, quantity, vertices, None, features, anchor))
            seen.add(piece_id)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"piece {index} ({record.get('id') if isinstance(record, dict) else '?'}): {exc}") from exc
    return Problem(length, width, tuple(result))


def load_problem(path):
    try:
        return problem_from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")))
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
