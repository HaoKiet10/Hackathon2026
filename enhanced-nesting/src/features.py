"""Shape features measured on the original geometry."""

from dataclasses import dataclass
from math import pi

from .geometry import Circle


@dataclass(frozen=True, slots=True)
class Features:
    area: float
    perimeter: float
    width: float
    height: float
    aspect_ratio: float
    centroid: tuple[float, float]
    convex_hull_area: float
    vertex_count: int
    concavity: float


def measure(shape, vertex_count=0):
    if isinstance(shape, Circle):
        radius = shape.radius
        area = pi * radius**2
        return Features(area, 2 * pi * radius, 2 * radius, 2 * radius, 1.0,
                        (shape.x, shape.y), area, 0, 0.0)
    x0, y0, x1, y1 = shape.bounds
    width, height = x1 - x0, y1 - y0
    hull_area = shape.convex_hull.area
    centroid = shape.centroid
    return Features(shape.area, shape.length, width, height,
                    max(width, height) / min(width, height), (centroid.x, centroid.y),
                    hull_area, vertex_count, max(0.0, 1 - shape.area / hull_area))
