"""Actual geometries and rigid transformations, in millimeters."""

from dataclasses import dataclass
from math import cos, hypot, radians, sin

import numpy as np
from shapely import Point, Polygon, is_valid_reason
from shapely.affinity import translate

GAP = 1.0
EPS = 1e-6
SEARCH_GAP = GAP + 1e-4


@dataclass(frozen=True, slots=True)
class Circle:
    x: float
    y: float
    radius: float

    @property
    def bounds(self):
        return self.x - self.radius, self.y - self.radius, self.x + self.radius, self.y + self.radius


Geometry = Polygon | Circle


@dataclass(frozen=True, slots=True)
class Transform:
    angle: float = 0.0
    x: float = 0.0
    y: float = 0.0

    def apply(self, vertices):
        theta = radians(self.angle)
        c, s = cos(theta), sin(theta)
        return np.asarray(vertices) @ np.array([[c, s], [-s, c]]) + (self.x, self.y)

    def then(self, outer):
        x, y = outer.apply((self.x, self.y))
        return Transform((self.angle + outer.angle) % 360, float(x), float(y))


def polygon(vertices):
    result = Polygon(vertices)
    if not result.is_valid or result.area <= 0:
        raise ValueError(f"invalid polygon: {is_valid_reason(result)}")
    return result


def move(shape, x, y):
    if isinstance(shape, Circle):
        return Circle(shape.x + x, shape.y + y, shape.radius)
    return translate(shape, x, y)


def distance(a, b):
    if isinstance(a, Circle) and isinstance(b, Circle):
        return max(0.0, hypot(a.x - b.x, a.y - b.y) - a.radius - b.radius)
    if isinstance(a, Circle):
        a, b = b, a
    if isinstance(b, Circle):
        return max(0.0, a.distance(Point(b.x, b.y)) - b.radius)
    return a.distance(b)


def intersects(a, b):
    return distance(a, b) == 0


def box_distance(a, b):
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return hypot(dx, dy)


def envelope(bounds):
    boxes = np.asarray(bounds)
    lo = boxes[:, :2].min(axis=0)
    hi = boxes[:, 2:].max(axis=0)
    return tuple(map(float, (*lo, *hi)))


def fits(bounds, length, width, tolerance=EPS):
    x0, y0, x1, y1 = bounds
    return min(x0, y0) >= -tolerance and x1 <= length + tolerance and y1 <= width + tolerance


def rotation_angles(step):
    if not 0 < step <= 360:
        raise ValueError("rotation step must be in (0, 360]")
    # Bound pathological inputs without limiting normal subdegree experiments.
    if step < 0.1:
        raise ValueError("rotation step must be at least 0.1 degrees")
    return tuple(float(angle) for angle in np.arange(0, 360, step))


def fit_rigid(original, submitted):
    """Least-squares proper rotation and translation with matched vertex order."""
    a = original[:, 0] + 1j * original[:, 1]
    b = submitted[:, 0] + 1j * submitted[:, 1]
    ca, cb = a.mean(), b.mean()
    correlation = np.vdot(a - ca, b - cb)
    unit_rotation = correlation / abs(correlation) if correlation else 1.0
    fitted = (a - ca) * unit_rotation + cb
    error = float(np.abs(b - fitted).max())
    return np.column_stack((fitted.real, fitted.imag)), error
