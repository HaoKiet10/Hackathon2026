"""Preprocessing for the hybrid solver: centre each piece, drop collinear vertices for the
collision geometry, and grow each piece by half the gap (plus a small margin)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Point, Polygon

from .geometry import GAP, Problem, min_area_rect_angles

MARGIN = 0.01  # mm added to the half-gap; inflated pieces may then overlap by up to PEN_TOL
HALF = GAP / 2 + MARGIN


@dataclass
class Shape:
    type_idx: int
    piece_id: str
    quantity: int
    area: float
    center: np.ndarray  # original-frame point the piece is rotated about
    orig: np.ndarray  # original vertices minus center (for output and sheet limits)
    infl: np.ndarray  # inflated collision polygon minus center
    is_circle: bool
    radius: float
    base_angles: list[float]  # good rotations: min-area bounding rect angle + k*90 degrees


def drop_collinear(v: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    keep = []
    n = len(v)
    for i in range(n):
        a, b, c = v[i - 1], v[i], v[(i + 1) % n]
        cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(cross) > tol * max(1.0, np.hypot(*(c - a))):
            keep.append(b)
    return np.asarray(keep) if len(keep) >= 3 else v


def inflate(v: np.ndarray, d: float) -> np.ndarray:
    """Outward offset by d. Mitre joins contain the exact round offset, so this is conservative.
    Holes created by closing notches are filled (also conservative)."""
    poly = Polygon(v)
    if not poly.is_valid:
        poly = poly.buffer(0)
    g = poly.buffer(d, join_style="mitre", mitre_limit=2.0)
    if g.geom_type != "Polygon":
        g = max(g.geoms, key=lambda p: p.area)
    ext = np.asarray(g.exterior.coords)[:-1]
    if Polygon(ext).exterior.is_ccw is False:
        ext = ext[::-1]
    return drop_collinear(ext)


def circle_polygon(r: float, d: float, segments: int = 48) -> np.ndarray:
    """A polygon that contains the circle of radius r + d (circumscribed)."""
    R = (r + d) / math.cos(math.pi / segments)
    t = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    return np.column_stack([R * np.cos(t), R * np.sin(t)])


def build_shapes(problem: Problem) -> list[Shape]:
    shapes = []
    for i, pt in enumerate(problem.pieces):
        if pt.is_circle:
            shapes.append(Shape(i, pt.id, pt.quantity, pt.area, np.zeros(2), np.zeros((0, 2)),
                                circle_polygon(pt.radius, HALF), True, pt.radius, [0.0]))
            continue
        v = pt.vertices
        center = (v.min(axis=0) + v.max(axis=0)) / 2
        orig = v - center
        infl = inflate(drop_collinear(orig), HALF)
        theta0 = min_area_rect_angles(v)[0][0]
        angles = [(theta0 + k * math.pi / 2) % (2 * math.pi) for k in range(4)]
        shapes.append(Shape(i, pt.id, pt.quantity, pt.area, center, orig, infl, False, 0.0, angles))
    return shapes
