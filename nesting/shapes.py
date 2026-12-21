"""Preprocessing for the hybrid solver: centre each piece, drop collinear vertices for the
collision geometry, and grow each piece by half the gap (plus a small margin)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Point, Polygon

from .geometry import GAP, Problem, min_area_rect_angles

MARGIN = 0.01  # mm added to the half-gap; inflated pieces may then overlap by up to PEN_TOL
SIMPLIFY_BUDGET = 0.001  # outward simplification may add up to 0.1% of a piece's area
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


def _cross(o, a, b):
    return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

def _line_meet(p1, p2, p3, p4):
    """Intersection of line p1->p2 extended beyond p2 and line p4->p3 extended beyond p3."""
    d1 = p2 - p1; d2 = p3 - p4
    den = d1[0]*d2[1] - d1[1]*d2[0]
    if abs(den) < 1e-12: return None
    t = ((p4[0]-p1[0])*d2[1] - (p4[1]-p1[1])*d2[0]) / den
    s = ((p4[0]-p1[0])*d1[1] - (p4[1]-p1[1])*d1[0]) / den
    if t < 1.0 or s < 1.0: return None   # must lie beyond both segments
    return p1 + t*d1

def simplify_outward(v, budget_frac):
    """Remove vertices while only ever adding area, cheapest first, until the added area would
    exceed budget_frac of the original area. v is CCW. Two moves, each adds a triangle outside
    the polygon: drop a reflex vertex (fills a small dent), or replace a convex edge by the
    meeting point of its neighbouring edges (squares off a bulge). A move that keeps the polygon
    simple only adds area, so the result contains the input and the gap stays safe."""
    P = [np.asarray(p, float) for p in v]
    area0 = Polygon(v).area; budget = budget_frac*area0; used = 0.0
    while len(P) > 4:
        n = len(P); best = None
        for i in range(n):
            a, b, c = P[i-1], P[i], P[(i+1)%n]
            cr = _cross(a, b, c)
            if cr < 0:  # reflex at b: dropping b adds triangle a-b-c
                cost = -cr/2
                if best is None or cost < best[0]: best = (cost, "drop", i, None)
            # collapse edge b-c (both convex) into the meeting point of a-b and d-c
            d = P[(i+2)%n]
            if cr > 0 and _cross(b, c, d) > 0:
                X = _line_meet(a, b, c, d)
                if X is not None:
                    cost = abs(_cross(b, X, c))/2
                    if best is None or cost < best[0]: best = (cost, "merge", i, X)
        if best is None or used + best[0] > budget: break
        cost, kind, i, X = best
        if kind == "drop": Q = P[:i] + P[i+1:]
        else:
            j = (i+1) % n
            Q = [X if k == i else p for k, p in enumerate(P) if k != j]
        if not Polygon(Q).is_valid:
            break  # (rare) keep it simple: stop at the first invalid step
        P = Q; used += cost
    return np.array(P)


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
        infl = simplify_outward(inflate(drop_collinear(orig), HALF), SIMPLIFY_BUDGET)
        theta0 = min_area_rect_angles(v)[0][0]
        angles = [(theta0 + k * math.pi / 2) % (2 * math.pi) for k in range(4)]
        shapes.append(Shape(i, pt.id, pt.quantity, pt.area, center, orig, infl, False, 0.0, angles))
    return shapes
