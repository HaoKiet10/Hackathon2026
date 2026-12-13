"""Shared geometry helpers: loading problems, areas, rotations, bounding boxes."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GAP = 1.0  # mm, fixed by the problem statement
EPS = 1e-6  # mm, checker tolerance


@dataclass
class PieceType:
    id: str
    quantity: int
    vertices: np.ndarray | None = None  # (m, 2) float64, CCW, as given
    radius: float | None = None

    @property
    def is_circle(self) -> bool:
        return self.radius is not None

    @property
    def area(self) -> float:
        if self.is_circle:
            return math.pi * self.radius**2
        return polygon_area(self.vertices)


@dataclass
class Problem:
    L: float
    W: float
    pieces: list[PieceType]
    by_id: dict[str, PieceType] = field(init=False)

    def __post_init__(self):
        self.by_id = {p.id: p for p in self.pieces}

    @property
    def set_area(self) -> float:
        return sum(p.quantity * p.area for p in self.pieces)

    @property
    def area_upper_bound(self) -> int:
        """No more sets than this can fit, by area alone."""
        return int(self.L * self.W // self.set_area)


def load_problem(path: str | Path) -> Problem:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return problem_from_dict(d)


def problem_from_dict(d: dict) -> Problem:
    pieces = []
    for p in d["pieces"]:
        if "radius" in p:
            pieces.append(PieceType(p["id"], int(p["quantity"]), radius=float(p["radius"])))
        else:
            v = np.asarray(p["vertices"], dtype=np.float64)
            pieces.append(PieceType(p["id"], int(p["quantity"]), vertices=v))
    return Problem(float(d["L"]), float(d["W"]), pieces)


def polygon_area(v: np.ndarray) -> float:
    """Signed shoelace area (positive for CCW)."""
    x, y = v[:, 0], v[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def rotate(v: np.ndarray, theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return v @ np.array([[c, s], [-s, c]])  # row-vector form of Rot(theta) @ p


def bbox(v: np.ndarray) -> tuple[float, float, float, float]:
    mn = v.min(axis=0)
    mx = v.max(axis=0)
    return float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1])


def convex_hull(v: np.ndarray) -> np.ndarray:
    pts = sorted(set(map(tuple, v.tolist())))
    if len(pts) <= 2:
        return np.asarray(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1])


def min_area_rect_angles(v: np.ndarray) -> list[tuple[float, float, float]]:
    """For each convex-hull edge, the rotation that lays it flat and the resulting
    bounding-box (w, h). Sorted by box area, smallest first. Returns (theta, w, h)."""
    h = convex_hull(v)
    out = []
    seen = set()
    for i in range(len(h)):
        a, b = h[i], h[(i + 1) % len(h)]
        theta = -math.atan2(b[1] - a[1], b[0] - a[0])
        key = round(theta % (math.pi / 2), 9)
        if key in seen:
            continue
        seen.add(key)
        r = rotate(h, theta)
        x0, y0, x1, y1 = bbox(r)
        out.append((theta, x1 - x0, y1 - y0))
    out.sort(key=lambda t: t[1] * t[2])
    return out
