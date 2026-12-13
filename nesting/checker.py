"""Solution checker that mirrors the official rules in the problem statement.

For each placed polygon it fits the best rotation + translation from the input polygon to the
submitted vertices (vertex means + complex rotation), requires every vertex within EPS of that
fit, and runs all further checks on the fitted copy. Then: containment in [0, L] x [0, W]
(with EPS), minimum distance >= GAP - EPS between every pair of pieces, and complete sets.

Usage:  python -m nesting.checker input.json output.json [--json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import Point, Polygon

from .geometry import EPS, GAP, Problem, load_problem


@dataclass
class Placed:
    index: int
    set_id: object
    piece_id: str
    poly: Polygon | None = None  # fitted polygon
    center: tuple[float, float] | None = None
    radius: float | None = None


@dataclass
class Report:
    n: int = 0  # complete sets minus sets touched by a violation (problem statement wording)
    n_strict: int = 0  # 0 if there is any error at all (what the organisers' demo checker does)
    n_submitted_sets: int = 0
    waste_area: float = 0.0
    utilization: float = 0.0
    valid: bool = True  # no errors at all
    errors: list[str] = field(default_factory=list)
    invalid_sets: list = field(default_factory=list)
    min_gap: float | None = None  # smallest distance between two pieces
    min_edge_margin: float | None = None  # smallest distance to the sheet edge

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def fit_rigid(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float]:
    """Best rotation+translation of src onto dst (same vertex order). Returns (fitted, max_dev)."""
    p = src[:, 0] + 1j * src[:, 1]
    q = dst[:, 0] + 1j * dst[:, 1]
    pc, qc = p.mean(), q.mean()
    z = np.sum((q - qc) * np.conj(p - pc))
    u = z / abs(z) if abs(z) > 0 else 1.0 + 0j
    f = qc + u * (p - pc)
    dev = float(np.max(np.abs(q - f)))
    return np.column_stack([f.real, f.imag]), dev


def check(problem: Problem, solution: dict) -> Report:
    rep = Report()
    L, W = problem.L, problem.W
    placements = solution.get("placements", [])
    bad_sets: set = set()
    placed: list[Placed] = []

    def err(msg: str, set_id=None):
        rep.errors.append(msg)
        if set_id is not None:
            bad_sets.add(set_id)

    # 1. Shape of every placement.
    for i, pl in enumerate(placements):
        sid = pl.get("set_id")
        pid = pl.get("piece_id")
        if not isinstance(sid, int) or isinstance(sid, bool):
            err(f"#{i}: set_id must be an integer, got {sid!r}", sid if sid is not None else ("bad", i))
            continue
        pt = problem.by_id.get(pid)
        if pt is None:
            err(f"#{i}: unknown piece_id {pid!r}", sid)
            continue
        if pt.is_circle:
            c = pl.get("center")
            if not (isinstance(c, list) and len(c) == 2):
                err(f"#{i} ({pid}, set {sid}): circle needs center [x, y]", sid)
                continue
            cx, cy = float(c[0]), float(c[1])
            r = pt.radius
            if cx - r < -EPS or cy - r < -EPS or cx + r > L + EPS or cy + r > W + EPS:
                err(f"#{i} ({pid}, set {sid}): circle outside the sheet", sid)
            placed.append(Placed(i, sid, pid, center=(cx, cy), radius=r))
            continue
        v = pl.get("vertices")
        if not isinstance(v, list) or len(v) != len(pt.vertices):
            n_got = len(v) if isinstance(v, list) else 0
            err(f"#{i} ({pid}, set {sid}): expected {len(pt.vertices)} vertices, got {n_got}", sid)
            continue
        dst = np.asarray(v, dtype=np.float64)
        if dst.shape != pt.vertices.shape or not np.all(np.isfinite(dst)):
            err(f"#{i} ({pid}, set {sid}): malformed vertices", sid)
            continue
        fitted, dev = fit_rigid(pt.vertices, dst)
        if dev > EPS:
            err(f"#{i} ({pid}, set {sid}): not a rotated+translated copy (max deviation {dev:.3g} mm)", sid)
            continue
        mn, mx = fitted.min(axis=0), fitted.max(axis=0)
        if mn[0] < -EPS or mn[1] < -EPS or mx[0] > L + EPS or mx[1] > W + EPS:
            err(f"#{i} ({pid}, set {sid}): outside the sheet (bbox {mn.round(6).tolist()}-{mx.round(6).tolist()})", sid)
        placed.append(Placed(i, sid, pid, poly=Polygon(fitted)))

    # Edge margin (informational).
    margins = []
    for p in placed:
        if p.poly is not None:
            x0, y0, x1, y1 = p.poly.bounds
        else:
            x0, y0 = p.center[0] - p.radius, p.center[1] - p.radius
            x1, y1 = p.center[0] + p.radius, p.center[1] + p.radius
        margins.append(min(x0, y0, L - x1, W - y1))
    rep.min_edge_margin = min(margins) if margins else None

    # 2. Gap between every pair of pieces (candidates from a spatial index, then exact distance).
    geoms = [p.poly if p.poly is not None else Point(p.center).buffer(p.radius + 0.01, 64) for p in placed]
    min_gap = math.inf
    if len(geoms) > 1:
        tree = shapely.STRtree(geoms)
        # Pairs closer than GAP + 0.5 mm, so the reported min_gap is meaningful near the limit.
        a_idx, b_idx = tree.query(geoms, predicate="dwithin", distance=GAP + 0.5)
        for a, b in zip(a_idx.tolist(), b_idx.tolist()):
            if a >= b:
                continue
            d = _distance(placed[a], placed[b])
            min_gap = min(min_gap, d)
            if d < GAP - EPS:
                pa, pb = placed[a], placed[b]
                err(
                    f"gap {d:.6f} mm < {GAP} between #{pa.index} ({pa.piece_id}, set {pa.set_id}) "
                    f"and #{pb.index} ({pb.piece_id}, set {pb.set_id})"
                )
                bad_sets.add(pa.set_id)
                bad_sets.add(pb.set_id)
    rep.min_gap = None if min_gap == math.inf else min_gap

    # 3. Complete sets.
    need = Counter({p.id: p.quantity for p in problem.pieces})
    got: dict = defaultdict(Counter)
    for pl in placements:
        sid = pl.get("set_id")
        if isinstance(sid, int) and not isinstance(sid, bool):
            got[sid][pl.get("piece_id")] += 1
    for sid, cnt in got.items():
        if cnt != need:
            missing = need - cnt
            extra = cnt - need
            err(f"set {sid}: incomplete (missing {dict(missing)}, extra {dict(extra)})", sid)

    rep.n_submitted_sets = len(got)
    rep.invalid_sets = sorted(bad_sets, key=str)
    rep.n = sum(1 for sid in got if sid not in bad_sets)
    rep.valid = not rep.errors
    rep.n_strict = rep.n if rep.valid else 0
    rep.waste_area = L * W - rep.n * problem.set_area
    rep.utilization = rep.n * problem.set_area / (L * W)
    return rep


def _distance(a: Placed, b: Placed) -> float:
    if a.poly is not None and b.poly is not None:
        return float(a.poly.distance(b.poly))
    if a.poly is None and b.poly is None:
        return math.dist(a.center, b.center) - a.radius - b.radius
    poly, circ = (a, b) if a.poly is not None else (b, a)
    # Point.distance(polygon) is 0 when the centre is inside, so the result is negative then.
    return float(Point(circ.center).distance(poly.poly)) - circ.radius


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = ap.parse_args(argv)
    problem = load_problem(args.input)
    with open(args.output, encoding="utf-8") as f:
        solution = json.load(f)
    rep = check(problem, solution)
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(f"valid={rep.valid} n={rep.n}/{rep.n_submitted_sets} n_strict={rep.n_strict} WA={rep.waste_area:.2f} mm2 "
              f"utilization={rep.utilization:.4f} min_gap={rep.min_gap} min_edge_margin={rep.min_edge_margin}")
        for e in rep.errors[:50]:
            print("  -", e)
        if len(rep.errors) > 50:
            print(f"  ... {len(rep.errors) - 50} more errors")
    return 0 if rep.valid else 1


if __name__ == "__main__":
    sys.exit(main())
