"""Baseline solver: bounding-rectangle packing.

1. Rotate each piece type to its minimum-area bounding rectangle.
2. Grow each rectangle by GAP (+ a safety margin) and pack the rectangles of n complete sets
   into a (L + GAP) x (W + GAP) bin with MaxRects. Because every rectangle carries the gap on
   its right and top, two pieces in different rectangles are always >= GAP apart, while pieces
   may still touch the real sheet edge.
3. Search for the largest n that packs. Always valid; ignores concavity, so it leaves waste.

Usage:  python -m nesting.baseline input.json -o output.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np

from .geometry import GAP, Problem, bbox, load_problem, min_area_rect_angles, rotate
from .maxrects import MaxRects

SAFETY = 1e-3  # mm of extra clearance on top of the gap, far above the checker's 1e-6
INSET = 1e-4  # mm kept clear of the sheet edge, so float noise never puts a vertex outside


class Item:
    __slots__ = ("type_idx", "set_no", "w", "h")

    def __init__(self, type_idx, set_no, w, h):
        self.type_idx = type_idx
        self.set_no = set_no
        self.w = w
        self.h = h


def orient(problem: Problem):
    """Per piece type: (theta, w, h) of its minimum-area bounding rectangle."""
    out = []
    for pt in problem.pieces:
        if pt.is_circle:
            out.append((0.0, 2 * pt.radius, 2 * pt.radius))
        else:
            out.append(min_area_rect_angles(pt.vertices)[0])
    return out


ORDERS = {
    "area": lambda it: -(it.w * it.h),
    "maxside": lambda it: -max(it.w, it.h),
    "height": lambda it: -min(it.w, it.h),
}


def pack(problem: Problem, orient_info, n: int, order: str, rule: str):
    """Pack n sets. Returns a list of (item, x, y, rotated) or None if anything does not fit."""
    items = []
    for t, (_, w, h) in enumerate(orient_info):
        for s in range(n):
            for _ in range(problem.pieces[t].quantity):
                items.append(Item(t, s, w + GAP + SAFETY, h + GAP + SAFETY))
    items.sort(key=ORDERS[order])
    bin_ = MaxRects(problem.L + GAP - 2 * INSET, problem.W + GAP - 2 * INSET)
    out = []
    for it in items:
        pos = bin_.find(it.w, it.h, allow_rotate=True, rule=rule)
        if pos is None:
            return None
        x, y, rot = pos
        w, h = (it.h, it.w) if rot else (it.w, it.h)
        bin_.place(x, y, w, h)
        out.append((it, x, y, rot))
    return out


def try_pack(problem, orient_info, n, deadline):
    for order in ORDERS:
        for rule in ("bssf", "bl"):
            if time.monotonic() > deadline:
                return None
            res = pack(problem, orient_info, n, order, rule)
            if res is not None:
                return res
    return None


def solve(problem: Problem, time_limit: float = 100.0) -> dict:
    deadline = time.monotonic() + time_limit
    orient_info = orient(problem)
    rect_area = sum(
        pt.quantity * (w + GAP) * (h + GAP) for pt, (_, w, h) in zip(problem.pieces, orient_info)
    )
    hi = min(problem.area_upper_bound, int((problem.L + GAP) * (problem.W + GAP) // rect_area))
    best_n, best = 0, []
    lo = 0  # known feasible
    # Binary search on n, then probe upward in case feasibility is not monotone.
    while lo < hi and time.monotonic() < deadline:
        mid = (lo + hi + 1) // 2
        res = try_pack(problem, orient_info, mid, deadline)
        if res is not None:
            lo, best_n, best = mid, mid, res
        else:
            hi = mid - 1
    return to_solution(problem, orient_info, best)


def to_solution(problem: Problem, orient_info, packed) -> dict:
    placements = []
    for it, x, y, rot in packed:
        pt = problem.pieces[it.type_idx]
        theta = orient_info[it.type_idx][0] + (math.pi / 2 if rot else 0.0)
        x, y = x + INSET, y + INSET
        if pt.is_circle:
            placements.append({"set_id": it.set_no + 1, "piece_id": pt.id,
                               "center": [x + pt.radius, y + pt.radius]})
            continue
        v = rotate(pt.vertices, theta)
        x0, y0, _, _ = bbox(v)
        v = v + np.array([x - x0, y - y0])
        placements.append({"set_id": it.set_no + 1, "piece_id": pt.id,
                           "vertices": [[round(a, 10), round(b, 10)] for a, b in v.tolist()]})
    placements.sort(key=lambda p: (p["set_id"], p["piece_id"]))
    return {"placements": placements}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Baseline bounding-rectangle nesting solver")
    ap.add_argument("input")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--time-limit", type=float, default=100.0, help="seconds (contest limit is 120)")
    args = ap.parse_args(argv)
    t0 = time.monotonic()
    problem = load_problem(args.input)
    sol = solve(problem, args.time_limit)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(sol, f)
    n = len({p["set_id"] for p in sol["placements"]})
    print(f"n={n} (area bound {problem.area_upper_bound}) in {time.monotonic() - t0:.2f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
