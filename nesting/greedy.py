"""Greedy bottom-left-fill with the real (inflated) polygons.

For each piece, largest first: try each good rotation and a grid of heights, slide the piece left
to its first collision-free position, keep the candidate whose right edge is furthest left
(then lowest), then alternately drop it down and slide it left until it stops moving.
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import kernel as K
from .layout import Layout

INF = math.inf


def place_one(lay: Layout, t: int, angles, y_steps: int = 32, tries: int = 6) -> tuple[float, float, float] | None:
    cands = []
    for theta in angles:
        P, (xlo, xhi, ylo, yhi) = lay.rotated(t, theta)
        if xlo > xhi or ylo > yhi:
            continue
        n = len(P)
        pb = K.bbox_of(P, n)
        ys = np.linspace(ylo, yhi, max(2, y_steps)) if yhi > ylo else np.array([ylo])
        A = np.empty_like(P)
        for y in ys:
            A[:, 0] = P[:, 0]
            A[:, 1] = P[:, 1] + y
            abb = np.array([pb[0], pb[1] + y, pb[2], pb[3] + y])
            d = K.first_free_shift(A, n, abb, 0, xlo, xhi, lay.verts, lay.nv, lay.bbs, lay.count, lay.buf)
            if not d < INF:
                continue
            cands.append((d + pb[2], y, theta, d))
    cands.sort()
    for _, y, theta, x in cands[:tries]:
        x2, y2 = settle(lay, t, theta, x, y)
        if x2 is not None:
            return theta, x2, y2
    return None


def settle(lay: Layout, t: int, theta: float, x: float, y: float, rounds: int = 4):
    """Alternately drop (min y at this x) and slide left (min x at this y) until stable.
    Returns a collision-free position, or (None, None) if none was found."""
    P, (xlo, xhi, ylo, yhi) = lay.rotated(t, theta)
    n = len(P)
    pb = K.bbox_of(P, n)
    A = np.empty_like(P)
    for _ in range(rounds):
        moved = False
        # drop
        A[:, 0] = P[:, 0] + x
        A[:, 1] = P[:, 1]
        abb = np.array([pb[0] + x, pb[1], pb[2] + x, pb[3]])
        d = K.first_free_shift(A, n, abb, 1, ylo, yhi, lay.verts, lay.nv, lay.bbs, lay.count, lay.buf)
        if d < INF and d < y - 1e-7:
            y = d
            moved = True
        # slide left
        A[:, 0] = P[:, 0]
        A[:, 1] = P[:, 1] + y
        abb = np.array([pb[0], pb[1] + y, pb[2], pb[3] + y])
        d = K.first_free_shift(A, n, abb, 0, xlo, xhi, lay.verts, lay.nv, lay.bbs, lay.count, lay.buf)
        if d < INF and d < x - 1e-7:
            x = d
            moved = True
        if not moved:
            break
    # final safety: no overlap (containment is not caught by the slide intervals)
    A[:, 0] = P[:, 0] + x
    A[:, 1] = P[:, 1] + y
    abb = np.array([pb[0] + x, pb[1] + y, pb[2] + x, pb[3] + y])
    if K.collides_any(A, n, abb, lay.verts, lay.nv, lay.bbs, lay.count, -1, lay.buf):
        return None, None
    return x, y


def item_sequence(lay: Layout, n_sets: int) -> list[int]:
    """Type index of every piece of n sets, largest pieces first."""
    seq = []
    for s in lay.shapes:
        seq += [s.type_idx] * (s.quantity * n_sets)
    seq.sort(key=lambda t: -lay.shapes[t].area)
    return seq


def greedy_pack(lay: Layout, n_sets: int, deadline: float, y_steps: int = 32) -> bool:
    """Place every piece of n sets into an empty layout. False if one does not fit or time runs out."""
    lay.count = 0
    for t in item_sequence(lay, n_sets):
        if time.monotonic() > deadline:
            return False
        res = place_one(lay, t, lay.shapes[t].base_angles, y_steps)
        if res is None:
            return False
        lay.add(t, *res)
    return True


def greedy_fill(lay: Layout, seq: list[int], deadline: float, y_steps: int = 32) -> list[int]:
    """Place the pieces of seq onto the current layout, skipping those that do not fit.
    Returns the types that were not placed."""
    left = []
    for t in seq:
        if time.monotonic() > deadline:
            left.append(t)
            continue
        res = place_one(lay, t, lay.shapes[t].base_angles, y_steps)
        if res is None:
            left.append(t)
        else:
            lay.add(t, *res)
    return left
