"""Mutable layout state shared by the greedy placer and the overlap search."""
from __future__ import annotations

import math

import numpy as np

from . import kernel as K
from .geometry import Problem
from .shapes import Shape

EDGE_INSET = 1e-4  # mm the real piece is kept inside the sheet


class Layout:
    def __init__(self, problem: Problem, shapes: list[Shape], capacity: int):
        self.problem = problem
        self.shapes = shapes
        self.L = problem.L
        self.W = problem.W
        vmax = max(len(s.infl) for s in shapes)
        self.verts = np.zeros((capacity, vmax, 2))
        self.nv = np.zeros(capacity, dtype=np.int64)
        self.bbs = np.zeros((capacity, 4))
        self.type = np.zeros(capacity, dtype=np.int64)
        self.theta = np.zeros(capacity)
        self.pos = np.zeros((capacity, 2))
        self.count = 0
        self.buf = np.empty((200_000, 2))
        self._rot_cache: dict[tuple[int, float], tuple[np.ndarray, tuple]] = {}

    # ---- geometry of a shape at an angle -------------------------------------------------
    def rotated(self, t: int, theta: float):
        """(inflated polygon rotated about the piece centre, sheet limits for the translation)."""
        key = (t, round(theta, 12))
        hit = self._rot_cache.get(key)
        if hit is not None:
            P, (a, b, c, d) = hit
            return P, (a, b + self.L, c, d)
        s = self.shapes[t]
        c, sn = math.cos(theta), math.sin(theta)
        P = np.empty_like(s.infl)
        K.rotate_into(s.infl, len(s.infl), c, sn, P)
        if s.is_circle:
            ox0, oy0, ox1, oy1 = -s.radius, -s.radius, s.radius, s.radius
        else:
            O = np.empty_like(s.orig)
            K.rotate_into(s.orig, len(s.orig), c, sn, O)
            ox0, oy0, ox1, oy1 = K.bbox_of(O, len(O))
        # the x upper limit is stored relative to the (changeable) sheet length L
        rel = (EDGE_INSET - ox0, -EDGE_INSET - ox1, EDGE_INSET - oy0, self.W - EDGE_INSET - oy1)
        if len(self._rot_cache) > 50_000:
            self._rot_cache.clear()
        self._rot_cache[key] = (P, rel)
        return P, (rel[0], rel[1] + self.L, rel[2], rel[3])

    # ---- items --------------------------------------------------------------------------
    def set_item(self, i: int, t: int, theta: float, x: float, y: float) -> None:
        P, _ = self.rotated(t, theta)
        n = len(P)
        self.verts[i, :n] = P
        self.verts[i, :n, 0] += x
        self.verts[i, :n, 1] += y
        self.nv[i] = n
        self.bbs[i] = K.bbox_of(self.verts[i], n)
        self.type[i] = t
        self.theta[i] = theta
        self.pos[i] = (x, y)

    def add(self, t: int, theta: float, x: float, y: float) -> int:
        i = self.count
        self.set_item(i, t, theta, x, y)
        self.count += 1
        return i

    def length_used(self) -> float:
        """Sheet length the layout needs: the smallest L for which every piece is within limits."""
        best = 0.0
        for i in range(self.count):
            xhi_rel = self.rotated(int(self.type[i]), self.theta[i])[1][1] - self.L
            best = max(best, self.pos[i, 0] - xhi_rel)
        return best

    def pop(self) -> None:
        self.count -= 1

    def copy_state(self):
        c = self.count
        return (c, self.verts[:c].copy(), self.nv[:c].copy(), self.bbs[:c].copy(),
                self.type[:c].copy(), self.theta[:c].copy(), self.pos[:c].copy())

    def restore(self, st) -> None:
        c, v, nv, bb, ty, th, ps = st
        self.count = c
        self.verts[:c] = v
        self.nv[:c] = nv
        self.bbs[:c] = bb
        self.type[:c] = ty
        self.theta[:c] = th
        self.pos[:c] = ps

    # ---- output -------------------------------------------------------------------------
    def to_solution(self) -> dict:
        """Assign set ids (instance k of a type goes to set k // quantity) and emit vertices."""
        placements = []
        seen = [0] * len(self.shapes)
        order = sorted(range(self.count), key=lambda i: (self.type[i], self.pos[i][0]))
        for i in order:
            t = int(self.type[i])
            s = self.shapes[t]
            sid = seen[t] // s.quantity + 1
            seen[t] += 1
            x, y = self.pos[i]
            if s.is_circle:
                placements.append({"set_id": sid, "piece_id": s.piece_id, "center": [float(x), float(y)]})
                continue
            th = self.theta[i]
            c, sn = math.cos(th), math.sin(th)
            o = s.orig
            vx = c * o[:, 0] - sn * o[:, 1] + x
            vy = sn * o[:, 0] + c * o[:, 1] + y
            placements.append({"set_id": sid, "piece_id": s.piece_id,
                               "vertices": [[round(a, 10), round(b, 10)] for a, b in zip(vx.tolist(), vy.tolist())]})
        # keep only complete sets (the greedy may leave a partial last set)
        need = {s.piece_id: s.quantity for s in self.shapes}
        by_set: dict[int, list] = {}
        for p in placements:
            by_set.setdefault(p["set_id"], []).append(p)
        out = []
        for sid, ps in by_set.items():
            cnt: dict[str, int] = {}
            for p in ps:
                cnt[p["piece_id"]] = cnt.get(p["piece_id"], 0) + 1
            if cnt == need:
                out += ps
        return {"placements": out}
