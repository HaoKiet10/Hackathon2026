"""Overlap-minimisation search (guided local search) to fit more pieces than the greedy can.

The pieces of one more set are dropped onto the sheet where they overlap least. Then colliding
pieces are moved, one at a time, to the sampled position (and rotation) with the least weighted
overlap. Pairs that keep overlapping get heavier weights, which pushes the search out of local
minima (the approach of Egeblad et al., Umetani et al. and sparrow). Once no pair overlaps the
layout is feasible.
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import kernel as K
from .layout import Layout

TOL = 1e-7
N_BASE = 8  # base angles: min-area-rectangle angle + k * 45 degrees
OFFSETS_DEG = (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0)  # small turns around each base angle
G = len(OFFSETS_DEG)
N_ANGLES = N_BASE * G  # angle index a = base * G + offset


class Moves:
    """Per type: the rotated polygons, their bboxes and sheet limits, packed for numba."""

    def __init__(self, lay: Layout):
        self.angles: list[np.ndarray] = []
        self.RP: list[np.ndarray] = []
        self.RN: list[np.ndarray] = []
        self.LIM: list[np.ndarray] = []
        self.PB: list[np.ndarray] = []
        vmax = lay.verts.shape[1]
        for s in lay.shapes:
            th0 = s.base_angles[0]
            angs = np.array([(th0 + k * math.pi / 4 + math.radians(o)) % (2 * math.pi)
                             for k in range(N_BASE) for o in OFFSETS_DEG])
            RP = np.zeros((N_ANGLES, vmax, 2))
            RN = np.zeros(N_ANGLES, dtype=np.int64)
            LIM = np.zeros((N_ANGLES, 4))
            PB = np.zeros((N_ANGLES, 4))
            for a, th in enumerate(angs):
                P, lim = lay.rotated(s.type_idx, float(th))
                RP[a, :len(P)] = P
                RN[a] = len(P)
                LIM[a] = lim
                PB[a] = K.bbox_of(P, len(P))
            self.angles.append(angs)
            self.RP.append(RP)
            self.RN.append(RN)
            self.LIM.append(LIM)
            self.PB.append(PB)
        self.L = lay.L

    def set_length(self, L: float):
        for LIM in self.LIM:
            LIM[:, 1] += L - self.L
        self.L = L

    def angle_index(self, t: int, theta: float) -> int:
        d = np.abs((self.angles[t] - theta + math.pi) % (2 * math.pi) - math.pi)
        return int(np.argmin(d))


class Search:
    def __init__(self, lay: Layout, seed: int = 0):
        self.lay = lay
        self.mv = Moves(lay)
        cap = lay.verts.shape[0]
        self.pens = np.zeros((cap, cap))
        self.w = np.ones((cap, cap))
        self.A = np.empty((lay.verts.shape[1], 2))
        self.abb = np.empty(4)
        self.rng = np.random.default_rng(seed)
        K.seed_rng(seed)
        self.diag = math.hypot(lay.L, lay.W)

    # ---- bookkeeping ----------------------------------------------------------------------
    def refresh_all(self):
        lay = self.lay
        c = lay.count
        self.pens[:c, :c] = 0.0
        for i in range(c):
            K.overlap_row(i, lay.verts, lay.nv, lay.bbs, c, self.pens, lay.buf)

    def item_value(self, i: int) -> float:
        c = self.lay.count
        p = self.pens[i, :c]
        m = p > 0
        return float(np.sum(self.w[i, :c][m] * (p[m] + 0.01)))

    def total(self) -> float:
        c = self.lay.count
        return float(self.pens[:c, :c].sum()) / 2

    # ---- moves ----------------------------------------------------------------------------
    def move(self, i: int, n_glob: int, n_loc: int, scale: float, cur_v: float | None = None,
             n_cd: int = 60) -> bool:
        lay, mv = self.lay, self.mv
        t = int(lay.type[i])
        a0 = mv.angle_index(t, lay.theta[i])
        x0, y0 = lay.pos[i]
        if cur_v is None:
            cur_v = self.item_value(i)
        a, x, y, v = K.search_move(mv.RP[t], mv.RN[t], mv.LIM[t], mv.PB[t], a0, x0, y0, cur_v, i,
                                   lay.verts, lay.nv, lay.bbs, lay.count, self.w,
                                   n_glob, n_loc, scale, n_cd, G, self.A, self.abb, lay.buf)
        if v < cur_v:
            lay.set_item(i, t, float(mv.angles[t][a]), x, y)
            K.overlap_row(i, lay.verts, lay.nv, lay.bbs, lay.count, self.pens, lay.buf)
            return True
        return False

    def insert(self, t: int):
        """Add a piece of type t where it overlaps least."""
        lay, mv = self.lay, self.mv
        a = int(self.rng.integers(N_ANGLES))
        for _ in range(N_ANGLES):
            lim = mv.LIM[t][a]
            if lim[0] <= lim[1] and lim[2] <= lim[3]:
                break
            a = (a + 1) % N_ANGLES
        lim = mv.LIM[t][a]
        i = lay.add(t, float(mv.angles[t][a]), self.rng.uniform(lim[0], lim[1]), self.rng.uniform(lim[2], lim[3]))
        self.w[i, :] = 1.0
        self.w[:, i] = 1.0
        K.overlap_row(i, lay.verts, lay.nv, lay.bbs, lay.count, self.pens, lay.buf)
        self.move(i, 300, 100, 50.0)
        return i

    def set_length(self, L: float):
        """Change the sheet length; pieces now past the end are pulled back inside."""
        lay, mv = self.lay, self.mv
        lay.L = L
        mv.set_length(L)
        for i in range(lay.count):
            t = int(lay.type[i])
            _, lim = lay.rotated(t, lay.theta[i])
            x, y = lay.pos[i]
            if x > lim[1]:
                lay.set_item(i, t, lay.theta[i], max(lim[0], lim[1]), y)

    def remove_slice(self, x_cut: float, delta: float):
        """Cut a vertical slice of width delta at x_cut: pieces whose reference point lies right
        of the cut move left by delta. The overlap this creates is spread over every piece along
        the cut, in small amounts, instead of piling up at the end of the strip."""
        lay = self.lay
        for i in range(lay.count):
            x, y = lay.pos[i]
            if x > x_cut:
                t = int(lay.type[i])
                _, lim = lay.rotated(t, lay.theta[i])
                lay.set_item(i, t, lay.theta[i], max(lim[0], x - delta), y)

    # ---- main loop ------------------------------------------------------------------------
    def resolve(self, deadline: float, max_stall: int = 200) -> bool:
        """Move pieces until nothing overlaps. True on success. On failure the layout is left at
        the least-overlapping state seen, so a later attempt can continue from it."""
        lay = self.lay
        best = math.inf
        best_state = None
        stall = 0
        while time.monotonic() < deadline:
            c = lay.count
            coll = np.nonzero(self.pens[:c, :c].max(axis=1) > 0)[0]
            if len(coll) == 0:
                return self.exact_ok()
            self.rng.shuffle(coll)
            for i in coll:
                if self.pens[i, :c].max() <= 0:
                    continue
                self.move(int(i), 40, 60, 30.0)
                if time.monotonic() > deadline:
                    break
            tot = self.total()
            if tot < best * 0.999:
                best = tot
                best_state = (lay.copy_state(), self.pens[:c, :c].copy())
                stall = 0
            else:
                stall += 1
                if stall > max_stall:
                    break
            # guided local search: penalise the pairs that still overlap
            P = self.pens[:c, :c]
            m = P > 0
            if m.any():
                W = self.w[:c, :c]
                W[m] *= 1.2 + 0.8 * P[m] / P.max()
                W[~m] = np.maximum(1.0, W[~m] * 0.98)
        if best_state is not None:
            st, pens = best_state
            lay.restore(st)
            self.pens[:lay.count, :lay.count] = pens
        return False

    def shake(self, k: int = 3):
        """Re-insert the k most-overlapping pieces at their best sampled spot anywhere on the
        sheet, wherever they are now."""
        c = self.lay.count
        load = self.pens[:c, :c].sum(axis=1)
        for i in np.argsort(-load)[:k]:
            if load[i] <= 0:
                break
            self.move(int(i), 300, 60, 50.0, cur_v=math.inf)

    def exact_ok(self) -> bool:
        """Recheck every pair from scratch (the incremental matrix could be stale)."""
        lay = self.lay
        c = lay.count
        chk = np.zeros((c, c))
        for i in range(c):
            K.overlap_row(i, lay.verts, lay.nv, lay.bbs, c, chk, lay.buf)
        return not (chk > 0).any()

def compress(S: Search, target_L: float, deadline: float, step: float = 0.01,
             attempt_time: float = 4.0, log=None, mode: str = "alternate", strikes: int = 3,
             stall_time: float = math.inf) -> bool:
    """Shrink the strip from its current used length down to target_L, clearing overlaps after
    every shrink. Two ways to shrink: "clamp" pulls in only the pieces past the new end (fast
    while there is slack); "slice" removes a thin vertical slice at a random position, as sparrow
    does, spreading the squeeze over the whole sheet (better once it is tight). "alternate"
    starts with clamp and switches after every failed attempt. A failed resolve is not thrown
    away: the search continues from its least-overlapping state after shaking the worst pieces,
    up to `strikes` times, before going back to the last feasible layout. Gives up after
    stall_time seconds without shrinking at least another 0.3%. Leaves the layout at the shortest feasible
    length reached. True if it reached target_L."""
    lay = S.lay
    L = max(lay.length_used(), target_L)
    S.set_length(L)
    r = step
    use_slice = mode == "slice"
    last_progress = time.monotonic()
    L_mark = L
    while L > target_L + 1e-9 and time.monotonic() < deadline:
        if time.monotonic() - last_progress > stall_time:
            break
        newL = max(target_L, L - r * L)
        if L - newL < 0.05:
            newL = max(target_L, L - 0.05)
        st = lay.copy_state()
        if use_slice:
            S.remove_slice(float(S.rng.uniform(0.0, L)), L - newL)
        S.set_length(newL)
        S.w[:lay.count, :lay.count] = 1.0
        S.refresh_all()
        ok = False
        for strike in range(strikes):
            ok = S.resolve(min(deadline, time.monotonic() + attempt_time), max_stall=60)
            if ok or time.monotonic() >= deadline:
                break
            S.shake()
        if ok:
            L = newL
            r = min(step, r * 1.5)
            if L <= L_mark * 0.997:
                last_progress = time.monotonic()
                L_mark = L
        else:
            lay.restore(st)
            S.set_length(L)
            r = max(r * 0.5, 0.0005)
            if mode == "alternate":
                use_slice = not use_slice
        if log:
            log(f"L={L:.1f} try={newL:.1f} ok={ok} r={r:.4f}")
    S.refresh_all()
    return L <= target_L + 1e-9
