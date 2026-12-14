"""Crystal solver: pack a small periodic unit cell on a torus, tile it over the sheet, fill the ends.

The sheet is 1500 mm high and the pieces are up to ~550 mm across, so a 2D lattice of cells would
lose a row of partial cells along the long edges. The unit cell is therefore a *cylinder*: k sets
in a strip of the sheet's full height and period `a` along the length, with the real sheet walls at
y = 0 and y = W, and periodic boundaries in x (a piece crossing x = a collides with the images of
the pieces at x - a, ...). That is a lattice with vectors (a, 0) and (0, infinity); `LATTICE_2D`
switches on a sheared 2D lattice (a, 0), (bx, by) for comparison.

1. Cell. k sets are packed bottom-left into a strip, then the period is shrunk step by step and the
   overlaps are resolved with the guided local search of `overlap.py` (`kernel.search_move`),
   where every piece also collides with the images of all pieces shifted by +-a (+-2a, ...).
2. Tile. Copies of the cell are laid at x0 + m*a; every piece that lies fully inside the sheet is
   kept, pieces of one set may come from different copies. The phase x0 is chosen to keep the
   most complete sets.
3. Ends. The pieces missing for one more set are dropped into the gaps at the sheet ends
   (greedy), or past the end of the sheet and pulled in with `overlap.compress`; repeat.
4. The baseline is the floor; the best layout that passes the exact checker is returned.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from . import baseline
from . import kernel as K
from .checker import check
from .geometry import Problem
from .greedy import greedy_fill
from .layout import Layout
from .overlap import G, Moves, Search, compress
from .shapes import build_shapes

STRIP_FACTOR = 3.0
# cells raced against each other (1 = no race), and the share of the cell time the race takes;
# the env vars are for benchmarking
STARTS = int(os.environ.get("NESTING_CRYSTAL_STARTS", "1"))
RACE_FRAC = float(os.environ.get("NESTING_CRYSTAL_RACE", "0.4"))
# plateau escape in Cell.compress: after KICK_STALL s without a smaller cell, stretch the best
# cell by KICK_EXPAND, move KICK_FRAC of its pieces to random free spots, resolve, shrink again.
# Off by default: over 42 paired 85 s runs on 8 val files, (8 s, 2%, 25%) changed the density by
# -0.17% (better in 19); (15 s, 1%, 15%) and (15 s, 2%, 25%) by -0.05% and -0.02%.
KICK_STALL = float(os.environ.get("NESTING_CRYSTAL_KICK_STALL", "inf"))
KICK_EXPAND = float(os.environ.get("NESTING_CRYSTAL_KICK_EXPAND", "0.02"))
KICK_FRAC = float(os.environ.get("NESTING_CRYSTAL_KICK_FRAC", "0.25"))


# ---- the periodic cell ------------------------------------------------------------------------
class Cell:
    """m pieces (masters) on a cylinder of period a along x, plus their images (ghosts) at
    x + s*a for s in +-1..+-M, stored after the masters in one Layout so the numba kernels see
    them as ordinary obstacles. Only masters move; their ghosts follow.

    With b_min (experimental, for comparison) the cell is a 2D torus instead: lattice vectors
    (a, 0) and (shear*a, by), no walls; images at s*(a, 0) + u*(shear*a, by)."""

    def __init__(self, problem: Problem, shapes, types: list[int], a_min: float, seed: int = 0,
                 b_min: float | None = None, shear: float = 0.0):
        self.problem = problem
        self.shapes = shapes
        self.types = list(types)
        self.m = m = len(types)
        r_max = max(float(np.hypot(s.infl[:, 0], s.infl[:, 1]).max()) for s in shapes)
        # two pieces whose reference points are in the cell can only meet across images whose
        # offset is less than 2*r_max plus one cell
        self.M = int(math.ceil(2.0 * r_max / a_min)) + 1
        self.a_min, self.b_min = a_min, b_min
        self.torus = b_min is not None
        self.shear = shear
        if self.torus:
            Mb = int(math.ceil(2.0 * r_max / b_min)) + 1
            R = self.M + Mb
            self.shifts = [(sx, u) for u in range(-Mb, Mb + 1) for sx in range(-R, R + 1)
                           if (sx, u) != (0, 0) and abs(sx + u * shear) <= self.M]
        else:
            self.shifts = [(sx, 0) for sx in range(-self.M, self.M + 1) if sx != 0]
        self.g = len(self.shifts)
        cap = m * (1 + self.g)
        self.lay = Layout(problem, shapes, capacity=cap)
        self.lay.count = cap
        self.mv = Moves(self.lay)
        self.pens = np.zeros((cap, cap))
        self.w = np.ones((cap, cap))
        self.A = np.empty((self.lay.verts.shape[1], 2))
        self.abb = np.empty(4)
        self.rng = np.random.default_rng(seed)
        K.seed_rng(seed)
        self.a = 0.0
        self.by = 0.0
        self.r = 0.01  # current shrink step, kept between compress calls
        self.k = 1  # sets in the cell
        self.kicks = 0

    # ---- placement ------------------------------------------------------------------------
    def set_period(self, a: float, by: float | None = None):
        self.a = a
        for LIM in self.mv.LIM:
            LIM[:, 0] = 0.0
            LIM[:, 1] = a
        if self.torus:
            self.by = by
            for LIM in self.mv.LIM:
                LIM[:, 2] = 0.0
                LIM[:, 3] = by

    def area(self) -> float:
        return self.a * (self.by if self.torus else self.problem.W)

    def place(self, i: int, t: int, theta: float, x: float, y: float):
        if self.torus:
            u0 = math.floor(y / self.by)
            y -= u0 * self.by
            x -= u0 * self.shear * self.a
        x = x % self.a
        lay = self.lay
        lay.set_item(i, t, theta, x, y)
        base = self.m + i * self.g
        bx = self.shear * self.a
        for k, (sx, u) in enumerate(self.shifts):
            lay.set_item(base + k, t, theta, x + sx * self.a + u * bx, y + u * self.by)

    def place_all(self, xs, ys, thetas):
        for i in range(self.m):
            self.place(i, self.types[i], thetas[i], xs[i], ys[i])

    def state(self):
        lay = self.lay
        return (self.a, self.by, lay.pos[:self.m].copy(), lay.theta[:self.m].copy())

    def restore(self, st):
        a, by, pos, th = st
        self.set_period(a, by)
        self.place_all(pos[:, 0], pos[:, 1], th)

    # ---- overlap bookkeeping ----------------------------------------------------------------
    def refresh_all(self):
        lay = self.lay
        c = lay.count
        self.pens[:, :] = 0.0
        for i in range(self.m):
            K.overlap_row(i, lay.verts, lay.nv, lay.bbs, c, self.pens, lay.buf)

    def update_rows(self, i: int):
        lay = self.lay
        c = lay.count
        K.overlap_row(i, lay.verts, lay.nv, lay.bbs, c, self.pens, lay.buf)
        base = self.m + i * self.g
        for k in range(self.g):
            K.overlap_row(base + k, lay.verts, lay.nv, lay.bbs, c, self.pens, lay.buf)

    def item_value(self, i: int) -> float:
        p = self.pens[i]
        msk = p > 0
        return float(np.sum(self.w[i][msk] * (p[msk] + 0.01)))

    def total(self) -> float:
        return float(self.pens[:self.m].sum())

    def feasible(self) -> bool:
        lay = self.lay
        c = lay.count
        chk = np.zeros_like(self.pens)
        for i in range(self.m):
            K.overlap_row(i, lay.verts, lay.nv, lay.bbs, c, chk, lay.buf)
        return not (chk[:self.m] > 0).any()

    # ---- search ---------------------------------------------------------------------------
    def move(self, i: int, n_glob: int, n_loc: int, scale: float, cur_v: float | None = None) -> bool:
        lay, mv = self.lay, self.mv
        t = int(lay.type[i])
        a0 = mv.angle_index(t, lay.theta[i])
        x0, y0 = lay.pos[i]
        if cur_v is None:
            cur_v = self.item_value(i)
        a, x, y, v = K.search_move(mv.RP[t], mv.RN[t], mv.LIM[t], mv.PB[t], a0, x0, y0, cur_v, i,
                                   lay.verts, lay.nv, lay.bbs, lay.count, self.w,
                                   n_glob, n_loc, scale, 60, G, self.A, self.abb, lay.buf)
        if v < cur_v:
            self.place(i, t, float(mv.angles[t][a]), x, y)
            self.update_rows(i)
            return True
        return False

    def resolve(self, deadline: float, max_stall: int = 60) -> bool:
        m = self.m
        best = math.inf
        best_state = None
        stall = 0
        while time.monotonic() < deadline:
            rowmax = self.pens[:m].max(axis=1)
            coll = np.nonzero(rowmax > 0)[0]
            if len(coll) == 0:
                if self.feasible():
                    return True
                self.refresh_all()
                continue
            self.rng.shuffle(coll)
            for i in coll:
                if self.pens[i].max() <= 0:
                    continue
                self.move(int(i), 40, 60, 30.0)
                if time.monotonic() > deadline:
                    break
            tot = self.total()
            if tot < best * 0.999:
                best = tot
                best_state = self.state()
                stall = 0
            else:
                stall += 1
                if stall > max_stall:
                    break
            P = self.pens[:m]
            msk = P > 0
            if msk.any():
                W = self.w[:m]
                W[msk] *= 1.2 + 0.8 * P[msk] / P.max()
                W[~msk] = np.maximum(1.0, W[~msk] * 0.98)
        if best_state is not None:
            self.restore(best_state)
            self.refresh_all()
        return False

    def shake(self, k: int = 3):
        load = self.pens[:self.m].sum(axis=1)
        for i in np.argsort(-load)[:k]:
            if load[i] <= 0:
                break
            self.move(int(i), 300, 60, 50.0, cur_v=math.inf)

    def shrink(self, ratio: float, use_slice: bool):
        """Shorten the period by the factor ratio: remove a slice at a random x (pieces right of
        it move left), or squeeze all x positions uniformly. On a torus the axis is random."""
        lay = self.lay
        xs = lay.pos[:self.m, 0].copy()
        ys = lay.pos[:self.m, 1].copy()
        th = lay.theta[:self.m].copy()
        a, by = self.a, self.by
        y_axis = self.torus and self.rng.random() < 0.5
        if self.torus and (by * ratio < self.b_min or a * ratio < self.a_min):
            y_axis = a * ratio < self.a_min
            if (by * ratio < self.b_min) == y_axis:  # neither axis may shrink: keep going in place
                ratio = 1.0
        if y_axis:
            new_by = by * ratio
            if use_slice:
                cut = float(self.rng.uniform(0.0, by))
                ys = np.where(ys > cut, ys - (by - new_by), ys)
            else:
                ys = ys * ratio
            self.set_period(a, new_by)
        else:
            new_a = a * ratio
            if use_slice:
                cut = float(self.rng.uniform(0.0, a))
                xs = np.where(xs > cut, xs - (a - new_a), xs)
            else:
                xs = xs * ratio
            self.set_period(new_a, by)
        self.place_all(xs, ys, th)

    def kick(self, deadline: float, expand: float, frac: float) -> bool:
        """Leave a plateau: stretch the cell by `expand`, move a random `frac` of the pieces to
        random free spots, and resolve. True if the result is feasible."""
        self.shrink(1.0 + expand, use_slice=False)
        self.w[:, :] = 1.0
        self.refresh_all()
        k = max(2, int(round(frac * self.m)))
        for i in self.rng.choice(self.m, size=min(k, self.m), replace=False):
            # with cur_v = inf the global sampling stops at the first spot without overlap
            self.move(int(i), 300, 60, 50.0, cur_v=math.inf)
        return self.resolve(deadline)

    def compress(self, deadline: float, area_floor: float, step: float = 0.01,
                 attempt_time: float = 2.0, strikes: int = 3, log=None,
                 stall: float | None = None, expand: float | None = None,
                 frac: float | None = None):
        """Shrink the cell as far as the time allows. Leaves the cell at the smallest feasible
        area found (the cell must be feasible on entry). After `stall` seconds without a new
        smallest area, the best cell is kicked (see `kick`) and the shrinking goes on from there."""
        stall = KICK_STALL if stall is None else stall
        expand = KICK_EXPAND if expand is None else expand
        frac = KICK_FRAC if frac is None else frac
        best = self.state()
        best_area = self.area()
        last_best = time.monotonic()
        r = min(step, self.r)
        use_slice = True
        while time.monotonic() < deadline:
            if time.monotonic() - last_best > stall and deadline - time.monotonic() > 2 * attempt_time:
                self.restore(best)
                self.kicks += 1
                if self.kick(min(deadline, time.monotonic() + 2 * attempt_time), expand, frac):
                    last_best = time.monotonic()  # the kicked cell gets its own window
                    r = step
                else:
                    self.restore(best)
                if log:
                    log(f"  kick {self.kicks}: a={self.a:.1f}")
                continue
            area = self.area()
            ratio = max(area_floor / area, 1.0 - r)
            if area * (1.0 - ratio) < 0.05 * area / self.a:
                break
            st = self.state()
            self.shrink(ratio, use_slice)
            self.w[:, :] = 1.0
            self.refresh_all()
            ok = False
            for _ in range(strikes):
                ok = self.resolve(min(deadline, time.monotonic() + attempt_time))
                if ok or time.monotonic() >= deadline:
                    break
                self.shake()
            if ok:
                if self.area() < best_area:
                    best = self.state()
                    best_area = self.area()
                    last_best = time.monotonic()
                r = min(step, r * 1.5)
            else:
                self.restore(st)
                r = max(r * 0.5, 0.0005)
                use_slice = not use_slice
            if log:
                log(f"  a={self.a:.1f} by={self.by:.1f} ok={ok} r={r:.4f}")
        self.r = r
        self.restore(best)
        self.refresh_all()
        return best


def initial_cell(problem: Problem, shapes, k: int, deadline: float, seed: int = 0,
                 height: float | None = None, shear: float = 0.0,
                 jitter: bool = False) -> Cell | None:
    """k sets packed bottom-left into a strip; the period is the used length plus the gap.
    With height (experimental) the strip is that high and the cell is a 2D torus. With jitter
    the piece areas are scaled by up to 15% before sorting, so other starts begin elsewhere."""
    seq = []
    for _ in range(k):
        seq += [s.type_idx for s in shapes for _ in range(s.quantity)]
    rng = np.random.default_rng(seed)
    jit = rng.uniform(0.85, 1.15, len(shapes)) if jitter else np.ones(len(shapes))
    seq.sort(key=lambda t: -shapes[t].area * jit[t])
    strip = problem if height is None else Problem(problem.L, height, problem.pieces)
    lay = Layout(strip, shapes, capacity=len(seq) + 4)
    lay.L = STRIP_FACTOR * problem.L * max(1, k)
    left = greedy_fill(lay, seq, deadline, y_steps=16)
    if left:
        return None
    # the period must clear the inflated outlines, which reach past the real piece by more than
    # half the gap at sharp corners (mitre joins, outward simplification): span + a hair
    bb = lay.bbs[:lay.count]
    a0 = float(bb[:, 2].max() - bb[:, 0].min()) + 0.01
    if height is None:
        cell = Cell(problem, shapes, [int(t) for t in lay.type[:lay.count]],
                    k * problem.set_area / problem.W, seed)
        cell.set_period(a0)
    else:
        cell = Cell(problem, shapes, [int(t) for t in lay.type[:lay.count]], 0.7 * a0, seed,
                    b_min=0.7 * height, shear=shear)
        cell.set_period(a0, float(bb[:, 3].max() - bb[:, 1].min()) + 0.01)
    cell.k = k
    cell.place_all(lay.pos[:lay.count, 0], lay.pos[:lay.count, 1], lay.theta[:lay.count])
    cell.refresh_all()
    return cell


# ---- tiling ---------------------------------------------------------------------------------
def tile_counts(cell: Cell, sheet: Layout, x0s: np.ndarray) -> np.ndarray:
    """For each phase x0, how many pieces of each type lie fully inside the sheet when copies of
    the cell are laid at x0 + s*a. Returns (len(x0s), n_types)."""
    a = cell.a
    out = np.zeros((len(x0s), len(cell.shapes)), dtype=np.int64)
    for i in range(cell.m):
        t = int(cell.lay.type[i])
        _, (xlo, xhi, _, _) = sheet.rotated(t, float(cell.lay.theta[i]))
        x = float(cell.lay.pos[i, 0])
        lo = np.ceil((xlo - x - x0s) / a - 1e-12)
        hi = np.floor((xhi - x - x0s) / a + 1e-12)
        out[:, t] += np.maximum(0, hi - lo + 1).astype(np.int64)
    return out


def best_phase(cell: Cell, sheet: Layout, quantities: np.ndarray, areas: np.ndarray, n_grid: int = 2000):
    """Phase with the most complete sets; ties broken by the area of all kept pieces."""
    x0s = np.linspace(0.0, cell.a, n_grid, endpoint=False)
    cnt = tile_counts(cell, sheet, x0s)
    n = (cnt // quantities).min(axis=1)
    score = n * 1e12 + cnt @ areas
    j = int(np.argmax(score))
    return float(x0s[j]), int(n[j])


def tile(cell: Cell, sheet: Layout, x0: float) -> None:
    """Lay copies of the cell at x0 + s*a into the (empty) sheet layout, keeping every piece that
    lies fully inside the sheet."""
    a = cell.a
    sheet.count = 0
    for i in range(cell.m):
        t = int(cell.lay.type[i])
        th = float(cell.lay.theta[i])
        _, (xlo, xhi, _, _) = sheet.rotated(t, th)
        x, y = (float(v) for v in cell.lay.pos[i])
        s_lo = math.ceil((xlo - x - x0) / a - 1e-12)
        s_hi = math.floor((xhi - x - x0) / a + 1e-12)
        for s in range(s_lo, s_hi + 1):
            X = min(max(x + x0 + s * a, xlo), xhi)
            sheet.add(t, th, X, y)


def lattice_copies(cell: Cell, sheet: Layout, phi: float, origins: np.ndarray):
    """2D torus cells: for lattice rotated by phi and each origin, the copies (piece i, angle,
    X, Y) inside the sheet. Yields per piece i: (t, angle, X[n_origins, n_pts], Y[...], inside)."""
    a, by, bx = cell.a, cell.by, cell.shear * cell.a
    c, sn = math.cos(phi), math.sin(phi)
    span = math.hypot(sheet.problem.L, sheet.problem.W)
    U = int(span / by) + 3
    S = int(span / a) + 3 + U
    su = np.array([(sx, u) for sx in range(-S, S + 1) for u in range(-U, U + 1)], dtype=float)
    for i in range(cell.m):
        t = int(cell.lay.type[i])
        th = (float(cell.lay.theta[i]) + phi) % (2 * math.pi)
        _, (xlo, xhi, ylo, yhi) = sheet.rotated(t, th)
        px = cell.lay.pos[i, 0] + su[:, 0] * a + su[:, 1] * bx
        py = cell.lay.pos[i, 1] + su[:, 1] * by
        qx = c * px - sn * py
        qy = sn * px + c * py
        X = qx[None, :] + origins[:, 0:1]
        Y = qy[None, :] + origins[:, 1:2]
        inside = (X >= xlo) & (X <= xhi) & (Y >= ylo) & (Y <= yhi)
        yield t, th, X, Y, inside


def best_lattice_tiling(cell: Cell, sheet: Layout, quantities, areas, n_grid: int = 24):
    """Best (n, score, phi, origin) over lattice rotations 0 and 90 degrees and a grid of origins
    in the cell."""
    best = None
    g = (np.arange(n_grid) + 0.5) / n_grid
    fu, fv = np.meshgrid(g, g)
    fu, fv = fu.ravel(), fv.ravel()
    for phi in (0.0, math.pi / 2):
        c, sn = math.cos(phi), math.sin(phi)
        ox = fu * cell.a + fv * cell.shear * cell.a
        oy = fv * cell.by
        origins = np.column_stack([c * ox - sn * oy, sn * ox + c * oy])
        cnt = np.zeros((len(origins), len(quantities)), dtype=np.int64)
        for t, th, X, Y, inside in lattice_copies(cell, sheet, phi, origins):
            cnt[:, t] += inside.sum(axis=1)
        n = (cnt // quantities).min(axis=1)
        score = n * 1e12 + cnt @ areas
        j = int(np.argmax(score))
        if best is None or score[j] > best[1]:
            best = (int(n[j]), float(score[j]), phi, origins[j])
    return best


def tile_lattice(cell: Cell, sheet: Layout, phi: float, origin: np.ndarray) -> None:
    sheet.count = 0
    for t, th, X, Y, inside in lattice_copies(cell, sheet, phi, origin[None, :]):
        _, (xlo, xhi, ylo, yhi) = sheet.rotated(t, th)
        for j in np.nonzero(inside[0])[0]:
            sheet.add(t, th, min(max(float(X[0, j]), xlo), xhi), min(max(float(Y[0, j]), ylo), yhi))


def deficit(sheet: Layout, shapes, n: int) -> list[int]:
    """Types still needed for n complete sets, largest first."""
    have = np.bincount(sheet.type[:sheet.count], minlength=len(shapes))
    seq = []
    for s in shapes:
        seq += [s.type_idx] * max(0, n * s.quantity - int(have[s.type_idx]))
    seq.sort(key=lambda t: -shapes[t].area)
    return seq


def checked(problem: Problem, sol: dict):
    """Exact check; if some sets break a rule, drop them and check again. (sol, report)."""
    rep = check(problem, sol)
    if not rep.valid and rep.invalid_sets:
        bad = set(rep.invalid_sets)
        sol = {"placements": [q for q in sol["placements"] if q["set_id"] not in bad]}
        rep = check(problem, sol)
    return sol, rep


def solve(problem: Problem, time_limit: float = 100.0, seed: int = 0, log=None,
          ks: list[int] | None = None, fill_frac: float = 0.1,
          height: float | None = None, shear: float = 0.5,
          starts: int | None = None, race_frac: float | None = None) -> dict:
    """starts > 1 (off by default): that many cells (piece order jittered, other seeds) are
    shrunk one after the other for race_frac of the cell time and the one that tiles best is
    shrunk further for the rest. On val it did not help (575 vs 577-580 sets): run-to-run noise
    is +-1 set on a third of the files, and early density predicts the final one poorly. ks: sets per cell,
    cycled over the starts (default [1]: on val, one set per cell gave the densest cells in the
    time). fill_frac of the time is kept for the ends.
    height: use a 2D torus cell of this initial height (lattice vectors (a, 0), (shear*a, by))
    instead of the full-height cylinder; for comparison only, it loses sets at the long edges."""
    t0 = time.monotonic()
    deadline = t0 + time_limit

    best = baseline.solve(problem, min(10.0, 0.1 * time_limit))
    best_n = check(problem, best).n
    if log:
        log(f"baseline n={best_n} ({time.monotonic() - t0:.1f}s)")

    shapes = build_shapes(problem)
    quantities = np.array([s.quantity for s in shapes], dtype=np.int64)
    areas = np.array([s.area for s in shapes])
    bound = problem.area_upper_bound
    per_set = int(quantities.sum())
    sheet = Layout(problem, shapes, capacity=per_set * (bound + 2) + 8)

    # 1. cells: a race of `starts` cells, then the best one gets the rest of the time
    ks = ks or [1]
    starts = max(1, STARTS if starts is None else starts)
    race_frac = RACE_FRAC if race_frac is None else race_frac
    cell_start = time.monotonic()
    cell_end = deadline - fill_frac * time_limit
    race_end = cell_start + race_frac * (cell_end - cell_start) if starts > 1 else cell_end

    def rate(cell):
        if cell.torus:
            n = best_lattice_tiling(cell, sheet, quantities, areas)[0]
        else:
            n = best_phase(cell, sheet, quantities, areas)[1]
        return n, cell.k * problem.set_area / cell.area()

    cands = []  # (n, density, cell)
    for j in range(starts):
        k = ks[j % len(ks)]
        now = time.monotonic()
        budget = (race_end - now) / (starts - j)
        if budget <= 1.0:
            break
        cell = initial_cell(problem, shapes, k, now + budget, seed + j, height, shear, jitter=j > 0)
        if cell is None:
            continue
        cell.compress(now + budget, area_floor=k * problem.set_area)
        n, dens = rate(cell)
        if log:
            log(f"start {j}: k={k} a={cell.a:.1f} density={dens:.4f} tiled n={n} "
                f"({time.monotonic() - t0:.1f}s)")
        cands.append((n, dens, cell))
    if not cands:
        return best
    n, dens, cell = max(cands, key=lambda c: c[:2])
    cands.clear()
    area_floor = cell.k * problem.set_area
    if time.monotonic() < cell_end - 1.0:
        cell.compress(cell_end, area_floor=area_floor)
        n, dens = rate(cell)
    if n >= dens * problem.L * problem.W // problem.set_area:
        # the ends cannot take another set at this density: spend the fill time on the cell
        cell.compress(deadline - 0.5, area_floor=area_floor)
        n, dens = rate(cell)
    if log:
        log(f"cell: k={cell.k} a={cell.a:.1f} density={dens:.4f} tiled n={n} "
            f"({time.monotonic() - t0:.1f}s)")

    # 2. tile
    if cell.torus:
        _, _, phi, origin = best_lattice_tiling(cell, sheet, quantities, areas)
        tile_lattice(cell, sheet, phi, origin)
    else:
        x0, _ = best_phase(cell, sheet, quantities, areas)
        tile(cell, sheet, x0)
    sol, rep = checked(problem, sheet.to_solution())
    if log:
        log(f"tiled n={rep.n} valid={rep.valid} pieces={sheet.count} ({time.monotonic() - t0:.1f}s)")
    if not rep.valid:
        if log:
            log(f"tiling rejected: {rep.errors[:2]}")
        return best
    if rep.n > best_n:
        best, best_n = sol, rep.n
    if rep.n < n:
        return best  # the cell had an overlap the search missed; the ends cannot build on it
    feasible = sheet.copy_state()
    # more sets than the cell density allows over the whole sheet are out of reach
    bound = min(bound, int(dens * problem.L * problem.W // problem.set_area))

    # 3. ends: one more set at a time
    attempt = 0
    rng = np.random.default_rng(seed)
    n = rep.n + 1
    while n <= bound and time.monotonic() < deadline - 1.0:
        sheet.restore(feasible)
        sheet.L = problem.L
        need = deficit(sheet, shapes, n)
        if attempt:
            rng.shuffle(need)
        left = greedy_fill(sheet, need, deadline, y_steps=16)
        ok = not left
        if left:
            sheet.L = STRIP_FACTOR * problem.L
            left = greedy_fill(sheet, left, deadline, y_steps=16)
            if left:
                break
            S = Search(sheet, seed + 1000 * attempt + n)
            ok = compress(S, problem.L, deadline)
        if log:
            log(f"n={n} attempt {attempt} ok={ok} ({time.monotonic() - t0:.1f}s)")
        if ok:
            sol = sheet.to_solution()
            rep = check(problem, sol)
            if rep.valid and rep.n >= n:
                best, best_n = sol, rep.n
                feasible = sheet.copy_state()
                n = rep.n + 1
                attempt = 0
                continue
            if log:
                log(f"exact check rejected n={n}: {rep.errors[:2]}")
        attempt += 1
    return best


def main(argv=None) -> int:
    import argparse
    import json

    from .geometry import load_problem

    ap = argparse.ArgumentParser(description="Crystal (periodic cell) nesting solver")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--time-limit", type=float, default=100.0)
    ap.add_argument("--k", type=int, nargs="*", default=None)
    ap.add_argument("--height", type=float, default=None, help="2D torus cell (experimental)")
    ap.add_argument("--fill-frac", type=float, default=0.1)
    ap.add_argument("--starts", type=int, default=None)
    ap.add_argument("--race", type=float, default=None, help="share of the cell time for the race")
    args = ap.parse_args(argv)
    problem = load_problem(args.input)
    sol = solve(problem, args.time_limit, log=print, ks=args.k, height=args.height,
                fill_frac=args.fill_frac, starts=args.starts, race_frac=args.race)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(sol, f)
    rep = check(problem, sol)
    print(f"n={rep.n} valid={rep.valid} utilization={rep.utilization:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
