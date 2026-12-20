"""Block tiling: pack a few sets densely, then repeat them along the sheet.

The sheet holds n identical copies of one set, so a dense block of k sets repeated along the
sheet is a dense sheet. Small blocks (one or two sets, 9 to 80 pieces) pack far denser in the same
time than the whole sheet (up to ~900 pieces) does.

A block's pitch is the x-extent of its inflated pieces plus 1e-3 mm: blocks placed one pitch apart
never overlap. Which mix of blocks fits is an unbounded knapsack:

    maximise  sum k * m_k   subject to   sum m_k * pitch_k <= L + SEAM_SLACK,   m_k >= 0 integer.

SEAM_SLACK is safe up to 1.0 mm: `assemble` puts the first block's inflated min x at
-HALF + EDGE_INSET, and every block's inflated max x lies at least HALF - EDGE_INSET past its
outline length (some outline touches the block's right limit, and inflation is at least HALF
everywhere), so the last outline ends by sum m_k * pitch_k - 2 * HALF + 2 * EDGE_INSET, which is
at most sum m_k * pitch_k - 1.0. 0.5 leaves a margin.

The knapsack also says how short a block must get to add one more set (`target_pitch`), so the
compression always aims at a length that adds a set.
"""
from __future__ import annotations

import math

from .geometry import Problem
from .greedy import greedy_fill
from .hybrid import set_sequence
from .layout import EDGE_INSET, Layout
from .overlap import Search, compress
from .shapes import HALF, Shape

SEAM_SLACK = 0.5  # mm of slack in the knapsack's length budget (safe up to 1.0, see above)
KS = (1, 2)  # sets per block
BLOCK_FRAC = 0.6  # share of the time limit the block phase may use
SLICE = 10.0  # s per compression slice of one block
_FLOOR_TOL = 1e-9  # relative tolerance for floors at exact boundaries


def _fit(room: float, pitch: float) -> int:
    """How many blocks of this pitch fit in room."""
    if room <= 0:
        return 0
    return max(0, math.floor(room / pitch + _FLOOR_TOL))


def sets_for(pitches: dict[int, float], L: float, slack: float = SEAM_SLACK) -> tuple[int, dict[int, int]]:
    """Most sets that blocks of these pitches (sets per block -> pitch) give on a sheet of length L,
    and how many blocks of each. Ties go to more blocks of the largest k (fewer seams)."""
    cap = L + slack
    ks = sorted(pitches, reverse=True)  # largest first: enumerated, the smallest fills the rest
    small = ks[-1]
    best_key, best_counts = None, None

    def rec(i: int, used: float, counts: dict[int, int]):
        nonlocal best_key, best_counts
        k = ks[i]
        if k == small:
            full = {**counts, small: _fit(cap - used, pitches[small])}
            sets = sum(kk * m for kk, m in full.items())
            key = (sets,) + tuple(full[kk] for kk in ks)
            if best_key is None or key > best_key:
                best_key, best_counts = key, full
            return
        for m in range(_fit(cap - used, pitches[k]) + 1):
            rec(i + 1, used + m * pitches[k], {**counts, k: m})

    rec(0, 0.0, {})
    return best_key[0], best_counts


def target_pitch(pitches: dict[int, float], k: int, L: float, slack: float = SEAM_SLACK) -> float:
    """Largest pitch for block k (the other blocks unchanged) at which the sheet holds one more set
    than now. 0.0 if no pitch does."""
    need = sets_for(pitches, L, slack)[0] + 1
    others = {j: p for j, p in pitches.items() if j != k}
    # R[s]: least total pitch of the other blocks that gives at least s sets
    R = [0.0] + [math.inf] * need
    for s in range(1, need + 1):
        for j, p in others.items():
            R[s] = min(R[s], R[max(0, s - j)] + p)
    best = 0.0
    for m in range(1, -(-need // k) + 1):
        r = R[max(0, need - k * m)]
        if r < math.inf:
            best = max(best, (L + slack - r) / m)
    return best


def pick_block(pitches: dict[int, float], L: float, slack: float = SEAM_SLACK) -> int:
    """The block whose next target needs the smallest relative shrink."""
    return max(pitches, key=lambda k: (target_pitch(pitches, k, L, slack) / pitches[k], k))


class Block:
    """k sets packed on their own strip of the sheet's width, shrunk by `compress`."""

    def __init__(self, problem: Problem, shapes: list[Shape], k: int, deadline: float, seed: int = 0):
        per_set = sum(s.quantity for s in shapes)
        self.problem, self.shapes, self.k = problem, shapes, k
        self.lay = Layout(problem, shapes, capacity=per_set * k + 8)
        self.lay.L = 3 * problem.L
        left = greedy_fill(self.lay, set_sequence(shapes, k), deadline, y_steps=16)
        self.ok = not left
        self.S = Search(self.lay, seed)

    @classmethod
    def from_copies(cls, block: "Block", copies: int, seed: int = 0) -> "Block":
        """copies translated copies of block side by side, one pitch apart."""
        b = cls.__new__(cls)
        b.problem, b.shapes, b.k, b.ok = block.problem, block.shapes, block.k * copies, block.ok
        src = block.lay
        b.lay = Layout(block.problem, block.shapes, capacity=src.count * copies + 8)
        b.lay.L = 3 * block.problem.L
        p = block.pitch
        for j in range(copies):
            for i in range(src.count):
                b.lay.add(int(src.type[i]), float(src.theta[i]), float(src.pos[i, 0]) + j * p,
                          float(src.pos[i, 1]))
        b.S = Search(b.lay, seed)
        return b

    @property
    def x_extent(self) -> tuple[float, float]:
        """Min and max x over the inflated pieces."""
        bbs = self.lay.bbs[:self.lay.count]
        return float(bbs[:, 0].min()), float(bbs[:, 2].max())

    @property
    def pitch(self) -> float:
        a, b = self.x_extent
        return b - a + 1e-3

    @property
    def length(self) -> float:
        return self.lay.length_used()

    def shrink_to(self, pitch_target: float, deadline: float) -> bool:
        """Compress toward pitch_target until it is reached or the deadline passes; the layout
        stays at its shortest feasible state. True if the pitch is now at most pitch_target."""
        compress(self.S, max(1.0, pitch_target - (self.pitch - self.length)), deadline)
        return self.pitch <= pitch_target


def assemble(problem: Problem, shapes: list[Shape], blocks: dict[int, Block], counts: dict[int, int],
             capacity: int) -> Layout:
    """counts[k] copies of each block along the sheet, larger blocks first, each block starting
    1e-3 mm past the previous one's inflated pieces (so a block takes exactly its pitch)."""
    lay = Layout(problem, shapes, capacity)
    lay.L = problem.L
    prev_max = None
    for k in sorted(counts, reverse=True):
        b = blocks[k]
        lo, hi = b.x_extent
        src = b.lay
        for _ in range(counts[k]):
            # the first block's inflated pieces start at -HALF + EDGE_INSET: its outlines stay at
            # x >= EDGE_INSET because inflation is at least HALF everywhere
            off = (-HALF + EDGE_INSET if prev_max is None else prev_max + 1e-3) - lo
            for i in range(src.count):
                lay.add(int(src.type[i]), float(src.theta[i]), float(src.pos[i, 0]) + off,
                        float(src.pos[i, 1]))
            prev_max = hi + off
    if lay.length_used() > problem.L:
        raise ValueError(f"blocks need {lay.length_used():.3f} mm > L = {problem.L}")
    return lay
