"""Hybrid solver: baseline floor -> greedy strip packing -> overlap-minimising compression.

1. The rectangle baseline gives a valid layout with n0 sets in about a second (the fallback).
2. The pieces of n0 + 1 sets are packed bottom-left into an open-ended strip of the sheet's width.
3. The strip is shrunk step by step down to the sheet length; after every shrink the guided
   local search moves pieces until nothing overlaps (`overlap.compress`).
4. If that succeeds the layout is checked exactly, kept, and one more set is added: its pieces are
   greedily dropped into the holes (and past the end of the sheet), then compressed again.
   If compression stops making progress, the attempt is restarted from the last feasible layout
   with a shuffled piece order and a new seed, instead of grinding on until time runs out.
5. When time runs out, the best layout that passed the exact check is returned.
"""
from __future__ import annotations

import os
import time

import numpy as np

from . import baseline
from .checker import check
from .geometry import Problem
from .greedy import greedy_fill
from .layout import Layout
from .overlap import Search, compress
from .shapes import build_shapes

STRIP_FACTOR = 3.0  # length of the open-ended strip, in sheet lengths
# how compress shrinks the strip (see overlap.compress); the env var is for benchmarking
COMPRESS_MODE = os.environ.get("NESTING_COMPRESS_MODE", "alternate")
# restart an attempt after this many seconds without 0.3% progress; off by default because on
# val it did not help (549 vs 550 sets). Set NESTING_STALL_TIME=20 to experiment.
STALL_TIME = float(os.environ.get("NESTING_STALL_TIME", "inf"))
MIN_RESTART = 8.0  # s left needed to start another attempt


def set_sequence(shapes, n_sets: int, rng=None) -> list[int]:
    """Pieces of n sets, set after set, largest first within a set. With rng the areas are
    jittered by up to 15%, so restarts try other orders."""
    seq = []
    for _ in range(n_sets):
        one = [s.type_idx for s in shapes for _ in range(s.quantity)]
        jit = {t: 1.0 if rng is None else rng.uniform(0.85, 1.15) for t in set(one)}
        seq += sorted(one, key=lambda t: -shapes[t].area * jit[t])
    return seq


def solve(problem: Problem, time_limit: float = 100.0, seed: int = 0, log=None) -> dict:
    t0 = time.monotonic()
    deadline = t0 + time_limit

    best = baseline.solve(problem, min(10.0, 0.1 * time_limit))
    best_n = check(problem, best).n
    if log:
        log(f"baseline n={best_n} ({time.monotonic() - t0:.1f}s)")

    shapes = build_shapes(problem)
    per_set = sum(s.quantity for s in shapes)
    lay = Layout(problem, shapes, capacity=per_set * (problem.area_upper_bound + 2) + 8)
    return grow(problem, shapes, lay, best, best_n, None, deadline, seed, log, t0)[0]


def grow(problem: Problem, shapes, lay: Layout, best: dict, best_n: int, feasible, deadline: float,
         seed: int = 0, log=None, t0: float | None = None) -> tuple[dict, int]:
    """Add one set at a time until time runs out: start from `feasible` (a Layout state holding
    best_n sets on the sheet, or None to pack best_n + 1 sets greedily from scratch), drop one more
    set's pieces into the holes and past the end, compress to the sheet length, check exactly.
    `lay` needs room for per_set * (area bound + 2) + 8 pieces. Returns the best checked solution
    and its n."""
    if t0 is None:
        t0 = time.monotonic()
    bound = problem.area_upper_bound
    n = best_n + 1
    rng = np.random.default_rng(seed)
    attempt = 0
    while n <= bound and deadline - time.monotonic() > (0 if attempt == 0 else MIN_RESTART):
        # starting point for n sets: greedy strip from scratch, or one more set on the last fit
        jitter = rng if attempt else None
        if feasible is None:
            lay.count = 0
            lay.L = STRIP_FACTOR * problem.L
            left = greedy_fill(lay, set_sequence(shapes, n, jitter), deadline, y_steps=16)
        else:
            lay.restore(feasible)
            lay.L = STRIP_FACTOR * problem.L  # holes first, then past the end of the sheet
            left = greedy_fill(lay, set_sequence(shapes, 1, jitter), deadline, y_steps=16)
        if left:
            break
        S = Search(lay, seed + 1000 * attempt + n)
        ok = compress(S, problem.L, deadline, mode=COMPRESS_MODE, stall_time=STALL_TIME)
        if log:
            log(f"n={n} attempt {attempt} compress ok={ok} L={lay.length_used():.1f} "
                f"({time.monotonic() - t0:.1f}s)")
        if ok:
            sol = lay.to_solution()
            rep = check(problem, sol)
            if rep.valid and rep.n == n:
                best, best_n = sol, n
                feasible = lay.copy_state()
                n += 1
                attempt = 0
                continue
            if log:
                log(f"exact check rejected n={n}: {rep.errors[:2]}")
        attempt += 1
    return best, best_n


def main(argv=None) -> int:
    import argparse
    import json

    from .geometry import load_problem

    ap = argparse.ArgumentParser(description="Hybrid nesting solver")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--time-limit", type=float, default=100.0)
    args = ap.parse_args(argv)
    problem = load_problem(args.input)
    sol = solve(problem, args.time_limit, log=print)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(sol, f)
    rep = check(problem, sol)
    print(f"n={rep.n} valid={rep.valid} utilization={rep.utilization:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
