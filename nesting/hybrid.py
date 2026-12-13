"""Hybrid solver: baseline floor -> greedy strip packing -> overlap-minimising compression.

1. The rectangle baseline gives a valid layout with n0 sets in about a second (the fallback).
2. The pieces of n0 + 1 sets are packed bottom-left into an open-ended strip of the sheet's width.
3. The strip is shrunk step by step down to the sheet length; after every shrink the guided
   local search moves pieces until nothing overlaps (`overlap.compress`).
4. If that succeeds the layout is checked exactly, kept, and one more set is added: its pieces are
   greedily dropped into the holes (and past the end of the sheet), then compressed again.
5. When time runs out, the best layout that passed the exact check is returned.
"""
from __future__ import annotations

import os
import time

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


def set_sequence(shapes, n_sets: int) -> list[int]:
    """Pieces of n sets, set after set, largest first within a set."""
    one = sorted([s.type_idx for s in shapes for _ in range(s.quantity)], key=lambda t: -shapes[t].area)
    return one * n_sets


def solve(problem: Problem, time_limit: float = 100.0, seed: int = 0, log=None) -> dict:
    t0 = time.monotonic()
    deadline = t0 + time_limit

    best = baseline.solve(problem, min(10.0, 0.1 * time_limit))
    best_n = check(problem, best).n
    if log:
        log(f"baseline n={best_n} ({time.monotonic() - t0:.1f}s)")

    shapes = build_shapes(problem)
    per_set = sum(s.quantity for s in shapes)
    bound = problem.area_upper_bound
    lay = Layout(problem, shapes, capacity=per_set * (bound + 2) + 8)

    n = best_n + 1
    if n > bound:
        return best
    lay.L = STRIP_FACTOR * problem.L
    left = greedy_fill(lay, set_sequence(shapes, n), deadline, y_steps=16)
    if left:
        return best
    S = Search(lay, seed)
    while time.monotonic() < deadline:
        ok = compress(S, problem.L, deadline, mode=COMPRESS_MODE)
        if log:
            log(f"n={n} compress ok={ok} L={lay.length_used():.1f} ({time.monotonic() - t0:.1f}s)")
        if not ok:
            break
        sol = lay.to_solution()
        rep = check(problem, sol)
        if not (rep.valid and rep.n == n):
            if log:
                log(f"exact check rejected n={n}: {rep.errors[:2]}")
            break
        best, best_n = sol, n
        n += 1
        if n > bound:
            break
        # add one more set: holes first, then past the end of the sheet
        S.set_length(STRIP_FACTOR * problem.L)
        left = greedy_fill(lay, set_sequence(shapes, 1), deadline, y_steps=16)
        if left:
            break
        S = Search(lay, seed + n)
    return best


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
