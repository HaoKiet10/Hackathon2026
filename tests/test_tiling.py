"""Block tiling: the knapsack over block pitches, blocks and their assembly, and the solver."""
import time
from pathlib import Path

import pytest

from nesting import baseline, tiling
from nesting.checker import check
from nesting.geometry import load_problem, problem_from_dict
from nesting.shapes import build_shapes
from nesting.tiling import Block, assemble, block_phase, pick_block, sets_for, target_pitch

TRAIN = Path(__file__).resolve().parents[1] / "dataset" / "train"
needs_data = pytest.mark.skipif(not TRAIN.exists(), reason="dataset not cloned")


# ---- knapsack (hand-checked with the throwaway test's block lengths + 1 mm) ------------------

def test_sets_for_mixes_blocks():
    # 10 two-set blocks use 5620 mm; the 380.5 mm left holds one one-set block
    assert sets_for({1: 307.0, 2: 562.0}, 6000) == (21, {1: 1, 2: 10})


def test_sets_for_prefers_bigger_blocks_on_ties():
    # 16 x 366 and 15 x 366 + 2 x 194 both give 32 sets: fewer seams wins
    assert sets_for({1: 194.0, 2: 366.0}, 6000) == (32, {1: 0, 2: 16})
    assert sets_for({1: 563.0, 2: 1183.0}, 6000) == (10, {1: 0, 2: 5})


def test_sets_for_single_block():
    assert sets_for({1: 307.0}, 6000) == (19, {1: 19})


def test_target_pitch():
    p = {1: 307.0, 2: 562.0}
    # 22 sets: eleven two-set blocks, or twenty-two one-set blocks
    assert target_pitch(p, 2, 6000) == pytest.approx(6000.5 / 11)
    assert target_pitch(p, 1, 6000) == pytest.approx(6000.5 / 22)
    assert target_pitch({1: 307.0}, 1, 6000) == pytest.approx(6000.5 / 20)


def test_target_pitch_reaches_next_set():
    p = {1: 307.0, 2: 562.0}
    for k in (1, 2):
        assert sets_for({**p, k: target_pitch(p, k, 6000)}, 6000)[0] == 22


def test_pick_block_prefers_smaller_shrink():
    # the two-set block needs 545.5 / 562 (-2.9%), the one-set block 272.75 / 307 (-11%)
    assert pick_block({1: 307.0, 2: 562.0}, 6000) == 2


def test_pick_block_among_blocks_still_in_play():
    assert pick_block({1: 307.0, 2: 562.0}, 6000, among={1}) == 1


# ---- blocks and assembly ----------------------------------------------------------------------

@needs_data
def test_block_packs_one_set_and_copies():
    p = load_problem(TRAIN / "set_000005.json")
    shapes = build_shapes(p)
    b1 = Block(p, shapes, 1, time.monotonic() + 10)
    assert b1.ok and b1.lay.count == sum(s.quantity for s in shapes)
    b1.shrink_to(0.0, time.monotonic() + 10)
    assert b1.S.exact_ok()
    b2 = Block.from_copies(b1, 2)
    assert b2.k == 2 and b2.lay.count == 2 * b1.lay.count
    assert b2.pitch == pytest.approx(2 * b1.pitch, abs=1e-6)


@needs_data
@pytest.mark.parametrize("name", ["set_000005.json", "set_000640.json"])
def test_assembled_blocks_pass_exact_check(name):
    # set_000640 has sharper pieces: mitred corners reach furthest across the seams
    p = load_problem(TRAIN / name)
    shapes = build_shapes(p)
    b1 = Block(p, shapes, 1, time.monotonic() + 10)
    b1.shrink_to(0.0, time.monotonic() + 10)
    blocks = {1: b1, 2: Block.from_copies(b1, 2)}
    n, counts = sets_for({k: b.pitch for k, b in blocks.items()}, p.L)
    lay = assemble(p, shapes, blocks, counts, capacity=sum(s.quantity for s in shapes) * (n + 2) + 8)
    rep = check(p, lay.to_solution())
    assert rep.valid, rep.errors[:5]
    assert rep.n == n and lay.length_used() <= p.L


@needs_data
def test_shrink_to_reaches_pitch_target():
    # compress aims at a length; the pitch's margin over the length changes as pieces move, so
    # reaching the length once can leave the pitch a hair above the target (set_000841, k = 2)
    p = load_problem(TRAIN / "set_000841.json")
    shapes = build_shapes(p)
    b1 = Block(p, shapes, 1, time.monotonic() + 10)
    assert b1.shrink_to(target_pitch({1: b1.pitch}, 1, p.L), time.monotonic() + 10)
    b2 = Block.from_copies(b1, 2)
    t2 = target_pitch({1: b1.pitch, 2: b2.pitch}, 2, p.L)
    assert b2.shrink_to(t2, time.monotonic() + 20)
    assert b2.pitch <= t2


@needs_data
def test_block_phase_two_set_block_never_longer_than_copies():
    p = load_problem(TRAIN / "set_000005.json")
    shapes = build_shapes(p)
    blocks = block_phase(p, shapes, time.monotonic() + 20)
    assert set(blocks) == {1, 2}
    assert blocks[2].lay.count == 2 * blocks[1].lay.count
    assert blocks[2].pitch <= 2 * blocks[1].pitch + 1e-6


# ---- the solver -------------------------------------------------------------------------------

@needs_data
def test_tiling_never_worse_than_baseline():
    p = load_problem(TRAIN / "set_000000.json")
    rep = check(p, tiling.solve(p, time_limit=15))
    assert rep.valid, rep.errors[:5]
    assert rep.n >= check(p, baseline.solve(p)).n


def test_nothing_fits_returns_valid():
    # a 1600 mm square fits the 1500 mm sheet width in no rotation
    p = problem_from_dict({"L": 6000, "W": 1500, "pieces": [
        {"id": "big", "quantity": 1, "vertices": [[0, 0], [1600, 0], [1600, 1600], [0, 1600]]}]})
    rep = check(p, tiling.solve(p, time_limit=5))
    assert rep.valid and rep.n == 0


def test_circles_tile_validly():
    p = problem_from_dict({"L": 6000, "W": 1500, "pieces": [
        {"id": "R1", "quantity": 2, "vertices": [[0, 0], [600, 0], [600, 800], [0, 800]]},
        {"id": "C1", "quantity": 1, "radius": 500}]})
    rep = check(p, tiling.solve(p, time_limit=10))
    assert rep.valid, rep.errors[:5]
    assert rep.n >= check(p, baseline.solve(p)).n


@needs_data
def test_respects_time_limit():
    p = load_problem(TRAIN / "set_000005.json")
    tiling.solve(p, time_limit=3)  # warm-up: numba compile time is not the solver's
    t = time.perf_counter()
    tiling.solve(p, time_limit=15)
    assert time.perf_counter() - t < 15 + 3
