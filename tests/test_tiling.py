"""Block tiling: the knapsack over block pitches, blocks and their assembly, and the solver."""
import pytest

from nesting.tiling import pick_block, sets_for, target_pitch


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
