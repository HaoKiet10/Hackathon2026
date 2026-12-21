from pathlib import Path

import pytest

from nesting import baseline, hybrid
from nesting.checker import check
from nesting.geometry import load_problem

TRAIN = Path(__file__).resolve().parents[1] / "dataset" / "train"


@pytest.mark.skipif(not TRAIN.exists(), reason="dataset not cloned")
def test_hybrid_beats_baseline_on_loose_file():
    # the baseline gets 4 sets here; the strip compression reaches 5 within seconds
    p = load_problem(TRAIN / "set_000948.json")
    rep = check(p, hybrid.solve(p, time_limit=20))
    assert rep.valid, rep.errors[:5]
    assert rep.n >= check(p, baseline.solve(p)).n + 1


@pytest.mark.skipif(not TRAIN.exists(), reason="dataset not cloned")
def test_hybrid_never_worse_than_baseline():
    p = load_problem(TRAIN / "set_000000.json")
    rep = check(p, hybrid.solve(p, time_limit=15))
    assert rep.valid, rep.errors[:5]
    assert rep.n >= check(p, baseline.solve(p)).n
