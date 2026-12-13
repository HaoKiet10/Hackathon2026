from pathlib import Path

import pytest

from nesting.baseline import solve
from nesting.checker import check
from nesting.geometry import load_problem, problem_from_dict

TRAIN = Path(__file__).resolve().parents[1] / "dataset" / "train"


def test_statement_example_packs_many_sets():
    p = problem_from_dict({"L": 6000, "W": 1500, "pieces": [
        {"id": "R1", "quantity": 2, "vertices": [[0, 0], [60, 0], [60, 80], [0, 80]]},
        {"id": "C1", "quantity": 1, "radius": 50}]})
    rep = check(p, solve(p))
    assert rep.valid, rep.errors[:5]
    assert rep.n > 100


@pytest.mark.skipif(not TRAIN.exists(), reason="dataset not cloned")
@pytest.mark.parametrize("name", ["set_000000.json", "set_000001.json", "set_000999.json"])
def test_training_files_valid(name):
    p = load_problem(TRAIN / name)
    rep = check(p, solve(p))
    assert rep.valid, rep.errors[:5]
    assert rep.n >= 1
