import copy

import pytest

from nesting.checker import check
from nesting.geometry import problem_from_dict

# The example from the problem statement.
EXAMPLE_INPUT = {"L": 6000, "W": 1500, "pieces": [
    {"id": "R1", "quantity": 2, "vertices": [[0, 0], [60, 0], [60, 80], [0, 80]]},
    {"id": "C1", "quantity": 1, "radius": 50}]}

SET1 = [
    {"set_id": 1, "piece_id": "R1", "vertices": [[0, 0], [60, 0], [60, 80], [0, 80]]},
    {"set_id": 1, "piece_id": "R1", "vertices": [[180, 0], [180, 60], [100, 60], [100, 0]]},
    {"set_id": 1, "piece_id": "C1", "center": [260, 50]},
]
SET2 = [
    {"set_id": 2, "piece_id": "R1", "vertices": [[400, 0], [460, 0], [460, 80], [400, 80]]},
    {"set_id": 2, "piece_id": "R1", "vertices": [[580, 0], [580, 60], [500, 60], [500, 0]]},
    {"set_id": 2, "piece_id": "C1", "center": [660, 50]},
]


@pytest.fixture
def problem():
    return problem_from_dict(EXAMPLE_INPUT)


def test_statement_example_n1(problem):
    rep = check(problem, {"placements": SET1})
    assert rep.valid, rep.errors
    assert rep.n == 1
    set_area = 2 * 60 * 80 + 3.141592653589793 * 50 ** 2
    assert rep.waste_area == pytest.approx(6000 * 1500 - set_area)


def test_statement_example_n2(problem):
    rep = check(problem, {"placements": SET1 + SET2})
    assert rep.valid, rep.errors
    assert rep.n == 2


def test_empty_is_valid(problem):
    rep = check(problem, {"placements": []})
    assert rep.valid and rep.n == 0
    assert rep.waste_area == 6000 * 1500


def test_mirror_rejected():
    p = problem_from_dict({"L": 6000, "W": 1500, "pieces": [
        {"id": "T", "quantity": 1, "vertices": [[0, 0], [100, 0], [0, 30]]}]})
    mirrored = [[0, 0], [-100, 0], [0, 30]]  # reflected in the y axis, same order
    rep = check(p, {"placements": [{"set_id": 1, "piece_id": "T",
                                     "vertices": [[x + 200, y + 200] for x, y in mirrored]}]})
    assert not rep.valid and rep.n == 0


def test_rotated_copy_accepted():
    import math
    p = problem_from_dict({"L": 6000, "W": 1500, "pieces": [
        {"id": "T", "quantity": 1, "vertices": [[0, 0], [100, 0], [0, 30]]}]})
    t = math.radians(37)
    v = [[500 + x * math.cos(t) - y * math.sin(t), 500 + x * math.sin(t) + y * math.cos(t)]
         for x, y in [[0, 0], [100, 0], [0, 30]]]
    rep = check(p, {"placements": [{"set_id": 1, "piece_id": "T", "vertices": v}]})
    assert rep.valid, rep.errors


def test_gap_exactly_one_mm_ok_and_less_rejected(problem):
    sq = {"L": 6000, "W": 1500, "pieces": [{"id": "S", "quantity": 2,
                                           "vertices": [[0, 0], [10, 0], [10, 10], [0, 10]]}]}
    p = problem_from_dict(sq)

    def sol(dx):
        return {"placements": [
            {"set_id": 1, "piece_id": "S", "vertices": [[0, 0], [10, 0], [10, 10], [0, 10]]},
            {"set_id": 1, "piece_id": "S",
             "vertices": [[10 + dx, 0], [20 + dx, 0], [20 + dx, 10], [10 + dx, 10]]}]}

    assert check(p, sol(1.0)).valid
    rep = check(p, sol(0.999))
    assert not rep.valid and rep.n == 0


def test_outside_sheet_rejected(problem):
    bad = copy.deepcopy(SET1)
    bad[0]["vertices"] = [[-1, 0], [59, 0], [59, 80], [-1, 80]]
    rep = check(problem, {"placements": bad})
    assert not rep.valid and rep.n == 0


def test_circle_overlap_rejected(problem):
    bad = copy.deepcopy(SET1)
    bad[2]["center"] = [230, 50]  # radius 50 reaches x=180, touching the rectangle
    rep = check(problem, {"placements": bad})
    assert not rep.valid


def test_incomplete_set_not_counted(problem):
    rep = check(problem, {"placements": SET1 + SET2[:2]})
    assert rep.n == 1 and not rep.valid
    assert rep.n_strict == 0  # the organisers' demo checker gives n = 0 on any error


def test_missing_vertex_invalidates_set(problem):
    bad = copy.deepcopy(SET2)
    bad[0]["vertices"] = bad[0]["vertices"][:3]
    rep = check(problem, {"placements": SET1 + bad})
    assert rep.n == 1


def test_gap_violation_invalidates_both_sets(problem):
    bad = copy.deepcopy(SET2)
    bad[0]["vertices"] = [[310.5, 0], [370.5, 0], [370.5, 80], [310.5, 80]]  # 0.5 mm from C1 of set 1
    rep = check(problem, {"placements": SET1 + bad})
    assert rep.n == 0
