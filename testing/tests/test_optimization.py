from collections import Counter
from dataclasses import replace
from time import perf_counter
import unittest

from src.geometry import Transform
from src.input_parser import problem_from_dict
from src.nesting import Layout, PlacedUnit
from src.optimization import Deadline, better, evaluate
from src.patterns import Member


def fixture():
    return problem_from_dict({"L": 24, "W": 13, "pieces": [
        {"id": "L", "quantity": 1, "vertices": [[0, 0], [7, 0], [7, 2], [2, 2], [2, 6], [0, 6]]},
        {"id": "dot", "quantity": 2, "radius": 1.25},
    ]})


def at(piece, x, y):
    member = Member(piece, Transform(x=x, y=y))
    return PlacedUnit(piece.id, (member,), piece.geometry(member.transform).bounds)


class SolutionTests(unittest.TestCase):
    def test_complete_sets_and_common_ranking(self):
        problem = fixture()
        shape, dot = problem.pieces
        units = [at(shape, 0, 0), at(dot, 5, 5), at(dot, 9, 5), at(dot, 13, 5)]
        solution = evaluate(problem, Layout(units, Counter({"L": 1, "dot": 3})), perf_counter())
        self.assertTrue(solution.validation.valid)
        self.assertEqual(solution.complete_sets, 1)
        self.assertEqual(solution.placed_before_trimming, 4)
        self.assertEqual(len(solution.layout.units), 3)
        self.assertEqual(solution.waste_area, problem.fabric_area - problem.set_area)
        self.assertFalse(better(replace(solution, elapsed=solution.elapsed + 1), solution))
        self.assertFalse(better(replace(solution, elapsed=0, validation=replace(
            solution.validation, issues=["invalid"])), solution))

    def test_deadline_slices_remain_within_global_end(self):
        deadline = Deadline(perf_counter() + 1)
        self.assertGreater(deadline.slice(0.4).remaining, 0.35)
        self.assertLessEqual(deadline.slice(1).end, deadline.end)
        self.assertFalse(Deadline(perf_counter() - 1).useful)
