from time import perf_counter
import unittest

from src.contour import find_pairs
from src.geometry import Transform, distance
from src.input_parser import problem_from_dict
from src.optimization import Deadline
from src.portfolio import kernels
from src.patterns import select_patterns


def example():
    return problem_from_dict({"L": 80, "W": 35, "pieces": [
        {"id": "elbow", "quantity": 1,
         "vertices": [[0, 0], [12, 0], [12, 2], [2, 2], [2, 12], [0, 12]]},
        {"id": "square", "quantity": 2, "vertices": [[0, 0], [8, 0], [8, 8], [0, 8]]},
        {"id": "circle", "quantity": 1, "radius": 2},
    ]})


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            kernels()
        except ValueError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_find_interlocking_contacts(self):
        problem = example()
        analysis = find_pairs(problem, Deadline(perf_counter() + 5))
        self.assertEqual(analysis.evaluated_types, analysis.feasible_types)
        pair = next(g[0] for g in analysis.groups if set(g[0].unit.consumption) == {"elbow", "square"})
        self.assertGreater(pair.envelope_gain, 0.25)
        self.assertGreaterEqual(distance(*pair.actual_geometry), 1)
        rotated = pair.unit.orient(123)
        moved = [member.piece.geometry(member.transform.then(Transform(x=9, y=3)))
                 for member in rotated.members]
        self.assertAlmostEqual(distance(*moved), distance(*pair.actual_geometry), places=9)

    def test_selection_preserves_quantities(self):
        problem = example()
        groups = find_pairs(problem, Deadline(perf_counter() + 5)).groups
        for absolute, threshold in ((False, 0), (True, 0), (False, 2)):
            with self.subTest(absolute=absolute, threshold=threshold):
                plan, selected = select_patterns(problem, groups, threshold=threshold, absolute_savings=absolute)
                flat = [member.piece.id for batch in plan for _ in range(batch.quantity)
                        for member in batch.unit.members]
                self.assertEqual(sorted(flat), ["circle", "elbow", "square", "square"])
                self.assertEqual(bool(selected), threshold == 0)
