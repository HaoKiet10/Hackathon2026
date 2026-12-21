from time import perf_counter
import unittest

from src.contour import PAIR_COPY_MIN_SAVING, find_pairs, pair_copies
from src.geometry import SEARCH_GAP, Transform, distance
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


def single_piece(name, vertices, quantity=2):
    return problem_from_dict({"L": 400, "W": 120, "pieces": [
        {"id": name, "quantity": quantity, "vertices": vertices}]})


def chevron(quantity=2):
    # Its best pair leaves notches that a second copy of the pair fills (saves about 12%).
    return single_piece("chevron", [[0, 0], [10, 0], [20, 10], [10, 20], [0, 20], [10, 10]], quantity)


def trapezoid():
    # A second copy of its best pair saves only about 3.4%, under the 3.5% bar.
    return single_piece("trapezoid", [[0, 0], [30, 0], [25, 10], [5, 10]])


def gap_box(unit):
    return min((pose.width + SEARCH_GAP) * (pose.height + SEARCH_GAP)
               for pose in (unit.orient(angle) for angle in (0, 90, 180, 270)))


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

    def test_pair_copies_interlock_two_copies_of_a_pair(self):
        problem = chevron()
        groups = find_pairs(problem, Deadline(perf_counter() + 5)).groups
        added = pair_copies(problem, groups, Deadline(perf_counter() + 5))
        self.assertEqual(len(added), 1)
        group = added[0][0]
        pair = groups[0][0]
        self.assertEqual(group.unit.consumption, {"chevron": 4})
        self.assertLessEqual(gap_box(group.unit), 2 * gap_box(pair.unit) * (1 - PAIR_COPY_MIN_SAVING))
        shapes = group.unit.orient(37).shapes
        for i in range(4):
            for j in range(i + 1, 4):
                self.assertGreaterEqual(distance(shapes[i], shapes[j]), 1)

    def test_pair_copies_need_the_minimum_saving(self):
        problem = trapezoid()
        groups = find_pairs(problem, Deadline(perf_counter() + 5)).groups
        self.assertEqual(pair_copies(problem, groups, Deadline(perf_counter() + 5)), [])
        problem = chevron()
        groups = find_pairs(problem, Deadline(perf_counter() + 5)).groups
        self.assertEqual(pair_copies(problem, groups, Deadline(perf_counter() + 5), min_saving=0.5), [])

    def test_pair_copies_skip_circles_and_expired_deadlines(self):
        problem = example()
        groups = find_pairs(problem, Deadline(perf_counter() + 5)).groups
        added = pair_copies(problem, groups, Deadline(perf_counter() + 5))
        self.assertTrue(all(not m.piece.radius for g in added for m in g[0].unit.members))
        groups = find_pairs(chevron(), Deadline(perf_counter() + 5)).groups
        self.assertEqual(pair_copies(chevron(), groups, Deadline(perf_counter() - 1)), [])
