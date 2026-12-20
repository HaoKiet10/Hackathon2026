import unittest
from time import perf_counter

import numpy as np

from src.contour import compact_trial, strips
from src.geometry import Transform, distance
from src.hybrid import ENHANCED, Search, run_strategy
from src.input_parser import problem_from_dict
from src.nesting import NestingSettings
from src.optimization import Deadline
from src.patterns import Batch, Member, Pattern, select_patterns, singleton_plan
from src.portfolio import kernels
from src.validator import validate_solution


def triangles():
    return problem_from_dict({"L": 100, "W": 60, "pieces": [
        {"id": "tri", "quantity": 2, "vertices": [[0, 0], [18, 0], [0, 18]]}]})


class EnhancedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            kernels()
        except ValueError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_strip_extrema_include_oblique_edges_and_horizontal_endpoints(self):
        pose = singleton_plan(triangles())[0].unit.orient(0)
        spans = strips(pose, 3, 0)[1:-1]
        np.testing.assert_allclose(spans[:, 0], 0)
        np.testing.assert_allclose(spans[:, 1], [18, 15, 12, 9, 6, 3])

    def test_contour_and_pairing_can_beat_rectangle_limit(self):
        problem = triangles()
        runs = {name: run_strategy(problem, name, NestingSettings()) for name in ENHANCED}
        base = runs["greedy-plus"].solution.complete_sets
        for name, run in runs.items():
            self.assertTrue(validate_solution(problem, run.solution.payload).valid)
            if name != "greedy-plus":
                self.assertGreater(run.solution.complete_sets, base)
        pair, count = runs["pairing-plus"].selected[0]
        self.assertEqual(count, 1)
        self.assertGreaterEqual(distance(*pair.actual_geometry), 1)
        self.assertGreaterEqual(runs["hybrid-plus"].solution.complete_sets,
                                runs["pairing-plus"].solution.complete_sets)

    def test_mixed_shapes_are_rigid_and_deterministic(self):
        problem = problem_from_dict({"L": 60, "W": 30, "pieces": [
            {"id": "dot", "quantity": 2, "radius": 1.5},
            {"id": "L", "quantity": 1,
             "vertices": [[2, 2], [14, 2], [14, 5], [4, 5], [4, 13], [2, 13]]}]})
        for name in ENHANCED:
            run = run_strategy(problem, name, NestingSettings(), capture=True)
            report = validate_solution(problem, run.solution.payload)
            self.assertTrue(report.valid, report.errors)
            self.assertGreater(report.complete_sets, 0)
            self.assertEqual(len(report.shapes), report.complete_sets*3)
            self.assertEqual(run.solution.payload, run_strategy(problem, name, NestingSettings()).solution.payload)
            self.assertTrue(all(event["improvement"] >= 0 for event in run.events))
            self.assertTrue(all(event["candidate_valid"] is not False for event in run.events))

    def test_single_copy_can_pair_across_sets_and_leave_an_odd_piece(self):
        problem = problem_from_dict({"L": 42, "W": 22, "pieces": [
            {"id": "tri", "quantity": 1, "vertices": [[0, 0], [18, 0], [0, 18]]}]})
        run = run_strategy(problem, "pairing-plus", NestingSettings())
        self.assertGreater(run.solution.complete_sets, run.initial_score)
        self.assertTrue(validate_solution(problem, run.solution.payload).valid)
        self.assertEqual(run.selected[0][1], 0.5)
        plan, choices = select_patterns(problem, run.analysis.groups, sets=5)
        self.assertEqual(choices[0][1], 2)
        self.assertEqual([(len(b.unit.members), b.quantity) for b in plan], [(2, 2), (1, 1)])

    def test_impossible_fit_and_expired_deadlines(self):
        problem = problem_from_dict({"L": 60, "W": 4, "pieces": [
            {"id": "circle", "quantity": 1, "radius": 3}]})
        for name in ENHANCED:
            for p, deadline in ((problem, None), (triangles(), perf_counter()-1)):
                result = run_strategy(p, name, NestingSettings(), deadline)
                self.assertEqual(result.solution.complete_sets, 0)
                self.assertTrue(result.solution.validation.valid)

    def test_compact_can_fill_the_space_inside_a_rigid_pair(self):
        problem = problem_from_dict({"L": 28, "W": 41, "pieces": [
            {"id": "bar", "quantity": 2, "vertices": [[0, 0], [10, 0], [10, 40], [0, 40]]},
            {"id": "dot", "quantity": 1, "radius": 2.5}]})
        bar, dot = problem.pieces
        pair = Pattern("bars", (Member(bar), Member(bar, Transform(x=18))))
        plan = (Batch(pair, 1), Batch(Pattern("dot", (Member(dot),)), 1))
        settings = NestingSettings()
        start = perf_counter()
        search = Search(problem, settings, Deadline(start+5), start, False)
        layout, _ = compact_trial(search, plan, 40, search.deadline)
        self.assertIsNotNone(layout)
        solution = search.evaluate(layout)
        self.assertTrue(solution.validation.valid, solution.validation.errors)
        self.assertEqual(solution.complete_sets, 1)

    def test_pair_copies_reach_every_stage_and_can_be_disabled(self):
        # Four per set, so one set can use a 4-piece group and the pair fine-tune meets it.
        problem = problem_from_dict({"L": 120, "W": 64, "pieces": [
            {"id": "chevron", "quantity": 4,
             "vertices": [[0, 0], [10, 0], [20, 10], [10, 20], [0, 20], [10, 10]]}]})
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                run = run_strategy(problem, "hybrid-compact", NestingSettings(pair_copies=enabled))
                report = validate_solution(problem, run.solution.payload)
                self.assertTrue(report.valid, report.errors)
                sizes = {len(group[0].unit.members) for group in run.analysis.groups}
                self.assertEqual(4 in sizes, enabled)

    def test_disabled_pairing_is_respected(self):
        settings = NestingSettings(use_pairing=False)
        for strategy in ("pairing-plus", "hybrid-plus", "hybrid-compact"):
            run = run_strategy(triangles(), strategy, settings)
            self.assertFalse(run.pairing_enabled)
            self.assertFalse(run.selected)
            self.assertEqual(run.analysis.generated, 0)
