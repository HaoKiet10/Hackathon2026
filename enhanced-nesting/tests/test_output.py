import json
import unittest

from src.exporter import encode_solution
from src.geometry import Transform
from src.input_parser import problem_from_dict
from src.nesting import PlacedUnit
from src.patterns import Member
from src.set_assignment import assign_sets
from src.validator import validate_solution


def example():
    return problem_from_dict({"L": 40, "W": 20, "pieces": [
        {"id": "tri", "quantity": 2, "vertices": [[5, 7], [9, 7], [6, 10]]},
        {"id": "dot", "quantity": 1, "radius": 1},
    ]})


def unit(piece, x, y):
    transform = Transform(x=x, y=y)
    return PlacedUnit("single", (Member(piece, transform),), piece.geometry(transform).bounds)


class OutputTests(unittest.TestCase):
    def test_trim_and_serialize_complete_sets(self):
        problem = example()
        triangle, circle = problem.pieces
        units = [unit(triangle, x, 0) for x in (0, 5, 10, 15, 20)]
        units += [unit(circle, x, 5) for x in (2, 8)]
        assigned = assign_sets(problem, units)
        payload = encode_solution(assigned)
        self.assertEqual(len(assigned), 6)
        self.assertIn('"center": [2.0000000000, 5.0000000000]', payload)
        data = json.loads(payload)
        self.assertEqual(data["placements"][0]["vertices"], [[0, 0], [4, 0], [1, 3]])
        self.assertEqual({entry["set_id"] for entry in data["placements"]}, {1, 2})
        self.assertEqual(validate_solution(problem, payload).complete_sets, 2)

    def test_validator_rejects_mirroring_scaling_and_wrong_vertex_count(self):
        problem = example()
        for vertices in ([[4, 0], [0, 0], [3, 3]], [[0, 0], [8, 0], [2, 6]], [[0, 0], [4, 0]]):
            with self.subTest(vertices=vertices):
                result = validate_solution(problem, {"placements": [
                    {"set_id": 1, "piece_id": "tri", "vertices": vertices}]})
                self.assertFalse(result.valid)
                self.assertTrue(any("vertex" in e or "coordinates" in e for e in result.errors))

    def test_validator_detects_bad_ids_duplicates_boundary_and_quantities(self):
        result = validate_solution(example(), {"placements": [
            {"set_id": 1, "piece_id": "dot", "center": [0.5, 4]},
            {"set_id": 1, "piece_id": "dot", "center": [0.5, 4]},
            {"set_id": True, "piece_id": [], "vertices": []},
        ]})
        for error in ("set_id must be an integer", "unknown piece ID", "duplicate geometry",
                      "outside fabric", "quantity 0", "quantity 2", "gap 0"):
            self.assertTrue(any(error in item for item in result.errors), result.errors)
        self.assertEqual(result.complete_sets, 0)

    def test_checker_tolerance_including_across_sets(self):
        problem = problem_from_dict({"L": 10, "W": 6, "pieces": [
            {"id": "circle", "quantity": 1, "radius": 1}]})
        for gap, expected in ((1, True), (0.9999995, True), (0.999998, False)):
            with self.subTest(gap=gap):
                result = validate_solution(problem, {"placements": [
                    {"set_id": 1, "piece_id": "circle", "center": [1, 1]},
                    {"set_id": 2, "piece_id": "circle", "center": [3 + gap, 1]},
                ]})
                self.assertEqual(result.valid, expected)
