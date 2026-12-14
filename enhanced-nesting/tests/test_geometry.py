import unittest

import numpy as np
from shapely import Polygon

from src.geometry import Circle, Transform, distance, fits, intersects, move, polygon
from src.input_parser import problem_from_dict


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.square = Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])

    def test_rotation_and_translation(self):
        np.testing.assert_allclose(Transform(90).apply([(2, 1), (0, 0)]),
                                   [(-1, 2), (0, 0)], atol=1e-12)
        np.testing.assert_allclose(Transform(x=3, y=-4).apply([(2, 1)]), [(5, -3)])
        self.assertEqual(move(self.square, 3, 4).bounds, (3, 4, 5, 6))

    def test_circle_geometry(self):
        circle = Circle(3, 4, 2)
        self.assertEqual(circle.bounds, (1, 2, 5, 6))
        self.assertEqual(move(circle, 2, -1), Circle(5, 3, 2))
        self.assertEqual(distance(circle, Circle(6, 8, 2)), 1)
        self.assertEqual(distance(self.square, Circle(5, 1, 2)), 1)
        self.assertEqual(distance(Circle(1, 1, 0.1), self.square), 0)
        self.assertAlmostEqual(distance(self.square, Circle(5, 6, 2)), 3)

    def test_polygon_intersection_and_distance(self):
        for offset in (0, 1, 2):
            self.assertTrue(intersects(self.square, move(self.square, offset, 0)))
        self.assertAlmostEqual(distance(self.square, move(self.square, 5, 6)), 5)
        self.assertFalse(intersects(self.square, move(self.square, 3, 0)))

    def test_concavity_and_boundary(self):
        shape = polygon([(0, 0), (9, 0), (9, 2), (2, 2), (2, 9), (0, 9)])
        circle = Circle(4, 4, 1)
        self.assertTrue(fits(shape.bounds, 9, 9))
        self.assertFalse(fits(circle.bounds, 4, 5))
        self.assertEqual(distance(shape, circle), 1)
        with self.assertRaisesRegex(ValueError, "invalid polygon"):
            polygon([(0, 0), (2, 2), (0, 2), (2, 0)])

    def test_input_features_and_vertex_order(self):
        original = [(11, 12), (11, 26), (20, 12)]
        problem = problem_from_dict({"L": 31, "W": 20, "pieces": [
            {"id": "triangle", "quantity": 2, "vertices": original},
            {"id": "circle", "quantity": 1, "radius": 2},
        ]})
        triangle, circle = problem.pieces
        np.testing.assert_array_equal(triangle.vertices, original)
        self.assertEqual(triangle.features.vertex_count, 3)
        self.assertEqual(triangle.features.area, 63)
        self.assertEqual(circle.features.vertex_count, 0)
        self.assertAlmostEqual(problem.set_area, 126 + 4 * np.pi)
        transform = Transform(172, 0.1, -20)
        np.testing.assert_allclose(transform.apply(triangle.local_vertices),
                                   triangle.original_transform(transform).apply(original))

    def test_invalid_schema(self):
        for record in ({"radius": 1, "quantity": True}, {"radius": -1, "quantity": 1},
                       {"vertices": [[0, 0], [1, 0], [0, "2"]], "quantity": 1},
                       {"vertices": [[0, 0], [1, 0], [0, 2]], "radius": 1, "quantity": 1}):
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, "piece 0"):
                problem_from_dict({"L": 5, "W": 5, "pieces": [{"id": "piece", **record}]})
