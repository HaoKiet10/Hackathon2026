"""The kernel must agree with Shapely on whether two polygons overlap, and slides must stop
exactly at first contact."""
import math
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

from nesting import kernel as K
from nesting.geometry import load_problem
from nesting.shapes import build_shapes

TRAIN = Path(__file__).resolve().parents[1] / "dataset" / "train"
pytestmark = pytest.mark.skipif(not TRAIN.exists(), reason="dataset not cloned")


def placed(poly, theta, dx, dy):
    out = np.empty_like(poly)
    K.rotate_into(poly, len(poly), math.cos(theta), math.sin(theta), out)
    out += (dx, dy)
    return out


def bb(P):
    return np.array(K.bbox_of(P, len(P)))


@pytest.fixture(scope="module")
def polys():
    out = []
    for name in ["set_000000.json", "set_000007.json", "set_000123.json"]:
        out += [s.infl for s in build_shapes(load_problem(TRAIN / name))]
    return out


def test_penetration_matches_shapely(polys):
    rng = np.random.default_rng(1)
    buf = np.empty((20000, 2))
    disagree = 0
    for _ in range(3000):
        a, b = rng.choice(len(polys), 2)
        A = placed(polys[a], rng.uniform(0, 2 * math.pi), *rng.uniform(-150, 150, 2))
        B = placed(polys[b], rng.uniform(0, 2 * math.pi), 0.0, 0.0)
        pen = K.penetration(A, len(A), bb(A), B, len(B), bb(B), buf)
        sa, sb = Polygon(A), Polygon(B)
        inter = sa.intersection(sb).area
        if (pen > 1e-7) != (inter > 1e-6):
            disagree += 1
    assert disagree == 0


def test_identical_pieces_at_same_spot_collide(polys):
    buf = np.empty((50000, 2))
    for P in polys[:20]:
        A = placed(P, 0.7, 100.0, 50.0)
        B = A.copy()
        assert K.penetration(A, len(A), bb(A), B, len(B), bb(B), buf) > 1.0
        verts = B[None].copy()
        d = K.first_free_shift(A, len(A), bb(A), 0, 0.0, 5000.0, verts, np.array([len(B)]),
                               bb(B)[None], 1, buf)
        assert d > 1.0  # must not stay on top of the identical piece


def test_piece_inside_another_sharing_an_edge_overlaps():
    big = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
    small = np.array([[0.0, 40.0], [20.0, 40.0], [20.0, 60.0], [0.0, 60.0]])  # shares x=0 edge
    buf = np.empty((1000, 2))
    assert K.penetration(big, 4, bb(big), small, 4, bb(small), buf) > 1.0
    assert K.penetration(small, 4, bb(small), big, 4, bb(big), buf) > 1.0
    side = small - (20.0, 0.0)  # touching from outside along x=0
    assert K.penetration(big, 4, bb(big), side, 4, bb(side), buf) == 0.0


def test_small_piece_nearly_inside_big_one_overlaps():
    big = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
    small = np.array([[-0.01, 40.0], [20.0, 40.0], [20.0, 60.0], [-0.01, 60.0]])  # pokes 0.01 out
    buf = np.empty((1000, 2))
    # moving the small piece 0.01 right puts it inside, not apart: the overlap is ~20 mm
    assert K.penetration(small, 4, bb(small), big, 4, bb(big), buf) > 19.0
    assert K.penetration(big, 4, bb(big), small, 4, bb(small), buf) > 19.0


def test_first_free_shift_is_leftmost(polys):
    rng = np.random.default_rng(3)
    buf = np.empty((50000, 2))
    for _ in range(200):
        obstacles = [placed(polys[k], rng.uniform(0, 2 * math.pi), *rng.uniform(0, 400, 2))
                     for k in rng.choice(len(polys), 5)]
        vmax = max(len(o) for o in obstacles)
        verts = np.zeros((len(obstacles), vmax, 2))
        nv = np.array([len(o) for o in obstacles])
        bbs = np.array([bb(o) for o in obstacles])
        for j, o in enumerate(obstacles):
            verts[j, :len(o)] = o
        A = placed(polys[rng.integers(len(polys))], rng.uniform(0, 2 * math.pi), -300.0, rng.uniform(0, 400))
        d = K.first_free_shift(A, len(A), bb(A), 0, 0.0, 3000.0, verts, nv, bbs, len(obstacles), buf)
        # any shift between 0 and d (sampled) must collide with something
        for s in np.linspace(0.0, d, 25)[:-1]:
            if s > d - 0.01:
                continue
            At = A + (s, 0.0)
            sA = Polygon(At)
            assert any(sA.intersection(Polygon(o)).area > 0 or Polygon(o).contains(sA) for o in obstacles), (s, d)


def test_first_free_shift_stops_at_contact(polys):
    rng = np.random.default_rng(2)
    buf = np.empty((50000, 2))
    for _ in range(300):
        obstacles = [placed(polys[k], rng.uniform(0, 2 * math.pi), *rng.uniform(0, 600, 2))
                     for k in rng.choice(len(polys), 6)]
        vmax = max(len(o) for o in obstacles)
        verts = np.zeros((len(obstacles), vmax, 2))
        nv = np.zeros(len(obstacles), dtype=np.int64)
        bbs = np.zeros((len(obstacles), 4))
        for j, o in enumerate(obstacles):
            verts[j, :len(o)] = o
            nv[j] = len(o)
            bbs[j] = bb(o)
        A = placed(polys[rng.integers(len(polys))], rng.uniform(0, 2 * math.pi), 0.0, rng.uniform(0, 600))
        axis = int(rng.integers(2))
        d = K.first_free_shift(A, len(A), bb(A), axis, -200.0, 2000.0, verts, nv, bbs, len(obstacles), buf)
        assert np.isfinite(d)
        shift = np.zeros(2)
        shift[axis] = d
        At = A + shift
        sA = Polygon(At)
        overlaps = [sA.intersection(Polygon(o)).area for o in obstacles]
        contained = any(Polygon(o).contains(sA) or sA.contains(Polygon(o)) for o in obstacles)
        if not contained:
            assert max(overlaps) < 1e-6, (d, overlaps)


def test_outward_simplification_contains_and_is_cheap():
    from shapely.geometry import Polygon as SP
    from nesting.shapes import SIMPLIFY_BUDGET, inflate, simplify_outward, HALF
    rng = np.random.default_rng(7)
    for _ in range(200):
        k = int(rng.integers(8, 60))
        ang = np.sort(rng.uniform(0, 2 * math.pi, k))
        r = rng.uniform(50, 150, k)
        v = np.column_stack([r * np.cos(ang), r * np.sin(ang)])  # star-shaped, CCW
        infl = inflate(v, HALF)
        q = simplify_outward(infl, SIMPLIFY_BUDGET)
        P, Q = SP(infl), SP(q)
        assert Q.is_valid and Q.buffer(1e-9).covers(P)
        assert Q.area <= P.area * (1 + SIMPLIFY_BUDGET) + 1e-6
        assert len(q) <= len(infl)


def test_penetration_sees_stacked_congruent_pieces():
    # Two copies of one piece pushed to the same edge, 0.0048 mm apart in y (from a compressed
    # set_000640 block). The contact intervals of the edge pairs meet at the shift where the
    # pieces coincide, but rounding leaves ~3e-14 gaps between their ends; they must still merge.
    A = np.array([[-5.0989999999997693e-01, 6.1240388751572527e+02],
                  [-5.0990000000000002e-01, 2.2224650174949565e+02],
                  [1.5372100000000000e+01, 2.2224650174949565e+02],
                  [1.5372100000000021e+01, 5.9386206393881776e+02]])
    B = np.array([[-5.0989999999997693e-01, 6.1239911740504397e+02],
                  [-5.0990000000000002e-01, 2.2224173163881434e+02],
                  [1.5372100000000000e+01, 2.2224173163881434e+02],
                  [1.5372100000000021e+01, 5.9385729382813645e+02]])
    buf = np.empty((1000, 2))
    assert K.penetration_axis(A, 4, B, 4, 1, buf) > 390.0
    assert K.penetration(A, 4, bb(A), B, 4, bb(B), buf) == pytest.approx(15.882, abs=1e-3)
