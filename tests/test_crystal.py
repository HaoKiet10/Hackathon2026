import time
from pathlib import Path

import numpy as np
import pytest

from nesting import baseline, crystal
from nesting.checker import check
from nesting.geometry import load_problem, problem_from_dict
from nesting.layout import Layout
from nesting.shapes import build_shapes

TRAIN = Path(__file__).resolve().parents[1] / "dataset" / "train"

L_SHAPE = [[0, 0], [300, 0], [300, 100], [100, 100], [100, 250], [0, 250]]
EXAMPLE = {"L": 6000, "W": 1500, "pieces": [
    {"id": "L1", "quantity": 2, "vertices": L_SHAPE},
    {"id": "T1", "quantity": 1, "vertices": [[0, 0], [400, 0], [200, 180]]},
    {"id": "C1", "quantity": 1, "radius": 60}]}


def _sheet(p, shapes):
    q = np.array([s.quantity for s in shapes])
    return Layout(p, shapes, capacity=int(q.sum()) * (p.area_upper_bound + 2) + 8)


def test_ghosts_follow_their_master():
    p = problem_from_dict(EXAMPLE)
    cell = crystal.initial_cell(p, build_shapes(p), 1, time.monotonic() + 10)
    cell.place(0, cell.types[0], 0.3, cell.a + 5.0, 200.0)  # wrapped back into [0, a)
    assert cell.lay.pos[0, 0] == pytest.approx(5.0)
    base = cell.m
    for k, (sx, u) in enumerate(cell.shifts):
        assert u == 0
        assert cell.lay.pos[base + k, 0] == pytest.approx(5.0 + sx * cell.a)
        assert cell.lay.pos[base + k, 1] == pytest.approx(200.0)
        assert cell.lay.theta[base + k] == pytest.approx(0.3)


def test_overlap_across_the_period_boundary_is_seen():
    p = problem_from_dict({"L": 6000, "W": 1500, "pieces": [
        {"id": "S", "quantity": 2, "vertices": [[0, 0], [100, 0], [100, 100], [0, 100]]}]})
    shapes = build_shapes(p)
    cell = crystal.Cell(p, shapes, [0, 0], a_min=150.0)
    cell.set_period(400.0)
    # piece 0 sticks out past x = a by 30 mm, piece 1 starts at x = 10: they meet only through
    # the periodic image of piece 1 at x + a
    cell.place_all([380.0, 60.0], [300.0, 300.0], [0.0, 0.0])
    cell.refresh_all()
    assert cell.pens[0].max() > 0
    assert not cell.feasible()
    cell.place_all([200.0, 60.0], [300.0, 300.0], [0.0, 0.0])
    cell.refresh_all()
    assert cell.feasible()


def test_compressed_cell_tiles_into_a_valid_layout():
    p = problem_from_dict(EXAMPLE)
    shapes = build_shapes(p)
    cell = crystal.initial_cell(p, shapes, 1, time.monotonic() + 10)
    a0 = cell.a
    cell.compress(time.monotonic() + 5, area_floor=p.set_area)
    assert cell.a < a0
    assert cell.feasible()
    sheet = _sheet(p, shapes)
    q = np.array([s.quantity for s in shapes])
    areas = np.array([s.area for s in shapes])
    x0, n = crystal.best_phase(cell, sheet, q, areas)
    crystal.tile(cell, sheet, x0)
    # the counting used to pick the phase agrees with what is laid out
    cnt = crystal.tile_counts(cell, sheet, np.array([x0]))[0]
    assert list(np.bincount(sheet.type[:sheet.count], minlength=len(shapes))) == list(cnt)
    rep = check(p, sheet.to_solution())
    assert rep.valid, rep.errors[:5]
    assert rep.n == n
    # one cell per period: about L / a sets, minus what the ends cut off
    assert n >= int(p.L / cell.a) - 2


def test_torus_cell_tiles_into_a_valid_layout():
    p = problem_from_dict(EXAMPLE)
    shapes = build_shapes(p)
    cell = crystal.initial_cell(p, shapes, 1, time.monotonic() + 10, height=300.0, shear=0.5)
    assert cell.torus
    cell.compress(time.monotonic() + 5, area_floor=p.set_area)
    assert cell.feasible()
    sheet = _sheet(p, shapes)
    q = np.array([s.quantity for s in shapes])
    areas = np.array([s.area for s in shapes])
    n, _, phi, origin = crystal.best_lattice_tiling(cell, sheet, q, areas)
    crystal.tile_lattice(cell, sheet, phi, origin)
    rep = check(p, sheet.to_solution())
    assert rep.valid, rep.errors[:5]
    assert rep.n == n > 0


def test_jittered_start_is_a_feasible_cell_and_keeps_its_step():
    p = problem_from_dict(EXAMPLE)
    cell = crystal.initial_cell(p, build_shapes(p), 1, time.monotonic() + 10, seed=3, jitter=True)
    assert cell.feasible()
    cell.compress(time.monotonic() + 3, area_floor=p.set_area)
    assert cell.feasible()
    assert 0.0005 <= cell.r <= 0.01  # the next compress call starts from this step


def test_compress_with_kicks_ends_feasible_and_no_larger():
    p = problem_from_dict(EXAMPLE)
    cell = crystal.initial_cell(p, build_shapes(p), 1, time.monotonic() + 10)
    a0 = cell.a
    cell.compress(time.monotonic() + 6, area_floor=p.set_area, stall=0.5)
    assert cell.kicks > 0
    assert cell.feasible()  # a kick never leaves the cell in a stretched or overlapping state
    assert cell.a < a0


@pytest.mark.parametrize("starts", [1, 3])
def test_solve_small_example_is_valid(starts):
    p = problem_from_dict(EXAMPLE)
    rep = check(p, crystal.solve(p, time_limit=10, starts=starts))
    assert rep.valid, rep.errors[:5]
    assert rep.n >= check(p, baseline.solve(p)).n


@pytest.mark.skipif(not TRAIN.exists(), reason="dataset not cloned")
def test_crystal_beats_baseline_on_training_file():
    # baseline 24 sets; a one-set cylinder cell tiles to ~28 within 30 s
    p = load_problem(TRAIN / "set_000617.json")
    rep = check(p, crystal.solve(p, time_limit=30))
    assert rep.valid, rep.errors[:5]
    assert rep.n >= check(p, baseline.solve(p)).n + 2
