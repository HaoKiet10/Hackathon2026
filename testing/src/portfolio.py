"""Multi-rule rectangle search with exact validation at stage boundaries."""

from collections import Counter
import ctypes as ct
from functools import cache
from itertools import chain
from pathlib import Path
from random import Random
import sys
from time import perf_counter

import numpy as np

from .geometry import SEARCH_GAP, Transform
from .nesting import Layout, PlacedUnit, oriented_plan
from .patterns import Member, order_key, singleton_plan


@cache
def kernels():
    path = Path(__file__).with_name("_packing.dll" if sys.platform == "win32" else "_packing.so")
    if not path.exists():
        raise ValueError("Run python build_packing.py once before using the enhanced strategies")
    dll = ct.CDLL(str(path))
    real, integer = ct.c_double, ct.c_int
    array = np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS")
    jobs = np.ctypeslib.ndpointer(np.int32, ndim=2, flags="C_CONTIGUOUS")
    dll.rectangles.argtypes = [real, real, real, integer, array, jobs, integer, array, real]
    dll.exclusions.argtypes = [array, integer, array, integer, array]
    dll.exclusions.restype = None
    dll.contours.argtypes = [real, real, real, real, array, jobs, array, array,
                             jobs, integer, array, real]
    dll.compact.argtypes = [real, real, real, real, array, integer, jobs, array,
                            array, jobs, integer, array, integer, ct.c_uint, real,
                            array, array, integer, jobs]
    return dll


def materialize(poses, coordinates):
    units, counts = [], Counter()
    for index, x, y in coordinates.tolist():
        key, pose = poses[int(index)]
        members = tuple(Member(m.piece, Transform(m.transform.angle, m.transform.x+x, m.transform.y+y))
                        for m in pose.members)
        counts.update(m.piece.id for m in members)
        units.append(PlacedUnit(key, members, (x, y, x+pose.width, y+pose.height)))
    return Layout(units, counts)


def job_table(prepared, poses, order, restricted=False):
    rows = []
    for batch, choices in prepared:
        first = len(poses)
        best = min(choices, key=lambda o: o.width * o.height)
        seen = set()
        for pose in choices:
            if restricted and pose.width*pose.height > best.width*best.height * (1+1e-8):
                continue
            size = round(pose.width, 7), round(pose.height, 7)
            if size not in seen:
                poses.append((batch.unit.key, pose))
                seen.add(size)
        rows.append((order_key(batch, best, order), (first, len(poses), batch.quantity)))
    return np.array([row for _, row in sorted(rows)], dtype=np.int32)


def trial_buffer(jobs, target):
    # Bound the allocation even for extremely small pieces on a large sheet.
    count = sum(map(int, jobs[:, 2])) * target
    if count > 1_000_000:
        return None
    jobs = jobs.copy()
    jobs[:, 2] *= target
    return jobs, np.empty((count, 3))


def varied_orders(trial, seed, attempts):
    """Perturb box areas for sorting only, preserving every pose and count."""
    _, restricted, poses, jobs, sizes = trial
    first = jobs[:, 0]
    areas = sizes[first, 0] * sizes[first, 1]
    rng = Random(seed)
    seen = {tuple(range(len(jobs)))}
    for attempt in range(attempts):
        spread = (0.35, 0.8, 1.5, 3.0)[attempt % 4]
        weights = [area * 2 ** rng.uniform(-spread, spread) for area in areas]
        order = tuple(sorted(range(len(jobs)), key=weights.__getitem__, reverse=True))
        if order not in seen:
            seen.add(order)
            yield "varied-area", restricted, poses, jobs[list(order)], sizes


def rect_search(problem, plan, settings, deadline, stats, floor, *, max_copies=None, retries=0):
    prepared = oriented_plan(plan, settings, problem, deadline.end)
    if not prepared:
        return None, {}
    min_area = sum(batch.quantity * min((p.width+SEARCH_GAP)*(p.height+SEARCH_GAP)
                                        for p in choices) for batch, choices in prepared)
    high = min(problem.area_bound, int((problem.length+SEARCH_GAP)*(problem.width+SEARCH_GAP)
                                       / min_area + 1e-9))
    if max_copies is not None:
        high = min(max_copies, high)
    if high <= floor:
        return None, {}
    trials = []
    seen = set()
    orders = ("bbox", "maxside", "width", "area", "diagonal", "perimeter")
    for restricted in (True, False):
        for order in orders:
            poses = []
            jobs = job_table(prepared, poses, order, restricted)
            sizes = np.array([(o.width, o.height) for _, o in poses])
            key = jobs.tobytes(), sizes.tobytes()
            if key in seen:
                continue
            seen.add(key)
            trials.append((order, restricted, poses, jobs, sizes))
    kernel = kernels().rectangles
    proposal, detail = None, {}
    low = floor
    while low < high and deadline.useful:
        # Probe close to the envelope bound first, then bisect if necessary.
        target = high if high-low <= 3 else (low+high+1)//2
        success = False
        extra = varied_orders(trials[0], settings.seed, retries) if len(prepared) > 1 else ()
        for order, restricted, poses, jobs, sizes in chain(trials, extra):
            buffers = trial_buffer(jobs, target)
            if buffers is None:
                break
            tasks, output = buffers
            for rule in range(4):
                if not deadline.useful:
                    return proposal, detail
                stats["packing_attempts"] += 1
                written = kernel(problem.length, problem.width, SEARCH_GAP, rule, sizes,
                                 tasks, len(tasks), output, deadline.remaining)
                if written == len(output):
                    proposal = materialize(poses, output)
                    detail = dict(order=order, minimum_boxes=restricted,
                                  rule=("short-side", "bottom-left", "compact", "area-fit")[rule])
                    success = True
                    break
            if success:
                break
        if success:
            low = target
        else:
            high = target - 1
    return proposal, detail


def rectangle_stage(search, deadline, plan=None, label=None):
    began, before = perf_counter(), search.best.complete_sets
    layout, detail = rect_search(search.problem, singleton_plan(search.problem) if plan is None else plan,
                                 search.settings, deadline.before_validation(), search.stats, before)
    search.stats["nesting_seconds"] += perf_counter() - began
    candidate = search.evaluate(layout, deadline) if layout else None
    search.submit(candidate)
    search.record(label or ("greedy-plus" if plan is None else "pairing-plus"), before, began, candidate,
                  search.best, **detail)
