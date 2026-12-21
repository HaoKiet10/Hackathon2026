"""Conservative horizontal strips for contour placement and rigid pair discovery."""

from math import ceil
from itertools import combinations_with_replacement
from time import perf_counter

import numpy as np

from .geometry import SEARCH_GAP, Circle, Transform, distance
from .patterns import (Member, PairAnalysis, PairPattern, Pattern, order_key,
                       select_patterns, singleton_plan)
from .portfolio import kernels, materialize, rect_search, rectangle_stage, trial_buffer


def shape_strips(shape, size, pitch, margin):
    """Extrema of the shape in each horizontal band, including edge crossings."""
    low = np.arange(-1, size+1) * pitch - margin
    high = low + pitch + 2*margin
    if isinstance(shape, Circle):
        dy = np.maximum(0, np.maximum(low - shape.y, shape.y - high))
        dx = np.sqrt(np.maximum(0, shape.radius**2 - dy**2))
        spans = np.column_stack((shape.x - dx - margin, shape.x + dx + margin))
        spans[dy > shape.radius] = (np.inf, -np.inf)
        return spans
    vertices = np.asarray(shape.exterior.coords)
    x, y = vertices.T
    # Clip each edge to every band it crosses. The two endpoints suffice for
    # the extrema, even when the polygon has multiple disjoint spans in a band.
    bottom = np.minimum(y[:-1], y[1:])
    top = np.maximum(y[:-1], y[1:])
    first = np.maximum(0, np.floor((bottom-margin)/pitch).astype(int) + 1)
    last = np.minimum(size+1, np.floor((top+margin)/pitch).astype(int) + 1)
    counts = last-first+1
    edge = np.repeat(np.arange(len(bottom)), counts)
    row = np.arange(len(edge)) + np.repeat(first - (np.cumsum(counts)-counts), counts)
    dy = np.diff(y)[edge]
    dx = np.diff(x)[edge]
    slope = dx / np.where(dy == 0, 1, dy)
    left = x[edge] + (np.maximum(bottom[edge], low[row])-y[edge])*slope
    right = x[edge] + (np.minimum(top[edge], high[row])-y[edge])*slope
    right = np.where(dy == 0, x[edge+1], right)
    spans = np.full((size+2, 2), (np.inf, -np.inf))
    np.minimum.at(spans[:, 0], row, np.minimum(left,right)-margin)
    np.maximum.at(spans[:, 1], row, np.maximum(left,right)+margin)
    return spans


def strips(pose, pitch, margin):
    size = ceil(pose.height / pitch)
    spans = shape_strips(pose.shapes[0], size, pitch, margin)
    for shape in pose.shapes[1:]:
        other = shape_strips(shape, size, pitch, margin)
        spans[:, 0] = np.minimum(spans[:, 0], other[:, 0])
        spans[:, 1] = np.maximum(spans[:, 1], other[:, 1])
    return spans


def aligned_pair(a, b, fixed, moving, pitch, problem):
    """Search both horizontal limits at each sampled relative height."""
    offsets = np.empty((len(fixed)+len(moving)-1, 2))
    kernels().exclusions(fixed, len(fixed), moving, len(moving), offsets)
    y = (np.arange(len(offsets))-len(moving))*pitch
    x = offsets.ravel()
    y = np.repeat(y, 2)
    keep = np.isfinite(x)
    x, y = x[keep], y[keep]
    w = np.maximum(a.width, x+b.width)-np.minimum(x, 0)
    h = np.maximum(a.height, y+b.height)-np.minimum(y, 0)
    area = w*h
    fits = ((w <= problem.length) & (h <= problem.width) |
            (h <= problem.length) & (w <= problem.width))
    area[~fits] = np.inf
    if not fits.any():
        return None
    i = area.argmin()
    return float(area[i]), float(x[i]), float(y[i])


def make_pair(key, winner, separate, analysis):
    area, x, y, a, b = winner
    gain = 1-area/separate
    if gain <= 1e-8:
        return None
    second = b.members[0]
    moved = Member(second.piece, second.transform.then(Transform(x=x, y=y)))
    pose = Pattern(key, (a.members[0], moved)).orient(0)
    analysis.distance_checks += 1
    if distance(*pose.shapes) < SEARCH_GAP - 1e-7:
        return None
    analysis.valid_contacts += 1
    unit = Pattern(key, pose.members)
    return PairPattern(unit, gain, pose.width, pose.height, unit.area/area, gain, pose.shapes)


# A pair merged with a copy of itself must save this share of the two pair boxes. Below it the
# larger box costs more in rectangle packing than it saves (chosen on training files outside
# validation/val.txt: offering every copy lost sets, this bar gained them).
PAIR_COPY_MIN_SAVING = 0.035


def gap_box(pose):
    """Area a pose takes in rectangle packing, including the gap to its neighbours."""
    return (pose.width + SEARCH_GAP) * (pose.height + SEARCH_GAP)


def smallest_box(unit):
    return min(gap_box(unit.orient((unit.base_angle + turn) % 360)) for turn in (0, 90, 180, 270))


def pair_copies(problem, groups, deadline, min_saving=PAIR_COPY_MIN_SAVING):
    """Four-piece groups: each pair interlocked with a copy of itself, kept when the merged box
    saves at least `min_saving` of the two pair boxes. Returns new groups for `groups`."""
    pitch = max(1.1, problem.width / 1200)
    single_box = {piece.id: smallest_box(Pattern(piece.id, (Member(piece),), piece.preferred_angle))
                  for piece in problem.pieces}
    added = []
    for group in groups:
        unit = group[0].unit
        if not deadline.useful:
            break
        if len(unit.members) != 2 or any(m.piece.radius for m in unit.members):
            continue
        best = None
        moving = [unit.orient(turn) for turn in (0, 90, 180, 270)]
        for fixed in (unit.orient(0), unit.orient(90)):
            if fixed.width > problem.length or fixed.height > problem.width:
                continue
            padded = strips(fixed, pitch, SEARCH_GAP)
            for other in moving:
                if not deadline.useful:
                    break
                contact = aligned_pair(fixed, other, padded, strips(other, pitch, 0)[1:-1],
                                       pitch, problem)
                if contact is None:
                    continue
                _, x, y = contact
                shifted = tuple(Member(m.piece, m.transform.then(Transform(x=x, y=y)))
                                for m in other.members)
                merged = Pattern("copies", fixed.members + shifted).orient(0)
                if (merged.width > problem.length or merged.height > problem.width
                        or (best is not None and gap_box(merged) >= gap_box(best))):
                    continue
                # Strips are conservative per band; confirm the real gap between the copies.
                if all(distance(a, b) >= SEARCH_GAP - 1e-7
                       for a in merged.shapes[:2] for b in merged.shapes[2:]):
                    best = merged
        if best is None or gap_box(best) > 2 * smallest_box(unit) * (1 - min_saving):
            continue
        quad = Pattern(unit.key + ":copies", best.members)
        gain = 1 - gap_box(best) / sum(single_box[m.piece.id] for m in quad.members)
        added.append([PairPattern(quad, gain, best.width, best.height,
                                  quad.area / (best.width * best.height), gain, best.shapes)])
    return added


def analyze_contours(problem, prepared, pitch, deadline):
    began = perf_counter()
    analysis = PairAnalysis([])
    poses, batches, _, profiles, padded, raw = prepared
    pairs = [(a, b) for a, b in combinations_with_replacement(batches, 2)
             if a is not b or a[0].quantity >= 2 or problem.area_bound >= 2]
    analysis.feasible_types = len(pairs)
    for lhs, rhs in sorted(pairs, key=lambda ab: -sum(b[0].unit.area for b in ab)):
        if not deadline.useful:
            break
        winner = None
        for i in range(lhs[1], min(lhs[1]+2, lhs[2])):
            a = poses[i][1]
            start, n = profiles[i]
            for j in range(rhs[1], rhs[2]):
                b = poses[j][1]
                pos, m = profiles[j]
                candidate = aligned_pair(a, b, padded[start:start+n+2], raw[pos+1:pos+m+1],
                                         pitch, problem)
                if candidate and (winner is None or candidate[0] < winner[0]):
                    winner = (*candidate, a, b)
        analysis.evaluated_types += 1
        if not winner:
            continue
        a, b = winner[-2:]
        pair = make_pair(f"strip-pair:{lhs[1]}:{rhs[1]}", winner,
                         a.width*a.height+b.width*b.height, analysis)
        if pair:
            analysis.groups.append([pair])
    analysis.seconds = perf_counter()-began
    return analysis


def prepare(problem, pitch, deadline, plan=None):
    poses, raw, padded, profiles, batches = [], [], [], [], []
    offset = 0
    for batch in singleton_plan(problem) if plan is None else plan:
        first = len(poses)
        circle = len(batch.unit.members)==1 and batch.unit.members[0].piece.radius
        for turn in ((0,) if circle else (0, 90, 180, 270)):
            if not deadline.useful:
                return None
            pose = batch.unit.orient((batch.unit.base_angle + turn) % 360)
            if pose.width > problem.length or pose.height > problem.width:
                continue
            poses.append((batch.unit.key, pose))
            raw.append(strips(pose, pitch, 0))
            padded.append(strips(pose, pitch, SEARCH_GAP))
            profiles.append((offset, len(raw[-1])-2))
            offset += len(raw[-1])
        if first == len(poses):
            return None
        batches.append((batch, first, len(poses)))
    sizes = np.array([(pose.width, pose.height) for _, pose in poses])
    return poses, batches, sizes, np.array(profiles, np.int32), np.vstack(padded), np.vstack(raw)


def contour_stage(search, deadline, pitch, order, weight, bank, plan=None):
    began, before = perf_counter(), search.best.complete_sets
    problem = search.problem
    window = deadline.before_validation()
    key = pitch, plan is not None
    if key not in bank:
        bank[key] = prepare(problem, pitch, window, plan)
    if not bank[key]:
        return
    poses, batches, sizes, profiles, padded, raw = bank[key]
    tasks = sorted(batches, key=lambda b: order_key(b[0], poses[b[1]][1], order))
    jobs = np.array([(first, end, batch.quantity) for batch, first, end in tasks], np.int32)
    kernel = kernels().contours
    low, high = before, problem.area_bound
    proposal = None
    while low < high and window.useful:
        target = (low+high+1)//2
        buffers = trial_buffer(jobs, target)
        if buffers is None:
            high = target-1
            continue
        counts, output = buffers
        search.stats["packing_attempts"] += 1
        written = kernel(problem.length, problem.width, pitch, weight, sizes, profiles, padded,
                         raw, counts, len(counts), output, window.remaining)
        if written == len(output):
            proposal = output
            low = target
        else:
            high = target-1
    layout = materialize(poses, proposal) if proposal is not None else None
    search.stats["nesting_seconds"] += perf_counter()-began
    candidate = search.evaluate(layout, deadline) if layout else None
    search.submit(candidate)
    search.record("contour", before, began, candidate, search.best,
                  pitch=pitch, order=order, width_weight=weight, paired=plan is not None)


def find_pairs(problem, deadline, bank=None):
    pitch = max(1.1, problem.width / 1200)
    prepared = prepare(problem, pitch, deadline)
    if prepared is None:
        return None
    if bank is not None:
        bank[pitch, False] = prepared
    return analyze_contours(problem, prepared, pitch, deadline)


def pair_stage(search, bank, deadline):
    began = perf_counter()
    analysis = find_pairs(search.problem, deadline, bank)
    if analysis is None:
        return None
    search.run.pairing_enabled = True
    if search.settings.pair_copies:
        analysis.groups.extend(pair_copies(search.problem, analysis.groups, deadline))
    search.run.analysis = analysis
    search.stats["pair_seconds"] += perf_counter() - began
    plan, choices = select_patterns(search.problem, search.run.analysis.groups,
                                    threshold=search.settings.threshold)
    search.known_pairs.update((p.unit.key, (p, n)) for p, n in choices)
    if choices and deadline.useful:
        rectangle_stage(search, deadline, plan)
        return plan
    return None


def refine_pairs(search, deadline):
    """Retest large pairs near their chosen angles, then try two quota matchings."""
    began = perf_counter()
    analysis = search.run.analysis
    problem = search.problem
    pitch = max(1.1, max(problem.length, problem.width)/6000)
    modes = (False, True)
    selected = {}
    for absolute in modes:
        _, choices = select_patterns(problem, analysis.groups, threshold=search.settings.threshold,
                                     absolute_savings=absolute)
        for pair, count in choices:
            selected[pair.unit.key] = count*pair.envelope_area
    groups = sorted(analysis.groups, key=lambda g: -selected.get(g[0].unit.key, 0))
    for group in groups[:8]:
        pair = group[0]
        if not deadline.useful or selected.get(pair.unit.key, 0) < 0.025*problem.set_area:
            break
        if len(pair.unit.members) != 2:
            continue
        lhs, rhs = pair.unit.members
        if lhs.piece.radius or rhs.piece.radius:
            continue
        a = Pattern("a", (Member(lhs.piece),))
        b = Pattern("b", (Member(rhs.piece),))
        best = None
        for turn in (0, 90):
            for delta in (0, -1, 1, -3, 3, -6, 6, -10, 10):
                if not deadline.useful:
                    break
                pa = a.orient((lhs.transform.angle+turn+delta) % 360)
                pb = b.orient((rhs.transform.angle+turn+delta) % 360)
                candidate = aligned_pair(pa, pb, strips(pa, pitch, SEARCH_GAP),
                                         strips(pb, pitch, 0)[1:-1], pitch, problem)
                if candidate and candidate[0] < (best[0] if best else pair.envelope_area):
                    best = (*candidate, pa, pb)
        if best:
            updated = make_pair(pair.unit.key+":refined", best,
                                pair.envelope_area/(1-pair.envelope_gain), analysis)
            if updated:
                group.insert(0, updated)
    search.stats["pair_seconds"] += perf_counter()-began
    seen = set()
    for absolute in modes:
        if not deadline.useful:
            break
        plan, choices = select_patterns(problem, analysis.groups, threshold=search.settings.threshold,
                                        absolute_savings=absolute)
        signature = sorted((pair.unit.key, count) for pair, count in choices)
        if not choices or tuple(signature) in seen:
            continue
        seen.add(tuple(signature))
        search.known_pairs.update((pair.unit.key, (pair, count)) for pair, count in choices)
        rectangle_stage(search, deadline, plan, "absolute-savings" if absolute else "angle-refinement")


def sheet_pairs(search, deadline, retries=0):
    """Allow copies of the same piece from different sets to share a box."""
    began, before = perf_counter(), search.best.complete_sets
    window = deadline.before_validation()
    target = before + 1
    best_layout = None
    winning = {}
    while target <= search.problem.area_bound and window.useful:
        seen = set()
        for absolute in (False, True):
            plan, choices = select_patterns(search.problem, search.run.analysis.groups,
                                            threshold=search.settings.threshold, sets=target,
                                            absolute_savings=absolute)
            signature = tuple(sorted((pair.unit.key, n) for pair, n in choices))
            if not choices or signature in seen:
                continue
            seen.add(signature)
            # Quantities already cover the target, including leftover singletons.
            layout, detail = rect_search(search.problem, plan, search.settings, window,
                                         search.stats, 0, max_copies=1, retries=retries)
            if layout is not None:
                search.known_pairs.update((p.unit.key, (p, n / target)) for p, n in choices)
                best_layout = layout
                winning = dict(detail, absolute_savings=absolute)
                target += 1
                break
        else:
            # An even target can use identical-copy pairs with no odd leftovers.
            if target % 2 and target > 1:
                target += 1
                continue
            break
    search.stats["nesting_seconds"] += perf_counter()-began
    candidate = search.evaluate(best_layout, deadline) if best_layout else None
    search.submit(candidate)
    search.record("sheet-pairing", before, began, candidate, search.best, **winning)


def compact_trial(search, plan, cutoff, deadline, seed=None):
    """Pack large units first and expose the gaps inside pairs to the fillers. `seed` drives the
    kernel's random strip starts (default: the search seed)."""
    problem = search.problem
    pitch = max(1.25, problem.width / 1200)
    prepared = prepare(problem, pitch, deadline, plan)
    if not prepared:
        return None, {}
    poses, batches, sizes, profiles, padded, raw = prepared
    batches.sort(key=lambda b: -b[0].unit.area)
    large = sum(b[0].unit.area >= cutoff for b in batches)
    # Compression is quadratic in the number of large units. Bound the
    # contact cache as well, including both directed profiles per pair.
    contact_bytes = len(poses) * (2 * len(raw) + len(poses)) * raw.strides[0]
    if contact_bytes > 128 * 1024**2 or sum(b[0].quantity for b in batches[:large]) > 4096:
        return None, {}
    jobs = np.array([(begin, end, batch.quantity) for batch, begin, end in batches], np.int32)
    buffers = trial_buffer(jobs, 1)
    if buffers is None:
        return None, {}
    jobs, output = buffers

    # A single span for a rigid pair would block the space between its members.
    first = padded.copy()
    second = np.full_like(padded, (np.inf, -np.inf))
    for (_, pose), (start, size) in zip(poses, profiles):
        if not deadline.useful:
            return None, {}
        if len(pose.shapes) == 2:
            rows = slice(start, start + size + 2)
            first[rows] = shape_strips(pose.shapes[0], size, pitch, SEARCH_GAP)
            second[rows] = shape_strips(pose.shapes[1], size, pitch, SEARCH_GAP)

    stats = np.zeros((1, 3), dtype=np.int32)
    written = kernels().compact(problem.length, problem.width, pitch, SEARCH_GAP,
                                sizes, len(poses), profiles, padded, raw, jobs, large,
                                output, 12, search.settings.seed if seed is None else seed,
                                deadline.remaining,
                                first, second, len(jobs)-large, stats)
    attempts, fills, moves = map(int, stats[0])
    search.stats["packing_attempts"] += attempts + fills
    detail = dict(strip_attempts=attempts, fill_attempts=fills, winning_strip_moves=moves)
    return materialize(poses, output) if written == len(output) else None, detail


# Seed step between gap-filling rounds (a prime, so rounds never repeat a seed).
RESEED_STEP = 7919


def compact_sheet(search):
    """Try one more set, varying which piece types are left for the gaps. When no variant fits,
    start another round with a new kernel seed until the deadline (unless compact_reseed is off):
    on held-out files this added sets on 9 of 160 and never lost one. A round in which no attempt
    reached the kernel ends the search, since the seed is all that changes between rounds."""
    problem = search.problem
    largest = max(piece.features.area for piece in problem.pieces)
    round_ = 0
    while search.useful:
        before = search.best.complete_sets
        target = before + 1
        seed = search.settings.seed + RESEED_STEP * round_
        seen = set()
        seeded = False
        for fraction in (0.12, 0.04, 0.25, 0.0):
            if not search.useful:
                return
            cutoff = largest * fraction
            small = frozenset(p.id for p in problem.pieces if p.features.area < cutoff)
            if small in seen:
                continue
            seen.add(small)
            began = perf_counter()
            groups = [g for g in search.run.analysis.groups
                      if all(m.piece.id not in small for m in g[0].unit.members)]
            plan, choices = select_patterns(problem, groups, threshold=search.settings.threshold, sets=target)
            layout, detail = compact_trial(search, plan, cutoff, search.deadline.before_validation(),
                                           seed)
            search.stats["nesting_seconds"] += perf_counter() - began
            seeded = seeded or "strip_attempts" in detail
            candidate = search.evaluate(layout) if layout else None
            improved = search.submit(candidate)
            search.record("contour-compression", before, began, candidate, search.best,
                          target=target, filler_fraction=fraction, seed=seed, **detail)
            if improved:
                search.known_pairs.update((p.unit.key, (p, n / target)) for p, n in choices)
                break
        else:
            if not (search.settings.compact_reseed and seeded):
                return
            round_ += 1


def enhanced(search, strategy):
    if strategy == "hybrid-compact":
        enhanced(search, "hybrid-plus")
        if search.useful:
            compact_sheet(search)
        return
    if not search.useful:
        return
    rectangle_stage(search, search.deadline.slice(0.2 if strategy != "greedy-plus" else 1.0))
    search.run.initial_score = search.best.complete_sets
    bank, plan = {}, None
    if strategy in ("pairing-plus", "hybrid-plus") and search.settings.use_pairing and search.useful:
        plan = pair_stage(search, bank, search.deadline.slice(0.2 if strategy=="hybrid-plus" else 1))
        if search.run.analysis.groups and search.useful:
            sheet_pairs(search, search.deadline.slice(0.15 if strategy == "hybrid-plus" else 1))
    if strategy == "hybrid-plus" and plan and search.settings.refine_angles:
        refine_pairs(search, search.deadline.slice(0.3))
    if strategy in ("contour", "hybrid-plus"):
        trials = [("area", 0.0, 2), ("area", 0.5, 3), ("bbox", 0.25, 3)]
        if strategy == "hybrid-plus":
            trials.extend([("maxside", 0.0, 1.25), ("width", 0.0, 2), ("area", 0.7, 1.25),
                           ("bbox", 0, 1.25), ("perimeter", 0.25, 2)])
        for order, weight, step in trials:
            if not search.useful:
                break
            pitch = max(step, search.problem.width/1200)
            contour_stage(search, search.deadline, pitch, order, weight, bank)
        if plan is not None and search.useful:
            contour_stage(search, search.deadline, max(2, search.problem.width/1200),
                          "area", 0, bank, plan)
    if strategy == "hybrid-plus" and search.run.analysis.groups and search.useful:
        sheet_pairs(search, search.deadline, retries=64)
