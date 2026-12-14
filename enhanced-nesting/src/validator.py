"""Independently check the exact competition JSON presented for scoring."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json

import numpy as np
from shapely import STRtree, Polygon, box

from .geometry import EPS, GAP, Circle, distance, fit_rigid, fits
from .input_parser import coordinate_array


@dataclass(frozen=True)
class Issue:
    message: str
    indices: tuple[int, ...] = ()


@dataclass
class Validation:
    issues: list[Issue] = field(default_factory=list)
    shapes: dict = field(default_factory=dict)
    complete_sets: int = 0

    @property
    def valid(self):
        return not self.issues

    @property
    def errors(self):
        return [issue.message for issue in self.issues]


def validate_solution(problem, payload):
    report = Validation()
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except (ValueError, UnicodeError) as exc:
            report.issues.append(Issue(f"invalid JSON: {exc}"))
            return report
    if not isinstance(payload, dict) or not isinstance(payload.get("placements"), list):
        report.issues.append(Issue("solution must contain a placements array"))
        return report

    sets = defaultdict(Counter)
    set_indices = defaultdict(list)
    duplicates = {}
    placements = payload["placements"]
    for index, row in enumerate(placements):
        label = f"placement {index + 1}"
        if not isinstance(row, dict):
            report.issues.append(Issue(f"{label}: expected an object", (index,)))
            continue
        set_id, piece_id = row.get("set_id"), row.get("piece_id")
        if type(set_id) is not int:
            report.issues.append(Issue(f"{label}: set_id must be an integer", (index,)))
        else:
            sets[set_id]
            set_indices[set_id].append(index)
        if not isinstance(piece_id, str) or piece_id not in problem.by_id:
            report.issues.append(Issue(f"{label}: unknown piece ID {piece_id!r}", (index,)))
            continue
        piece = problem.by_id[piece_id]
        if type(set_id) is int:
            sets[set_id][piece_id] += 1
        label += f" ({piece_id!r}, set {set_id!r})"
        try:
            if piece.radius is not None:
                if "vertices" in row:
                    raise ValueError("circle requires a center and no vertices")
                values = coordinate_array(row.get("center"), (2,))
                shape = Circle(*map(float, values), piece.radius)
            else:
                if "center" in row:
                    raise ValueError("polygon requires vertices and no center")
                values = coordinate_array(row.get("vertices"), piece.vertices.shape)
                fitted, residual = fit_rigid(piece.local_vertices, values)
                if not np.isfinite(residual) or residual > EPS:
                    raise ValueError(f"not a rigid rotation and translation in original vertex order "
                                     f"(maximum fitted vertex error {residual:.9g} mm, limit {EPS:g})")
                shape = Polygon(fitted)
        except (ValueError, OverflowError) as exc:
            report.issues.append(Issue(f"{label}: {exc}", (index,)))
            continue
        key = piece_id, tuple(values.flat)
        if (previous := duplicates.get(key)) is not None:
            report.issues.append(Issue(f"{label}: duplicate geometry of placement {previous + 1}",
                                       (previous, index)))
        else:
            duplicates[key] = index
        report.shapes[index] = shape
        if not fits(shape.bounds, problem.length, problem.width):
            report.issues.append(Issue(f"{label}: outside fabric, bounds {shape.bounds}", (index,)))

    for set_id, counts in sorted(sets.items()):
        for piece in problem.pieces:
            quantity = counts[piece.id]
            if quantity != piece.quantity:
                report.issues.append(Issue(f"set {set_id}: piece {piece.id!r} has quantity {quantity}, "
                                           f"expected {piece.quantity}", tuple(set_indices[set_id])))

    indices = list(report.shapes)
    bounds = np.asarray([shape.bounds for shape in report.shapes.values()])
    if len(bounds):
        envelopes = box(*bounds.T)
        expanded = box(*(bounds + np.array([-GAP, -GAP, GAP, GAP])).T)
        cross = STRtree(envelopes).query(expanded)
        pairs = sorted((a, b) for a, b in cross.T if a < b)
        for a, b in pairs:
            i, j = indices[a], indices[b]
            separation = distance(report.shapes[i], report.shapes[j])
            if separation < GAP - EPS:
                first, second = placements[i], placements[j]
                report.issues.append(Issue(
                    f"placements {i + 1} ({first['piece_id']!r}, set {first.get('set_id')!r}) and "
                    f"{j + 1} ({second['piece_id']!r}, set {second.get('set_id')!r}): "
                    f"gap {separation:.9g} mm, expected at least {GAP:g} mm", (i, j)))

    # An invalid submission receives zero sets in the benchmark.
    if report.valid:
        report.complete_sets = len(sets)
    return report
