"""Rigid nesting units and quantity-aware pair selection."""

from collections import Counter
from dataclasses import dataclass
from math import hypot

from .geometry import Transform, envelope
from .input_parser import PieceType


@dataclass(frozen=True)
class Member:
    piece: PieceType
    transform: Transform = Transform()


@dataclass(frozen=True)
class OrientedPattern:
    members: tuple[Member, ...]
    shapes: tuple
    boxes: tuple
    width: float
    height: float
    angle: float


@dataclass(frozen=True)
class Pattern:
    key: str
    members: tuple[Member, ...]
    base_angle: float = 0.0

    @property
    def area(self):
        return sum(member.piece.features.area for member in self.members)

    @property
    def consumption(self):
        return Counter(member.piece.id for member in self.members)

    def orient(self, angle):
        turn = Transform(angle)
        spun = [member.transform.then(turn) for member in self.members]
        bounds = envelope([member.piece.geometry(t).bounds for member, t in zip(self.members, spun)])
        shift = Transform(x=-bounds[0], y=-bounds[1])
        members = tuple(Member(member.piece, t.then(shift)) for member, t in zip(self.members, spun))
        shapes = tuple(member.piece.geometry(member.transform) for member in members)
        return OrientedPattern(members, shapes, tuple(shape.bounds for shape in shapes),
                               bounds[2] - bounds[0], bounds[3] - bounds[1], angle)


@dataclass(frozen=True)
class PairPattern:
    unit: Pattern
    compatibility_score: float
    envelope_width: float
    envelope_height: float
    density: float
    envelope_gain: float
    actual_geometry: tuple

    @property
    def envelope_area(self):
        return self.envelope_width * self.envelope_height

    def as_dict(self):
        return {
            "pattern_id": self.unit.key,
            "piece_type_a": self.unit.members[0].piece.id,
            "piece_type_b": self.unit.members[1].piece.id,
            "transforms_from_original": [
                {"angle_degrees": transform.angle, "translation": [transform.x, transform.y]}
                for member in self.unit.members
                for transform in [member.piece.original_transform(member.transform)]
            ],
            "compatibility_score": self.compatibility_score,
            "density": self.density,
            "envelope_gain": self.envelope_gain,
            "envelope_width": self.envelope_width,
            "envelope_height": self.envelope_height,
            "envelope_area": self.envelope_area,
        }


@dataclass
class PairAnalysis:
    groups: list
    feasible_types: int = 0
    evaluated_types: int = 0
    distance_checks: int = 0
    valid_contacts: int = 0
    seconds: float = 0.0

    @property
    def generated(self):
        return sum(map(len, self.groups))


@dataclass(frozen=True)
class Batch:
    unit: Pattern
    quantity: int


def singleton_plan(problem, remaining=None):
    return tuple(
        Batch(Pattern(f"single:{piece.id}", (Member(piece),), piece.preferred_angle), quantity)
        for piece in problem.pieces
        if (quantity := (piece.quantity if remaining is None else remaining[piece.id]))
    )


def select_patterns(problem, candidates, threshold=0.0, *, absolute_savings=False, sets=1):
    """Choose ranked pairs within the requested quotas, then fill with singletons."""
    options = [next((p for p in group if p.compatibility_score >= threshold), None)
               for group in candidates]
    options = [pair for pair in options if pair is not None]

    def priority(pair):
        if absolute_savings:
            return -pair.envelope_area * pair.envelope_gain / (1 - pair.envelope_gain)
        return -pair.compatibility_score, -pair.envelope_gain

    options.sort(key=priority)
    remaining = Counter({piece.id: sets * piece.quantity for piece in problem.pieces})
    batches, selected = [], []
    for pattern in options:
        usage = pattern.unit.consumption
        count = min(remaining[piece_id] // demand for piece_id, demand in usage.items())
        if count:
            batches.append(Batch(pattern.unit, count))
            selected.append((pattern, count))
            remaining.subtract({piece_id: count * demand for piece_id, demand in usage.items()})
    return tuple(batches) + singleton_plan(problem, remaining), tuple(selected)


def order_key(batch, orientation, ordering):
    if ordering == "pairs-first":
        return len(batch.unit.members) == 1, -batch.unit.area
    if ordering == "area":
        return -batch.unit.area
    if ordering == "bbox":
        return -orientation.width * orientation.height
    if ordering == "perimeter":
        return -sum(member.piece.features.perimeter for member in batch.unit.members)
    if ordering == "hull":
        return -sum(member.piece.features.convex_hull_area for member in batch.unit.members)
    if ordering == "concavity":
        return -max(member.piece.features.concavity for member in batch.unit.members)
    if ordering == "maxside":
        return -max(orientation.width, orientation.height)
    if ordering == "width":
        return -min(orientation.width, orientation.height)
    return -hypot(orientation.width, orientation.height)
