"""Shared search settings, layouts, and rectangle orientations."""

from collections import Counter
from dataclasses import dataclass, field
from time import perf_counter

from .geometry import fits, rotation_angles
from .patterns import Member


@dataclass(frozen=True)
class NestingSettings:
    rotation_step: float = 90.0
    threshold: float = 0.0
    time_limit: float = 120.0
    seed: int = 2026
    use_pairing: bool = True
    refine_angles: bool = True
    pair_copies: bool = True
    compact_reseed: bool = True


@dataclass(frozen=True)
class PlacedUnit:
    key: str
    members: tuple[Member, ...]
    bounds: tuple


@dataclass
class Layout:
    units: list[PlacedUnit] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)

    def complete_sets(self, problem):
        return min(self.counts[piece.id] // piece.quantity for piece in problem.pieces)


def oriented_plan(plan, settings, problem, deadline):
    step_angles = rotation_angles(settings.rotation_step)
    prepared = []
    for batch in plan:
        if perf_counter() >= deadline:
            return ()
        unit = batch.unit
        angles = (0.0,) if len(unit.members) == 1 and unit.members[0].piece.radius else tuple(
            dict.fromkeys(round(angle % 360, 8) for angle in
                          (*[unit.base_angle + offset for offset in (0, 90, 180, 270)],
                           *[unit.base_angle + offset for offset in step_angles], 0.0, 90.0)))
        orientations = []
        for angle in angles:
            if perf_counter() >= deadline:
                return ()
            orientation = unit.orient(angle)
            if fits((0, 0, orientation.width, orientation.height), problem.length, problem.width):
                orientations.append(orientation)
        if not orientations:
            return ()
        prepared.append((batch, orientations))
    return prepared
