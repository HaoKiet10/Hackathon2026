"""Validated solutions and the shared budget used by optimization strategies."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from time import perf_counter

from .exporter import encode_solution
from .geometry import envelope
from .nesting import Layout, PlacedUnit
from .patterns import PairAnalysis
from .set_assignment import assign_sets
from .validator import validate_solution


@dataclass(frozen=True)
class Deadline:
    end: float

    @property
    def remaining(self):
        return max(0.0, self.end - perf_counter())

    def slice(self, fraction):
        return Deadline(min(self.end, perf_counter() + self.remaining * fraction))

    def before_validation(self):
        return Deadline(self.end - min(0.35, self.remaining * 0.08))

    @property
    def useful(self):
        return self.remaining > 0.012


@dataclass(frozen=True)
class Solution:
    layout: Layout
    assignment: tuple
    payload: str
    validation: object
    waste_area: float
    utilization: float
    elapsed: float
    export_seconds: float
    validation_seconds: float
    placed_before_trimming: int

    @property
    def complete_sets(self):
        return self.validation.complete_sets

    @property
    def rank(self):
        return self.complete_sets, -self.waste_area, -self.elapsed

def evaluate(problem, layout, start):
    """Serialize complete sets and independently validate before any promotion."""
    began = perf_counter()
    assigned = tuple(assign_sets(problem, layout.units))
    payload = encode_solution(assigned)
    exported = perf_counter()
    report = validate_solution(problem, payload)
    finished = perf_counter()
    counts = sum(layout.counts.values())
    if len(assigned) != counts:
        retained = defaultdict(list)
        for entry in assigned:
            retained[entry.unit_index].append(entry.member)
        units = []
        for index, members in sorted(retained.items()):
            old = layout.units[index]
            if len(old.members) == len(members):
                units.append(old)
            else:
                member = members[0]
                units.append(PlacedUnit(f"single:{member.piece.id}", (member,),
                                        envelope([member.piece.geometry(member.transform).bounds])))
        layout = Layout(units, Counter(entry.member.piece.id for entry in assigned))
        # The visualization uses indices of the retained layout to outline groups.
        assigned = tuple(assign_sets(problem, layout.units))
    used_area = report.complete_sets * problem.set_area
    return Solution(layout, assigned, payload, report, problem.fabric_area - used_area,
                    used_area / problem.fabric_area, perf_counter() - start, exported - began,
                    finished - exported, counts)


def better(candidate, incumbent):
    return candidate.validation.valid and (incumbent is None or candidate.rank > incumbent.rank)


@dataclass
class StrategyRun:
    solution: Solution
    analysis: PairAnalysis = field(default_factory=lambda: PairAnalysis([]))
    selected: tuple = ()
    profile: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    snapshots: list = field(default_factory=list)
    initial_score: int = 0
    pairing_enabled: bool = False

    @property
    def layout(self):
        return self.solution.layout
