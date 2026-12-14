"""Hybrid strategy orchestration over the shared validated solution."""

from collections import Counter
from time import perf_counter

from .contour import enhanced
from .nesting import Layout
from .optimization import Deadline, StrategyRun, better, evaluate

ENHANCED = ("greedy-plus", "pairing-plus", "contour", "hybrid-plus", "hybrid-compact")


class Search:
    def __init__(self, problem, settings, deadline, start, capture):
        self.problem = problem
        self.settings = settings
        self.deadline = deadline
        self.start = start
        self.capture = capture
        self.stats = Counter(dict.fromkeys((
            "packing_attempts", "pair_seconds", "nesting_seconds",
            "candidate_validations", "candidate_validation_seconds",
        ), 0))
        self.run = StrategyRun(evaluate(problem, Layout(), start), profile=self.stats)
        self.known_pairs = {}

    @property
    def best(self):
        return self.run.solution

    @property
    def useful(self):
        return self.deadline.useful and self.best.complete_sets < self.problem.area_bound

    def evaluate(self, layout, deadline=None):
        if layout is self.best.layout:
            return self.best
        limit = self.deadline if deadline is None else deadline
        if not limit.useful:
            return None
        result = evaluate(self.problem, layout, self.start)
        self.stats["candidate_validations"] += 1
        self.stats["candidate_validation_seconds"] += result.validation_seconds
        return result if self.deadline.remaining > 0 else None

    def submit(self, candidate):
        if candidate is not None and better(candidate, self.best):
            self.run.solution = candidate
            return True
        return False

    def record(self, name, before, began, candidate=None, snapshot=None, **details):
        event = {
            "name": name, "before_sets": before,
            "candidate_sets": None if candidate is None else candidate.complete_sets,
            "candidate_valid": None if candidate is None else candidate.validation.valid,
            "best_sets": self.best.complete_sets, "improvement": self.best.complete_sets - before,
            "elapsed_seconds": perf_counter() - self.start,
            "stage_seconds": perf_counter() - began, **details,
        }
        if self.capture and snapshot is not None:
            event["snapshot"] = f"{len(self.run.events) + 1:03d}.svg"
            self.run.snapshots.append((event["snapshot"], name, snapshot))
        self.run.events.append(event)

    def finish(self):
        counts = Counter(unit.key for unit in self.best.layout.units if len(unit.members) > 1)
        self.run.selected = tuple((self.known_pairs[key][0], count / self.best.complete_sets)
                                  for key, count in counts.items() if key in self.known_pairs)
        return self.run


def run_strategy(problem, strategy, settings, deadline=None, *, capture=False):
    if strategy not in ENHANCED:
        raise ValueError(f"unknown strategy {strategy!r}")
    start = perf_counter()
    if deadline is None:
        deadline = start + settings.time_limit - min(6.0, settings.time_limit * 0.05)
    search = Search(problem, settings, Deadline(deadline), start, capture)
    enhanced(search, strategy)
    return search.finish()
