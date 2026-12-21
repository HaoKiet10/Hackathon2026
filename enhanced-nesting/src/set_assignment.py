"""Retain precisely the pieces that contribute to complete garment sets."""

from collections import defaultdict
from dataclasses import dataclass

from .patterns import Member


@dataclass(frozen=True)
class Assigned:
    member: Member
    set_id: int
    unit_index: int


def assign_sets(problem, units):
    buckets = defaultdict(list)
    for unit_index, unit in enumerate(units):
        for member in unit.members:
            buckets[member.piece.id].append((member, unit_index))
    count = min(len(buckets[piece.id]) // piece.quantity for piece in problem.pieces)
    assigned = []
    for set_index in range(count):
        for piece in problem.pieces:
            start = set_index * piece.quantity
            for member, unit_index in buckets[piece.id][start:start + piece.quantity]:
                assigned.append(Assigned(member, set_index + 1, unit_index))
    return assigned
