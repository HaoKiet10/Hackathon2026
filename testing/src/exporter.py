"""Write the competition schema with fixed numeric precision."""

import json
from pathlib import Path


def encode_solution(assigned):
    def point(xy):
        return f"[{xy[0]:.10f}, {xy[1]:.10f}]"

    rows = []
    for entry in assigned:
        piece, transform = entry.member.piece, entry.member.transform
        piece_id = json.dumps(piece.id, ensure_ascii=True)
        if piece.radius is None:
            coordinates = ", ".join(map(point, transform.apply(piece.local_vertices)))
            shape = f'"vertices": [{coordinates}]'
        else:
            shape = f'"center": {point((transform.x, transform.y))}'
        rows.append(f'    {{"set_id": {entry.set_id}, "piece_id": {piece_id}, {shape}}}')
    if not rows:
        return '{"placements": []}\n'
    return '{\n  "placements": [\n' + ",\n".join(rows) + '\n  ]\n}\n'


def write_solution(path, assigned):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = encode_solution(assigned)
    path.write_text(serialized, encoding="utf-8")
    return serialized
