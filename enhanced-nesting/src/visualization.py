"""Write plain SVG for geometry and clearance debugging."""

import colorsys
from base64 import b64encode
from html import escape
import json
from pathlib import Path

from .geometry import Circle, envelope


def color(index):
    return "rgb({},{},{})".format(*(round(value * 255) for value in
                                   colorsys.hsv_to_rgb((index * 0.61803398875) % 1, 0.43, 0.85)))


def rect(bounds, **attrs):
    x0, y0, x1, y1 = bounds
    style = " ".join(f'{key.replace("_", "-")}="{value}"' for key, value in attrs.items())
    return f'<rect x="{x0}" y="{-y1}" width="{x1-x0}" height="{y1-y0}" {style}/>'


def draw(path, bounds, by_id, items, groups=(), invalid=(), boxes=False, title="Fabric layout", caption=""):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = bounds
    width, height = x1 - x0, y1 - y0
    scale = max(width, height) / 900
    margin, line, font = 8 * scale, 1.1 * scale, 9 * scale
    invalid = set(invalid)
    header = 23 * scale if caption else 0
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" '
        f'viewBox="{x0-margin} {-y1-margin-header} {width+2*margin} {height+2*margin+header}">',
        f"<title>{escape(title)}</title>",
        rect(bounds, fill="#fbfcff", stroke="#182331", stroke_width=line),
    ]
    if caption:
        svg.append(f'<text x="{x0}" y="{-y1 - 10*scale}" font-family="sans-serif" '
                   f'font-size="{11*scale}">{escape(caption)}</text>')
    labels = []
    for index, piece_id, shape in items:
        bad = index in invalid
        fill, stroke = ("#f98383", "#a01818") if bad else (by_id[piece_id], "#23344a")
        if isinstance(shape, Circle):
            x, y = shape.x, shape.y
            element = f'<circle cx="{x}" cy="{-y}" r="{shape.radius}"'
        else:
            points = " ".join(f"{x:.8f},{-y:.8f}" for x, y in shape.exterior.coords)
            element = f'<polygon points="{points}"'
            point = shape.representative_point()
            x, y = point.x, point.y
        svg.append(f'{element} fill="{fill}" stroke="{stroke}" stroke-width="{line}">'
                   f'<title>{escape(piece_id)} · placement {index + 1}</title></' +
                   ("circle>" if isinstance(shape, Circle) else "polygon>"))
        if boxes:
            svg.append(rect(shape.bounds, fill="none", stroke="#455a70", stroke_width=line / 2,
                            stroke_dasharray=f"{3*scale} {2*scale}"))
        size = min(font, (shape.bounds[2] - shape.bounds[0]) / max(2, len(piece_id) * 0.6),
                   (shape.bounds[3] - shape.bounds[1]) / 2)
        labels.append(f'<text x="{x}" y="{-y}" font-size="{size}" fill="#121c2a" '
                      f'text-anchor="middle" dominant-baseline="middle">{escape(piece_id)}</text>')
    for group_bounds in groups:
        svg.append(rect(group_bounds, fill="none", stroke="#7d3ea0", stroke_width=2 * line,
                        stroke_dasharray=f"{5*scale} {3*scale}"))
    svg.extend(labels)
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def draw_layout(path, problem, payload, report, assignment=(), boxes=False, title="Fabric layout", caption=""):
    palette = {piece.id: color(index) for index, piece in enumerate(problem.pieces)}
    items = [(index, payload["placements"][index]["piece_id"], shape)
             for index, shape in report.shapes.items()]
    group_shapes = {}
    for index, entry in enumerate(assignment):
        if index in report.shapes:
            group_shapes.setdefault(entry.unit_index, []).append(report.shapes[index])
    groups = [envelope([shape.bounds for shape in shapes])
              for shapes in group_shapes.values() if len(shapes) > 1]
    invalid = {index for issue in report.issues for index in issue.indices}
    draw(path, (0, 0, problem.length, problem.width), palette, items, groups, invalid, boxes, title, caption)


def metric_caption(sets, utilization, waste, runtime, count, valid):
    return (f"{sets} sets · {utilization:.2%} utilization · {waste:,.0f} mm² waste · "
            f"{runtime:.3f} s · {count} pieces · {'valid' if valid else 'invalid'}")


def draw_trace(directory, problem, result, boxes=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    trace = {"events": result.events}
    (directory / "trace.json").write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    for filename, stage, snapshot in result.snapshots:
        caption = f"{stage} · " + metric_caption(
            snapshot.complete_sets, snapshot.utilization, snapshot.waste_area, snapshot.elapsed,
            len(snapshot.assignment), snapshot.validation.valid)
        draw_layout(directory / filename, problem, json.loads(snapshot.payload), snapshot.validation,
                    snapshot.assignment, boxes, stage, caption)


def draw_comparison(path, dataset, layouts):
    """Create one portable SVG comparing actual exported layout images."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    card_width, card_height = 660, 310
    height = 56 + card_height * ((len(layouts) + 1) // 2)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
           f'viewBox="0 0 {card_width * 2} {height}" width="{2 * card_width}">',
           '<rect width="100%" height="100%" fill="#f2f5fa"/>',
           f'<text x="20" y="34" font-size="22" font-family="sans-serif">{escape(dataset)}</text>']
    for i, (name, image, caption) in enumerate(layouts):
        x, y = i % 2 * card_width + 16, i // 2 * card_height + 56
        asset = b64encode(Path(image).read_bytes()).decode("ascii")
        svg.extend((
            f'<rect x="{x}" y="{y}" width="{card_width-32}" height="{card_height-16}" rx="5" fill="#ffffff"/>',
            f'<text x="{x+12}" y="{y+25}" font-size="17" font-family="sans-serif">{escape(name)}</text>',
            f'<text x="{x+12}" y="{y+47}" font-size="12" font-family="sans-serif">{escape(caption)}</text>',
            f'<image x="{x+10}" y="{y+56}" width="{card_width-52}" height="{card_height-84}" '
            f'xlink:href="data:image/svg+xml;base64,{asset}"/>',
        ))
    path.write_text("\n".join((*svg, "</svg>")), encoding="utf-8")


def draw_pairs(directory, problem, analysis, count=6):
    palette = {piece.id: color(index) for index, piece in enumerate(problem.pieces)}
    ordered = sorted((group[0] for group in analysis.groups), key=lambda p: -p.compatibility_score)
    for index, pair in enumerate(ordered[:count], 1):
        bounds = (0, 0, pair.envelope_width, pair.envelope_height)
        items = [(i, member.piece.id, shape) for i, (member, shape) in
                 enumerate(zip(pair.unit.members, pair.actual_geometry))]
        draw(Path(directory) / f"pair_{index:02}.svg", bounds, palette, items, [bounds],
             title=f"Pair {index} · score {pair.compatibility_score:.4f} · density {pair.density:.4f}")
