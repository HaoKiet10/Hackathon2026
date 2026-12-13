"""Draw a layout as SVG (y axis flipped so it matches the problem's coordinates).

Usage:  python -m nesting.svg input.json output.json -o layout.svg
"""
from __future__ import annotations

import argparse
import colorsys
import json
import sys

from .checker import check
from .geometry import load_problem


def set_color(i: int) -> str:
    h = (i * 0.618033988749895) % 1.0
    r, g, b = colorsys.hls_to_rgb(h, 0.72, 0.55)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def render(problem, solution, scale: float = 0.25) -> str:
    rep = check(problem, solution)
    bad = set(rep.invalid_sets)
    L, W = problem.L, problem.W
    pad = 20
    w_px, h_px = L * scale + 2 * pad, W * scale + 2 * pad + 40
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_px:.0f}" height="{h_px:.0f}" '
           f'viewBox="0 0 {w_px:.0f} {h_px:.0f}" font-family="sans-serif">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<g transform="translate({pad},{pad + W * scale}) scale({scale},{-scale})">',
           f'<rect x="0" y="0" width="{L}" height="{W}" fill="#f4f1ea" stroke="#333" stroke-width="{1 / scale}"/>']
    for pl in solution.get("placements", []):
        sid = pl.get("set_id")
        fill = "#ff4d4d" if sid in bad else set_color(sid if isinstance(sid, int) else 0)
        stroke = f'stroke="#333" stroke-width="{0.5 / scale}"'
        if "center" in pl:
            pt = problem.by_id[pl["piece_id"]]
            cx, cy = pl["center"]
            out.append(f'<circle cx="{cx}" cy="{cy}" r="{pt.radius}" fill="{fill}" {stroke}/>')
        else:
            pts = " ".join(f"{x:.3f},{y:.3f}" for x, y in pl["vertices"])
            out.append(f'<polygon points="{pts}" fill="{fill}" {stroke}/>')
    out.append("</g>")
    status = "valid" if rep.valid else f"INVALID ({len(rep.errors)} errors)"
    out.append(f'<text x="{pad}" y="{h_px - 14:.0f}" font-size="16">n = {rep.n} sets · WA = {rep.waste_area:,.0f} mm² · '
               f'utilization = {rep.utilization:.2%} · {status}</text>')
    out.append("</svg>")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Render a layout as SVG")
    ap.add_argument("input")
    ap.add_argument("solution")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--scale", type=float, default=0.25, help="pixels per mm")
    args = ap.parse_args(argv)
    problem = load_problem(args.input)
    with open(args.solution, encoding="utf-8") as f:
        sol = json.load(f)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(render(problem, sol, args.scale))
    return 0


if __name__ == "__main__":
    sys.exit(main())
