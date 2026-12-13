# IT Hackathon 2026: fabric cutting layout

Solver and checker for the qualifying-round problem: place as many complete sets of pattern
pieces as possible on a 6000 x 1500 mm sheet, with free rotation (no flipping) and a 1 mm gap.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
git clone https://github.com/miqua2308/ITHackathon.git dataset
```

## Use

```powershell
# solve one input
.venv\Scripts\python -m nesting.baseline dataset\train\set_000000.json -o out\set_000000.json
# check it (same rules as the official checker)
.venv\Scripts\python -m nesting.checker dataset\train\set_000000.json out\set_000000.json
# draw it
.venv\Scripts\python -m nesting.svg dataset\train\set_000000.json out\set_000000.json -o out\set_000000.svg
# run + check every training file, write out\baseline\results.csv
.venv\Scripts\python scripts\evaluate.py dataset\train --solver baseline --out out\baseline
# tests
.venv\Scripts\python -m pytest -q tests
```

## Layout

| File | What it does |
|---|---|
| `nesting/geometry.py` | Loading inputs, areas, rotation, convex hull, minimum-area bounding rectangle |
| `nesting/checker.py` | Rigid-fit check (eps 1e-6), sheet containment, 1 mm gap between all pairs, complete sets; reports `n` (bad sets removed) and `n_strict` (0 on any error, as the organisers' demo does) |
| `nesting/baseline.py` | Baseline: each piece in its minimum-area bounding rectangle, rectangles grown by the gap and packed with MaxRects, largest feasible n by binary search |
| `nesting/maxrects.py` | MaxRects rectangle packer |
| `nesting/svg.py` | SVG drawing of a layout, sets coloured, invalid sets red |
| `scripts/evaluate.py` | Batch run + check over a folder, in parallel |

## Baseline results (1000 training files)

All 1000 valid; mean fabric utilisation 67.3% (min 52.4%, max 80.3%); on average 6.9 sets below
the area bound; 0.7 s mean, 16 s max per file. Checked against the organisers' demo checker on
set_000000: same n (26) and WA (2,475,863.92 mm²).
