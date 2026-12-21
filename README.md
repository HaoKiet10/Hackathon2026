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
# solve one input with the hybrid solver (the first run compiles the numba kernels, ~1 min)
.venv\Scripts\python -m nesting.hybrid dataset\train\set_000000.json out\set_000000.json --time-limit 100
# or with block tiling (packs 1- and 2-set blocks, repeats them along the sheet, then grows)
.venv\Scripts\python -m nesting.tiling dataset\train\set_000000.json out\set_000000.json --time-limit 100
# or with the fast baseline
.venv\Scripts\python -m nesting.baseline dataset\train\set_000000.json -o out\set_000000.json
# check it (same rules as the official checker)
.venv\Scripts\python -m nesting.checker dataset\train\set_000000.json out\set_000000.json
# draw it
.venv\Scripts\python -m nesting.svg dataset\train\set_000000.json out\set_000000.json -o out\set_000000.svg
# run + check the validation split (see below), write out\baseline_val\results.csv
.venv\Scripts\python scripts\evaluate.py val --solver baseline
# or any folder of inputs
.venv\Scripts\python scripts\evaluate.py dataset\train --solver baseline --out out\baseline
# tests
.venv\Scripts\python -m pytest -q tests
```

## Train / validation split

The 1000 organiser files are split once and kept fixed (`validation/*.txt`, made by
`scripts/make_splits.py`). Validation: the files are sorted by baseline utilisation (how hard they
are) and cut into 32 bins; one file is drawn from each with a fixed seed, and the hardest file
(set_000948) is always in. Tune parameters and fit anything learned on `train` only; compare
solver versions on `val`, always with the same time limit.

| Split | Files | Use |
|---|---|---|
| `train` | 968 | Tuning, learning |
| `val` | 32, hardest first; mean baseline utilisation 67.2% (all 1000: 67.3%) | Compare versions, 100 s each (~7 min on 8 workers) |
| `quick` | 8, every 4th `val` file | Quick check after small edits, 30 s each |
| `tune` | 32 `train` files, picked like `val` (own seed) | Tuning solver settings at the real time limit, 100 s each |

```powershell
.venv\Scripts\python scripts\evaluate.py quick --solver <module> --time-limit 30 --workers 8
.venv\Scripts\python scripts\evaluate.py val --solver <module> --workers 8
```

The summary prints total sets over the split; higher is better (ties: lower total WA).
Baseline on `val`: 32/32 valid, see `out\baseline_val\results.csv` after a run.

## Layout

| File | What it does |
|---|---|
| `nesting/geometry.py` | Loading inputs, areas, rotation, convex hull, minimum-area bounding rectangle |
| `nesting/checker.py` | Rigid-fit check (eps 1e-6), sheet containment, 1 mm gap between all pairs, complete sets; reports `n` (bad sets removed) and `n_strict` (0 on any error, as the organisers' demo does) |
| `nesting/baseline.py` | Baseline: each piece in its minimum-area bounding rectangle, rectangles grown by the gap and packed with MaxRects, largest feasible n by binary search |
| `nesting/maxrects.py` | MaxRects rectangle packer |
| `nesting/hybrid.py` | Main solver: baseline floor, then greedy strip packing of one more set and overlap-minimising compression down to the sheet length; repeats while it succeeds, returns the best layout that passed the exact check |
| `nesting/tiling.py` | Block tiling: packs 1-set and 2-set blocks with the hybrid's greedy and compression, picks the block mix by a knapsack over block pitches, assembles the sheet, then grows it with `hybrid.grow` |
| `nesting/shapes.py` | Preprocessing: pieces centred, inflated by half the gap plus a 0.01 mm margin (mitre offset), collinear vertices dropped, outlines simplified outward only (adds at most 0.1% area, the result always contains the input), candidate angles from the minimum-area rectangle |
| `nesting/kernel.py` | numba kernels: exact shift intervals between polygon edges, penetration depth along an axis (with containment), first free shift (bottom-left placement), weighted overlap and the move search |
| `nesting/layout.py` | Layout state (placed polygons, bboxes, angles, positions) and conversion to the output format |
| `nesting/greedy.py` | Bottom-left fill with real polygons: for each angle and height, slide in from the left until free, then settle down/left |
| `nesting/overlap.py` | Guided local search: moves overlapping pieces to sampled positions with the least weighted overlap, raises the weights of pairs that keep overlapping; `compress` shrinks the strip step by step |
| `nesting/svg.py` | SVG drawing of a layout, sets coloured, invalid sets red |
| `scripts/evaluate.py` | Batch run + check over a split or a folder, in parallel |
| `scripts/make_splits.py` | Picks the fixed train / val / quick split (lists in `validation/`) |

## Benchmark log (`val`, 32 files, 100 s each, 8 workers)

| Version | Total sets | Valid | Mean utilisation | Total WA (mm²) |
|---|---|---|---|---|
| baseline | 504 | 32/32 | 67.2% | 94,604,848 |
| hybrid v1 (strip compression, right-end clamp) | 539 | 32/32 | 72.1% | 80,255,859 |
| v2: random-slice shrink only | 542 | 32/32 | 72.4% | 79,468,608 |
| v2: alternate clamp / random slice after each failure | 543 | 32/32 | 72.7% | 78,773,752 |
| v3: keep failed attempts (best-overlap restart + shake) + small rotations | 547 | 32/32 | 73.1% | 77,460,351 |
| v4: outward-only outline simplification (40.7 → 18 vertices, +0.07% area) | 550 | 32/32 | 73.5% | 76,200,018 |
| v4 + restart after 20 s without 0.3% progress (off by default) | 549 | 32/32 | 73.3% | 76,891,714 |
| v4 + kernel interval-merge fix (stacked identical pieces no longer read as 0.005 mm overlap) | 551 | 32/32 | 73.6% | 75,976,462 |
| v5: block tiling (`nesting.tiling`: 1- and 2-set blocks + knapsack, then grow); vs the row above: 9 files up, 2 down | 558 | 32/32 | 74.4% | 73,817,685 |
| **v5.1: tiling tuned on `tune` (patience 3, block phase 80% of the time); vs v4 + kernel fix: 15 files up, 1 down** | **567** | 32/32 | 76.1% | 68,717,833 |

Tuning of the block phase on `tune` (32 `train` files, 100 s, total sets; repeat runs where noise mattered):

| Setting | Sets |
|---|---|
| v5 defaults: patience 1 (a block stops after one failed slice), 60% of the time | 568, 569 |
| patience 3, 60% | 574, 576 |
| **patience 3, 80% (v5.1)** | **576, 576** |
| patience 3, 90% | 576 |
| patience 6, 60% | 572 |
| patience 3, 5 s slices | 570 |
| 2-set block also packed from scratch (keep the shorter) | 567 |
| same + patience 3 | 571 |

## Baseline results (1000 training files)

All 1000 valid; mean fabric utilisation 67.3% (min 52.4%, max 80.3%); on average 6.9 sets below
the area bound; 0.7 s mean, 16 s max per file. Checked against the organisers' demo checker on
set_000000: same n (26) and WA (2,475,863.92 mm²).
