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
# solve one input with the crystal solver (the first run compiles the numba kernels, ~1 min)
.venv\Scripts\python -m nesting.crystal dataset\train\set_000000.json out\set_000000.json --time-limit 100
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
| `nesting/crystal.py` | Crystal solver: one set packed into a periodic cell (full sheet height, period `a` along the length, pieces collide with their images at +-a, +-2a, ...), the period shrunk by overlap minimisation, the cell tiled along the sheet at the best phase, the ends filled greedily / by compression; baseline floor |
| `nesting/shapes.py` | Preprocessing: pieces centred, inflated by half the gap plus a 0.01 mm margin (mitre offset), collinear vertices dropped, outlines simplified outward only (the result always contains the input), candidate angles from the minimum-area rectangle |
| `nesting/kernel.py` | numba kernels: exact shift intervals between polygon edges, penetration depth along an axis (with containment), first free shift (bottom-left placement), weighted overlap and the move search |
| `nesting/layout.py` | Layout state (placed polygons, bboxes, angles, positions) and conversion to the output format |
| `nesting/greedy.py` | Bottom-left fill with real polygons: for each angle and height, slide in from the left until free, then settle down/left |
| `nesting/overlap.py` | Guided local search: moves overlapping pieces to sampled positions with the least weighted overlap, raises the weights of pairs that keep overlapping; `compress` shrinks the strip step by step |
| `nesting/svg.py` | SVG drawing of a layout, sets coloured, invalid sets red |
| `scripts/evaluate.py` | Batch run + check over a split or a folder, in parallel |
| `scripts/make_splits.py` | Picks the fixed train / val / quick split (lists in `validation/`) |

## Crystal solver

The sheet is only 1500 mm high and pieces are up to ~550 mm long, so the unit cell is a cylinder:
one set in a strip of the full sheet height with period `a` along the length (lattice vectors
(a, 0) and "infinity" in y; the real walls at y = 0 and y = W). Overlap minimisation on that cell
(the `overlap.py` search, with every piece also colliding with the images of all pieces at
x + s*a) reaches 78-83% density in 90 s, where the whole-sheet strip compression of the hybrid
solver reaches ~73%. Copies of the cell are laid at x0 + s*a (x0 chosen to keep the most complete
sets; pieces of one set may come from different copies); the ends lose about one piece length.
The pieces for one more set are then dropped into the ends, only when the cell density leaves room
for it; otherwise the time goes on shrinking the cell.

What was tried and dropped (numbers on single files, 60-100 s):
- k = 2, 3, 4, 6 sets per cell: always less dense than k = 1 in the same time (e.g. set_000617:
  k=1 81.5%, k=2 78.8%, k=4 79.3%, k=6 77.6%). Pieces turn by 180 degrees inside the search, so
  "two copies, one rotated" is covered by k = 2.
- Several starts per cell (`--starts 3`: other seeds and jittered piece orders, each shrunk for
  part of the time, the best tiling one continued): 575 sets on `val` vs 577-580 for one start.
  Rerunning one start changes about 10 files by one set either way; even the best result per file
  over three full runs is only 582, so splitting the time between starts cannot gain much.
- Plateau escape (`NESTING_CRYSTAL_KICK_STALL`): after some seconds without a smaller cell,
  stretch the best cell by 1-4%, move 15-40% of its pieces to random free spots, resolve and shrink
  again. Measured on the cell alone (8 files, 85 s, paired seeds): -0.17% density over 42 runs
  for a kick after 8 s (better in 19), -0.02 to -0.07% for the other settings. Off.
- 2D torus cells (lattice (a, 0), (bx, by), no walls; `--height`): denser (set_000005 88%, set_000617
  85% with bx = a/2), but cutting rows at the long edges loses 3-5 sets; after border fill they
  still trail the cylinder (set_000005 20 vs 21, 617 28 vs 29, 145 14 vs 17, 386 19 vs 20).

On `val` (below, v2 run) it never does worse than hybrid v4: 22 files +1 or +2 sets, 10 equal. The gain
per file is largest for small sets that fit many times (set area < 0.3 m2: +1.4 sets per file,
8 files), then medium (0.3-0.5 m2: +0.8, 14 files); sets of >= 0.5 m2 (5-14 copies) gain +0.5 per
file, each set being 6-13% of the sheet. Relative to the set count the gain is similar (~5%) for
every size and for few or many pieces per set (<= 20 pieces: +0.9 per file; > 30: +0.7).

A kernel fix came with it: `penetration_axis` merged the contact intervals with an exact
comparison, so two near-identical thin pieces offset almost along their long edges could report
0.0015 mm overlap instead of 18 mm (endpoints differing by 1e-15). The cell search found that
blind spot and stacked pieces; the exact checker rejected the tiling. The merge now tolerates
gaps up to `TOUCH` (only ever widens the colliding range); `tests/test_kernel.py` has the case.

## Benchmark log (`val`, 32 files, 100 s each, 8 workers)

| Version | Total sets | Valid | Mean utilisation | Total WA (mm²) |
|---|---|---|---|---|
| baseline | 504 | 32/32 | 67.2% | 94,604,848 |
| hybrid v4 (`feature/hybrid-solver`) | 550 | 32/32 | 73.5% | 76,200,018 |
| crystal v1: one-set cylinder cell, tiled, ends filled | 569 | 32/32 | 76.8% | 66,968,046 |
| crystal v2: + kernel interval-merge fix, drop bad sets instead of falling back | 577 | 32/32 | 77.3% | 65,396,034 |
| v3 try: race of 3 starts (40% of the cell time), best one continued | 575 | 32/32 | 77.1% | 66,047,218 |
| v3 try: shrink step kept between compress calls (1 start) | 580 | 32/32 | 77.7% | 64,144,130 |
| crystal v3 (committed): the above + start period cleared of the inflated outlines | 573 | 32/32 | 77.1% | 65,865,921 |

Run-to-run noise is as large as these changes: the cell search diverges from tiny differences
(same seed, start period 0.2 mm apart: set_000617 81.7% vs 77.4% density, set_000413 78.6% vs
80.6%). The four crystal runs above from v2 on (577, 580, 573; 575 with the race) average
576; 13 files change by one or two sets between them. None of the v3 changes is measurably better
or worse; they are kept because the race is off by default and the other two are correct. v3
against hybrid v4: 22 files better, 10 equal, none worse; coverage from 65.5% (set_000948) to
81.6% (set_000511).

`quick` (8 files, 30 s): crystal v2 134 sets, 8/8 valid, 75.8% (hybrid v4 on the same files at 100 s: 130).

## Baseline results (1000 training files)

All 1000 valid; mean fabric utilisation 67.3% (min 52.4%, max 80.3%); on average 6.9 sets below
the area bound; 0.7 s mean, 16 s max per file. Checked against the organisers' demo checker on
set_000000: same n (26) and WA (2,475,863.92 mm²).
