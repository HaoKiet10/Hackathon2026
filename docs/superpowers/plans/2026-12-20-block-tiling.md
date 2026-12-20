# Block Tiling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `tiling` solver that packs 1-set and 2-set blocks densely, tiles the sheet with the best
mix of them, then grows the layout with the existing add-one-set loop.

**Architecture:** Pure knapsack functions decide how many sets a mix of block pitches gives and
which block length adds the next set. Each block is its own `Layout` + `Search`, shrunk by the
existing `overlap.compress` toward the knapsack's target. The assembled sheet is checked exactly,
then handed to `hybrid.grow` (the add-one-set loop, moved out of `hybrid.solve`).

**Tech Stack:** Python 3, numpy, numba (existing kernels), shapely, pytest.

**Spec:** `docs/superpowers/specs/2026-12-20-block-tiling-design.md`

## Global Constraints

- Sheet L = 6000 mm, W = 1500 mm, gap g = 1 mm; output must pass `nesting.checker.check`.
- Hard limit 2 minutes per test; benchmarks run at 100 s (`--time-limit 100`).
- Block sizes: k = 1 and k = 2 only (`KS = (1, 2)`); 3-set blocks are out.
- The 2-set block starts from two copies of the 1-set block.
- Starting values: block phase up to 60% of the time limit (`BLOCK_FRAC = 0.6`), 10 s per
  compression slice (`SLICE = 10.0`). Tune on `quick` or `train` only, never on `val`.
- `hybrid.solve` keeps its behaviour so v4 stays comparable.
- Work on branch `feature/block-tiling`, created from `feature/hybrid-solver`.
- Run everything with `.venv/Scripts/python`.

## Review Focus

1. A piece that fits the sheet in no rotation: `tiling.solve` returns a valid result (the
   baseline's) instead of crashing. Test: Task 4 `test_nothing_fits_returns_valid`.
2. Circles in a set: blocks copy circle pieces correctly and the output is valid. Test: Task 4
   `test_circles_tile_validly`.
3. Running over the time limit (anything past 2 min scores WA = L·W). Test: Task 4
   `test_respects_time_limit`.
4. Sharp corners facing each other across a block seam (mitre inflation reaches up to 1.02 mm past
   the outline): the assembled sheet must still pass the exact checker. Test: Task 3
   `test_assembled_blocks_pass_exact_check`.
5. Tiling doing worse than the baseline: the result is never below the baseline. Test: Task 4
   `test_tiling_never_worse_than_baseline`.

---

### Task 1: Knapsack and targets

**Files:**
- Create: `nesting/tiling.py` (module docstring + the three functions below + constants)
- Test: `tests/test_tiling.py`

**Interfaces:**
- Produces:
  - `SEAM_SLACK = 0.5` (mm). Blocks with pitches p_k fit when Σ m_k·p_k ≤ L + SEAM_SLACK. Why
    (put it in the docstring): `assemble` (Task 3) puts the first block's inflated min x at
    −HALF + EDGE_INSET, and every block's inflated max x is at least HALF − EDGE_INSET past its
    outline length, so the last outline ends by Σ m_k·p_k − 2·HALF + 2·EDGE_INSET ≤ Σ m_k·p_k − 1.0.
    Any slack up to 1.0 is safe; 0.5 leaves margin.
  - `KS = (1, 2)`, `BLOCK_FRAC = 0.6`, `SLICE = 10.0`
  - `sets_for(pitches: dict[int, float], L: float, slack: float = SEAM_SLACK) -> tuple[int, dict[int, int]]`:
    maximise Σ k·m_k subject to Σ m_k·pitches[k] ≤ L + slack, m_k ≥ 0 integers. Returns
    (sets, counts) with a count for every key of `pitches`. Ties: prefer more blocks of the
    largest k (fewer seams). Enumerate counts of every block except the smallest k; fill the rest
    with the smallest.
  - `target_pitch(pitches: dict[int, float], k: int, L: float, slack: float = SEAM_SLACK) -> float`:
    with n = sets_for(...)[0], the largest pitch for block k (others unchanged) that gives n + 1
    sets: max over m ≥ 1 of (L + slack − R(n + 1 − k·m)) / m, where R(s) is the least total pitch
    of the other blocks that gives at least s sets (R(s ≤ 0) = 0; R = inf when s > 0 and there
    are no other blocks). Returns 0.0 if no m gives a positive value.
  - `pick_block(pitches: dict[int, float], L: float, slack: float = SEAM_SLACK) -> int`: the k with
    the largest target_pitch(k) / pitches[k] (the smallest relative shrink).

- [ ] **Step 1: Write the failing tests** (hand-checked values from the throwaway test's lengths)

```python
from nesting.tiling import pick_block, sets_for, target_pitch

def test_sets_for_mixes_blocks():
    assert sets_for({1: 307.0, 2: 562.0}, 6000) == (21, {1: 1, 2: 10})

def test_sets_for_prefers_bigger_blocks_on_ties():
    assert sets_for({1: 194.0, 2: 366.0}, 6000) == (32, {1: 0, 2: 16})
    assert sets_for({1: 563.0, 2: 1183.0}, 6000) == (10, {1: 0, 2: 5})

def test_sets_for_single_block():
    assert sets_for({1: 307.0}, 6000) == (19, {1: 19})

def test_target_pitch():
    p = {1: 307.0, 2: 562.0}
    assert target_pitch(p, 2, 6000) == pytest.approx(6000.5 / 11)
    assert target_pitch(p, 1, 6000) == pytest.approx(6000.5 / 22)
    assert target_pitch({1: 307.0}, 1, 6000) == pytest.approx(6000.5 / 20)

def test_target_pitch_reaches_next_set():
    p = {1: 307.0, 2: 562.0}
    for k in (1, 2):
        assert sets_for({**p, k: target_pitch(p, k, 6000)}, 6000)[0] == 22

def test_pick_block_prefers_smaller_shrink():
    assert pick_block({1: 307.0, 2: 562.0}, 6000) == 2
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/Scripts/python -m pytest -q tests/test_tiling.py`
Expected: FAIL, `ImportError` (no `nesting.tiling`)

- [ ] **Step 3: Implement the constants and the three functions in `nesting/tiling.py`**

- [ ] **Step 4: Run the tests**

Run: `.venv/Scripts/python -m pytest -q tests/test_tiling.py`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add nesting/tiling.py tests/test_tiling.py
git commit -m "Tiling: knapsack over block pitches and next-set targets"
```

---

### Task 2: Move the add-one-set loop into `hybrid.grow`

**Files:**
- Modify: `nesting/hybrid.py`

**Interfaces:**
- Produces: `grow(problem: Problem, shapes: list[Shape], lay: Layout, best: dict, best_n: int, feasible, deadline: float, seed: int = 0, log=None, t0: float | None = None) -> tuple[dict, int]`.
  `feasible` is a `Layout.copy_state()` holding `best_n` sets, or `None` to start the first attempt
  from a greedy strip of `best_n + 1` sets. Runs the existing `while n <= bound ...` loop
  unchanged (attempts, jittered restarts, exact check) and returns the best checked solution and
  its n. `lay` must have capacity for `per_set * (bound + 2) + 8` pieces. `t0` is only for log times.
- `solve` keeps its signature and does: baseline, `build_shapes`, `Layout(...)`, then
  `return grow(problem, shapes, lay, best, best_n, None, deadline, seed, log, t0)[0]`.

- [ ] **Step 1: Run the existing hybrid tests as the baseline**

Run: `.venv/Scripts/python -m pytest -q tests/test_hybrid.py`
Expected: 2 passed

- [ ] **Step 2: Extract `grow` as specified; `solve` calls it**

- [ ] **Step 3: Run the hybrid tests again**

Run: `.venv/Scripts/python -m pytest -q tests/test_hybrid.py`
Expected: 2 passed

- [ ] **Step 4: Commit**

```bash
git add nesting/hybrid.py
git commit -m "Hybrid: move the add-one-set loop into grow()"
```

---

### Task 3: Blocks and assembly

**Files:**
- Modify: `nesting/tiling.py`
- Test: `tests/test_tiling.py`

**Interfaces:**
- Consumes: `sets_for` (Task 1); `Layout`, `Search`, `compress`, `greedy_fill`, `hybrid.set_sequence` (existing).
- Produces:
  - `class Block` with attributes `k: int`, `ok: bool`, `lay: Layout`, `S: Search`:
    - `Block(problem: Problem, shapes: list[Shape], k: int, deadline: float, seed: int = 0)`:
      a Layout with capacity `per_set * k + 8` and `lay.L = 3 * problem.L`, greedy-fills
      `set_sequence(shapes, k)`; `ok` is False if any piece was left out. Builds `S = Search(lay, seed)`.
    - `Block.from_copies(block: Block, copies: int, seed: int = 0) -> Block`: a block of
      `block.k * copies` sets made of `copies` translated copies of `block`'s pieces, copy j shifted
      by `j * block.pitch` in x (so inflated pieces stay disjoint and the new pitch is
      `copies * block.pitch`).
    - `x_extent -> tuple[float, float]` (property): min and max x over the inflated polygons
      (`lay.bbs[:count]`).
    - `pitch -> float` (property): `x_extent[1] - x_extent[0] + 1e-3`.
    - `length -> float` (property): `lay.length_used()`.
    - `shrink_to(pitch_target: float, deadline: float) -> bool`: runs
      `compress(S, max(1.0, pitch_target - (pitch - length)), deadline)`; True if `pitch <= pitch_target`
      afterwards. The layout always stays at its shortest feasible state.
  - `assemble(problem: Problem, shapes: list[Shape], blocks: dict[int, Block], counts: dict[int, int], capacity: int) -> Layout`:
    lays out `counts[k]` copies of each block, larger k first. The first block is shifted so its
    inflated min x is `-HALF + EDGE_INSET` (`shapes.HALF`, `layout.EDGE_INSET`; inflation is at
    least HALF everywhere, so its outlines stay at x ≥ EDGE_INSET); each next block is shifted so
    its inflated min x is 1e-3 past the previous block's inflated max x. Raises `ValueError` if
    `length_used() > problem.L`. `lay.L = problem.L`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.skipif(not TRAIN.exists(), reason="dataset not cloned")
def test_block_packs_one_set_and_copies():
    p = load_problem(TRAIN / "set_000005.json")
    shapes = build_shapes(p)
    b1 = Block(p, shapes, 1, time.monotonic() + 10)
    assert b1.ok and b1.lay.count == sum(s.quantity for s in shapes)
    b1.shrink_to(0.0, time.monotonic() + 10)
    assert b1.S.exact_ok()
    b2 = Block.from_copies(b1, 2)
    assert b2.k == 2 and b2.lay.count == 2 * b1.lay.count
    assert b2.pitch == pytest.approx(2 * b1.pitch, abs=1e-6)

@pytest.mark.skipif(not TRAIN.exists(), reason="dataset not cloned")
def test_assembled_blocks_pass_exact_check():
    p = load_problem(TRAIN / "set_000005.json")   # then repeat for set_000640.json (sharper pieces)
    shapes = build_shapes(p)
    b1 = Block(p, shapes, 1, time.monotonic() + 10)
    b1.shrink_to(0.0, time.monotonic() + 10)
    blocks = {1: b1, 2: Block.from_copies(b1, 2)}
    n, counts = sets_for({k: b.pitch for k, b in blocks.items()}, p.L)
    lay = assemble(p, shapes, blocks, counts, capacity=sum(s.quantity for s in shapes) * (n + 2) + 8)
    rep = check(p, lay.to_solution())
    assert rep.valid, rep.errors[:5]
    assert rep.n == n and lay.length_used() <= p.L
```

Parametrise `test_assembled_blocks_pass_exact_check` over `set_000005.json` and `set_000640.json`.

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/Scripts/python -m pytest -q tests/test_tiling.py`
Expected: FAIL, `ImportError` on `Block` / `assemble`

- [ ] **Step 3: Implement `Block` and `assemble` in `nesting/tiling.py`**

- [ ] **Step 4: Run the tests**

Run: `.venv/Scripts/python -m pytest -q tests/test_tiling.py`
Expected: all passed

- [ ] **Step 5: Commit**

```bash
git add nesting/tiling.py tests/test_tiling.py
git commit -m "Tiling: blocks shrunk by compress, assembled along the sheet"
```

---

### Task 4: `tiling.solve` and its command line

**Files:**
- Modify: `nesting/tiling.py`
- Test: `tests/test_tiling.py`

**Interfaces:**
- Consumes: Tasks 1-3; `hybrid.grow` (Task 2); `baseline.solve`, `check`, `build_shapes`.
- Produces: `solve(problem: Problem, time_limit: float = 100.0, seed: int = 0, log=None) -> dict`
  (same contract as `hybrid.solve`, so `scripts/evaluate.py --solver tiling` works) and
  `main(argv=None) -> int` with the same arguments as `hybrid.main`
  (`python -m nesting.tiling <input> <output> --time-limit 100`).

The block phase (the part the signatures don't fix):

```
deadline = t0 + time_limit;  block_deadline = t0 + BLOCK_FRAC * time_limit
best, best_n = baseline (as in hybrid.solve);  shapes = build_shapes(problem)
cap = per_set * (problem.area_upper_bound + 2) + 8;  feasible = None;  lay = None
b1 = Block(problem, shapes, 1, block_deadline, seed)
if b1.ok:
    b1.shrink_to(target_pitch({1: b1.pitch}, 1, L), min(block_deadline, now + SLICE))
    blocks = {1: b1, 2: Block.from_copies(b1, 2, seed + 1)}
    failed = set()
    while now < block_deadline and failed != {1, 2}:
        pitches = {k: b.pitch for k, b in blocks.items()}
        k = pick_block(pitches, L) if not failed else the k not in failed
        if blocks[k].shrink_to(target_pitch(pitches, k, L), min(block_deadline, now + SLICE)):
            failed.clear()
            if k == 1 and 2 * b1.pitch < blocks[2].pitch:
                blocks[2] = Block.from_copies(b1, 2, seed + 1)
        else:
            failed.add(k)
    n_t, counts = sets_for(current pitches, L)
    lay = assemble(problem, shapes, blocks, counts, cap)   # skip the tiled result on ValueError
    if check(...) is valid, its n == n_t and n_t >= best_n:
        best, best_n, feasible = lay.to_solution(), n_t, lay.copy_state()
if feasible is None: lay = Layout(problem, shapes, cap)
best, _ = hybrid.grow(problem, shapes, lay, best, best_n, feasible, deadline, seed, log, t0)
return best
```

Log one line per slice when `log` is given: block k, pitch, target, ok, knapsack sets, time.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.skipif(not TRAIN.exists(), reason="dataset not cloned")
def test_tiling_never_worse_than_baseline():
    p = load_problem(TRAIN / "set_000000.json")
    rep = check(p, tiling.solve(p, time_limit=15))
    assert rep.valid, rep.errors[:5]
    assert rep.n >= check(p, baseline.solve(p)).n

def test_nothing_fits_returns_valid():
    p = problem_from_dict({"L": 6000, "W": 1500, "pieces": [
        {"id": "big", "quantity": 1, "vertices": [[0, 0], [1600, 0], [1600, 1600], [0, 1600]]}]})
    rep = check(p, tiling.solve(p, time_limit=5))
    assert rep.valid and rep.n == 0

def test_circles_tile_validly():
    p = problem_from_dict({"L": 6000, "W": 1500, "pieces": [
        {"id": "R1", "quantity": 2, "vertices": [[0, 0], [600, 0], [600, 800], [0, 800]]},
        {"id": "C1", "quantity": 1, "radius": 500}]})
    rep = check(p, tiling.solve(p, time_limit=10))
    assert rep.valid, rep.errors[:5]
    assert rep.n >= check(p, baseline.solve(p)).n

@pytest.mark.skipif(not TRAIN.exists(), reason="dataset not cloned")
def test_respects_time_limit():
    p = load_problem(TRAIN / "set_000005.json")
    tiling.solve(p, time_limit=3)            # warm-up: numba compile time is not the solver's
    t = time.perf_counter()
    tiling.solve(p, time_limit=15)
    assert time.perf_counter() - t < 15 + 3
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/Scripts/python -m pytest -q tests/test_tiling.py`
Expected: FAIL, `AttributeError: module 'nesting.tiling' has no attribute 'solve'`

- [ ] **Step 3: Implement `solve` and `main`**

- [ ] **Step 4: Run the whole suite**

Run: `.venv/Scripts/python -m pytest -q tests`
Expected: all passed

- [ ] **Step 5: Try it on one file**

Run: `.venv/Scripts/python -m nesting.tiling dataset/train/set_000841.json out/tiling_841.json --time-limit 100`
Expected: last line `n=... valid=True`; from the throwaway test, n ≥ 31 (v4: 30, test: 32).

- [ ] **Step 6: Commit**

```bash
git add nesting/tiling.py tests/test_tiling.py
git commit -m "Tiling solver: blocks, knapsack, assembly, then grow"
```

---

### Task 5: Benchmark and README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Quick split, both solvers, 30 s**

Run: `.venv/Scripts/python scripts/evaluate.py quick --solver tiling --time-limit 30 --workers 8`
and `.venv/Scripts/python scripts/evaluate.py quick --solver hybrid --time-limit 30 --workers 8 --out out/hybrid_quick_v4`
Expected: tiling total sets ≥ hybrid total, 8/8 valid. If not, adjust `BLOCK_FRAC` / `SLICE` here
(on `quick` only) and rerun; note the values tried in the commit message.

- [ ] **Step 2: Validation split, 100 s**

Run: `.venv/Scripts/python scripts/evaluate.py val --solver tiling --workers 8`
Expected: 32/32 valid, total sets > 550 (v4). Compare per file with
`out/hybrid_val_v4simp/results.csv`: set_000640 ≥ 10 and set_000948 ≥ 5 (the spec's anti-goal).

- [ ] **Step 3: Update `README.md`**

- Use section: add `.venv\Scripts\python -m nesting.tiling <input> <output> --time-limit 100`.
- Layout table: add `nesting/tiling.py`: "Block tiling: packs 1-set and 2-set blocks with the
  hybrid's greedy and compression, picks the block mix by a knapsack over block pitches, assembles
  the sheet, then grows it with `hybrid.grow`".
- Benchmark log: add a row "v5: block tiling (1- and 2-set blocks + knapsack, then grow)" with
  the totals from Step 2.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "README: tiling solver and its val benchmark"
```
