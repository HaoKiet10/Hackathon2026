# Block tiling: design (short)

Date: 2026-12-20. Status: approved 2026-12-20.

## Why

The whole score comes down to packing density. On `val` the v4 layouts reach 75% density (grown
pieces, used length), while one more set needs 80% on average (77% to 87% per file). The full-sheet
search works on 136 to 936 pieces at once. A throwaway test with the same greedy and compression
code, packing only 1 or 2 sets into the shortest 1500 mm-wide block, reached 80% to 84%. Repeating
those blocks along the sheet gave 159 sets instead of 152 on 8 `val` files.

The sheet holds n identical copies of one set, so a dense small block repeated along the sheet is
a dense sheet.

## Goals

- A solver that packs small blocks densely, picks the best mix of blocks for the sheet, assembles
  them, then tries to add more sets with the existing add-one-set-and-compress loop.
- More total sets on `val` than v4 (550) at 100 s per file, 32/32 valid.

## Non-goals

- Periodic blocks whose edges interlock (approach B, next step if this works).
- A new inner optimiser (approach C).
- Running several processes inside one solve.

## Anti-goals

- Any invalid layout: the exact checker stays the last gate, and the baseline stays the floor.
- Losing sets on files where tiling does not divide the sheet well (set_000640, set_000948): there
  the result must be at least what v4 gets.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (picked)** | Block tiling + knapsack, then polish | Reuses greedy and compression; blocks have straight cuts between them |
| B | Periodic blocks (x wraps every p mm) | Blocks interlock, no cut loss; needs kernel changes; builds on A |
| C | Gradient-based overlap removal (Imamichi et al. 2009) | Continuous rotation, faster inner loop; biggest rewrite, least certain |

A was picked because the throwaway test already showed the gain with code that exists.

## How it works

1. **Blocks.** Two blocks: one set (k = 1) and two sets (k = 2). Each is its own layout on a
   1500 mm strip, packed by the existing greedy and shrunk by the existing `compress`.
   The two-set block starts from two copies of the one-set block placed 1 mm apart, so it is never
   longer than two one-set blocks. Three-set blocks were never the best choice in the test and are
   left out.
2. **Knapsack.** With block lengths l1 and l2 (gap g = 1 mm), the sheet holds
   n(l1, l2) = max over m2 of 2*m2 + floor((L + g - m2*(l2 + g)) / (l1 + g)) sets.
3. **Targets from the knapsack.** For each block, compute the longest length that would give
   n + 1 sets with the other block unchanged. Compress the block whose target needs the smaller
   relative shrink, in time slices, and switch blocks after a failed slice. The compression always
   aims at a length that adds a set, never at "as short as possible".
4. **Assembly.** Copy the chosen blocks' pieces along the sheet, each block shifted by its offset,
   blocks 1 mm apart (safe by construction). Run the exact checker.
5. **Polish.** Hand the assembled layout to the existing loop (one more set into the holes and past
   the end, then compress to 6000 mm) for the rest of the time.
6. **Floor.** Keep the best layout that passed the exact checker, starting from the baseline.

## Where it goes

- New `nesting/tiling.py`: the knapsack and targets (plain functions), the block packing, the
  assembly, and `solve(problem, time_limit)`, so `scripts/evaluate.py --solver tiling` runs it.
- `nesting/hybrid.py`: the add-one-set loop moves into a function both solvers call, starting from
  a given feasible layout. `hybrid.solve` keeps its behaviour, so v4 stays comparable.

## Testing

- Unit tests for the knapsack and the targets (small hand-checked cases).
- Assembled layouts pass the exact checker.
- The tiling solver is never worse than the baseline (set_000000, short time limit, like the
  existing hybrid tests).
- Benchmark on `quick` while tuning, then `val` at 100 s; add a row to the README benchmark log.
  Expected from the throwaway test: set_000005 reaches 21 sets (v4: 20), set_000841 reaches 32
  (v4: 30).

## Left to the builder

- Time split: how long the block phase may run before polishing (start at 60 s of 100 s, stop
  early once neither block reaches its next target), tuned on `train` or `quick`, never on `val`.
- The time slice for each compression (start at 10 s).
