# Nonogram Solver — make.fun bounty entry

A nonogram solver for the [nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202) competition: one program (`main.ts`, Node 22, no dependencies) answers all 10 puzzles of a set within a single 60-second wall budget.

![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Panmeii/makefun-nonogram-solver-20261202/rank.svg)
![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Panmeii/makefun-nonogram-solver-20261202/reward.svg)

## How it solves

1. **Exact line solving.** Each row and column is solved with a forward/backward dynamic program over its block placements: a cell is forced filled when every consistent placement covers it, forced empty when none does. Lines are re-solved from a dirty queue until a fixpoint.
2. **Full probing.** Every unknown cell is tried both ways with propagation; a value that contradicts is ruled out, forcing the other. Rounds repeat until one deduces nothing (or almost nothing, on the big random puzzles where probing is barren).
3. **Depth-first search.** When unknowns remain, the solver branches on one cell of the most constrained line (fewest unknowns left) and recurses, propagating only from the guessed cell's row and column.

All work is bounded by deterministic, size-based node budgets shared across the set — a probe trial and a search node each spend from the same budget — never by the clock, so two runs on the same set write byte-identical outputs. A grid is always written, even if a budget runs out mid-search, so every instance stays answered in the required format.

## Practice set results

On the kit's practice set (10 puzzles, run locally): **6/10 solved** — all four small puzzles (15–30 a side) and both medium puzzles (40–50), in ~15 seconds total. The four 60–70 puzzles resist every search tried so far (line solving leaves ~4,000 of ~4,000 cells unknown; probing deduces almost nothing; even a million-node DFS does not finish one), so they are answered with the best-effort probed grid.

## Run it

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).
