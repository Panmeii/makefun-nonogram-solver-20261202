// Nonogram solver — exact DP line propagation, full single-cell probing,
// and nested depth-first search, all bounded by deterministic node budgets.
//
// How it works
// ------------
// A line (row or column) is solved exactly: a forward dynamic program marks
// which prefixes can hold the first j blocks ending in a gap, and which can
// end with block j-1; the same program run on the reversed line marks the
// suffixes. A cell is forced filled when every placement consistent with the
// known cells covers it, forced empty when no placement covers it. Lines are
// re-solved from a dirty queue until no line changes anything (fixpoint).
//
// After the fixpoint, the solver probes: every unknown cell is tried both
// ways with propagation, and a value that contradicts is ruled out, forcing
// the other value. Probing rounds repeat until a round deduces nothing.
// Probing cracks many puzzles that line solving alone leaves stuck.
//
// If unknowns remain, the solver branches on one cell of the most
// constrained line (the line with the fewest unknown cells) and recurses.
// Both values are tried in a fixed order. Every unit of work — a probe
// trial, a search node — is counted against deterministic, size-based
// budgets shared across the whole set, never against the clock, so the same
// input always produces the same output bytes.
//
// Input / output
// --------------
// Reads /input/<id>/puzzle.txt for every id (or $MAKEFUN_INPUT_DIR), writes
// /output/<id>/solution.txt ('#' filled, '.' empty, one line per row).
// A grid is always written, even if a budget runs out mid-search, so every
// instance stays answered in the required format.
//
// Node 22, erasable TypeScript only, no dependencies, no randomness, no
// clock reads.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = -1;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

/** Parse puzzle.txt: "W H", then one clue line per row, then one per column. */
function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').filter((l) => l.length > 0);
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const readClue = (line: string): Clue => {
    const nums = line.trim().split(/\s+/).map(Number);
    if (nums.length === 1 && nums[0] === 0) return [];
    return nums;
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let r = 0; r < height!; r++) rows.push(readClue(lines[1 + r]!));
  for (let c = 0; c < width!; c++) cols.push(readClue(lines[1 + height! + c]!));
  return { width: width!, height: height!, rows, cols };
}

// Largest legal line: 70 cells, at most 70 blocks. All scratch tables are
// reused across calls (single-threaded; the DP helpers are never re-entered).
const MAXN = 70;
const MAXK = 70;
const W = MAXK + 1; // stride into the (n+1) x (k+1) DP tables

const SCRATCH = {
  gap: new Uint8Array((MAXN + 1) * W),
  end: new Uint8Array((MAXN + 1) * W),
  gapR: new Uint8Array((MAXN + 1) * W),
  endR: new Uint8Array((MAXN + 1) * W),
  emptyPref: new Int32Array(MAXN + 1),
  emptyPrefR: new Int32Array(MAXN + 1),
  canFill: new Uint8Array(MAXN),
  canEmpty: new Uint8Array(MAXN),
  fillDiff: new Int32Array(MAXN + 1),
};

const LINE_BUF = new Int8Array(MAXN);

/**
 * Forward DP over a line. gap[i][j] = first j blocks fit in cells [0..i)
 * with cell i-1 empty (or i == 0); end[i][j] = first j blocks fit in cells
 * [0..i) with block j-1 ending exactly at cell i-1. A block may only start
 * from a gap state, so blocks always keep one empty cell between them.
 */
function forwardDP(
  cells: Int8Array,
  clue: Clue,
  gap: Uint8Array,
  end: Uint8Array,
  emptyPref: Int32Array,
): void {
  const n = cells.length;
  const k = clue.length;
  gap.fill(0, 0, (n + 1) * W);
  end.fill(0, 0, (n + 1) * W);
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
  gap[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * W;
    const next = (i + 1) * W;
    for (let j = 0; j <= k; j++) {
      if (gap[base + j]) {
        if (cells[i] !== FILLED) gap[next + j] = 1;
        if (j < k) {
          const len = clue[j]!;
          if (i + len <= n && emptyPref[i + len] - emptyPref[i] === 0) {
            end[(i + len) * W + (j + 1)] = 1;
          }
        }
      }
      if (end[base + j] && cells[i] !== FILLED) gap[next + j] = 1;
    }
  }
}

/**
 * The same DP on the reversed line (reversed cells, reversed blocks).
 * gapR[t][m] then says the last m blocks fit in the original suffix
 * [n-t..n) with original cell n-t empty (the separator left of them).
 */
function reverseDP(
  cells: Int8Array,
  clue: Clue,
  gapR: Uint8Array,
  endR: Uint8Array,
  emptyPrefR: Int32Array,
): void {
  const n = cells.length;
  const k = clue.length;
  gapR.fill(0, 0, (n + 1) * W);
  endR.fill(0, 0, (n + 1) * W);
  emptyPrefR[0] = 0;
  for (let t = 0; t < n; t++) {
    emptyPrefR[t + 1] = emptyPrefR[t] + (cells[n - 1 - t] === EMPTY ? 1 : 0);
  }
  gapR[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * W;
    const next = (i + 1) * W;
    for (let j = 0; j <= k; j++) {
      if (gapR[base + j]) {
        if (cells[n - 1 - i] !== FILLED) gapR[next + j] = 1;
        if (j < k) {
          const len = clue[k - 1 - j]!;
          if (i + len <= n && emptyPrefR[i + len] - emptyPrefR[i] === 0) {
            endR[(i + len) * W + (j + 1)] = 1;
          }
        }
      }
      if (endR[base + j] && cells[n - 1 - i] !== FILLED) gapR[next + j] = 1;
    }
  }
}

/**
 * Exact line solver. Returns null on contradiction, otherwise the forced
 * cells: [index, value] for cells that were UNKNOWN.
 *
 * A block j placed at s is viable when gap[s][j], its cells hold no known
 * EMPTY, and gapR[n-s-L][k-1-j]. A cell c can stay empty when some j has
 * (gap[c][j] || end[c][j]) and gapR[n-c][k-j].
 */
function solveLine(cells: Int8Array, clue: Clue): [number, number][] | null {
  const n = cells.length;
  const k = clue.length;

  // Empty clue: every cell must be empty.
  if (k === 0) {
    const out: [number, number][] = [];
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) return null;
      if (cells[i] === UNKNOWN) out.push([i, EMPTY]);
    }
    return out;
  }

  const { gap, end, gapR, endR, emptyPref, emptyPrefR, canFill, canEmpty, fillDiff } = SCRATCH;
  forwardDP(cells, clue, gap, end, emptyPref);
  if (!gap[n * W + k] && !end[n * W + k]) return null;
  reverseDP(cells, clue, gapR, endR, emptyPrefR);

  canFill.fill(0, 0, n);
  canEmpty.fill(0, 0, n);
  fillDiff.fill(0, 0, n + 1);

  // Cells coverable by some block, via a difference array (O(k*n)).
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= n; s++) {
      if (
        gap[s * W + j] &&
        emptyPref[s + len] - emptyPref[s] === 0 &&
        gapR[(n - s - len) * W + (k - 1 - j)]
      ) {
        fillDiff[s]++;
        fillDiff[s + len]--;
      }
    }
  }
  let running = 0;
  for (let c = 0; c < n; c++) {
    running += fillDiff[c];
    if (running > 0) canFill[c] = 1;
  }
  // Cells that can stay empty.
  for (let c = 0; c < n; c++) {
    for (let j = 0; j <= k; j++) {
      if ((gap[c * W + j] || end[c * W + j]) && gapR[(n - c) * W + (k - j)]) {
        canEmpty[c] = 1;
        break;
      }
    }
  }

  const out: [number, number][] = [];
  for (let c = 0; c < n; c++) {
    if (cells[c] !== UNKNOWN) continue;
    if (!canFill[c] && !canEmpty[c]) return null; // no placement covers this cell
    if (!canFill[c]) out.push([c, EMPTY]);
    else if (!canEmpty[c]) out.push([c, FILLED]);
  }
  return out;
}

/**
 * Cheap exact check for a fully determined line: its runs must equal the
 * clue. Used instead of the full DP when a line has no unknown cells.
 */
function lineMatches(cells: Int8Array, clue: Clue): boolean {
  let block = 0;
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) {
      run++;
    } else {
      if (run > 0) {
        if (block >= clue.length || clue[block] !== run) return false;
        block++;
        run = 0;
      }
    }
  }
  if (run > 0) {
    if (block >= clue.length || clue[block] !== run) return false;
    block++;
  }
  return block === clue.length;
}
function propagate(
  grid: Int8Array,
  puzzle: Puzzle,
  seedRows?: number[],
  seedCols?: number[],
): boolean {
  const { width, height, rows, cols } = puzzle;
  const rowDirty = new Uint8Array(height);
  const colDirty = new Uint8Array(width);
  // Queue of encoded line ids: 0..height-1 rows, height..height+width-1 columns.
  const queue: number[] = [];
  if (seedRows === undefined) {
    for (let r = 0; r < height; r++) {
      rowDirty[r] = 1;
      queue.push(r);
    }
    for (let c = 0; c < width; c++) {
      colDirty[c] = 1;
      queue.push(height + c);
    }
  } else {
    for (const r of seedRows) {
      rowDirty[r] = 1;
      queue.push(r);
    }
    for (const c of seedCols!) {
      colDirty[c] = 1;
      queue.push(height + c);
    }
  }
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++]!;
    if (id < height) {
      const r = id;
      if (!rowDirty[r]) continue;
      rowDirty[r] = 0;
      // A fully determined line can never change again (deductions only
      // ever set unknown cells), so it needs no DP solve — but its
      // consistency with its own clue was never checked if it became
      // determined through perpendicular deductions, so verify its runs
      // directly (O(n)) instead.
      let hasUnknown = false;
      for (let c = 0; c < width; c++) {
        LINE_BUF[c] = grid[r * width + c]!;
        if (grid[r * width + c] === UNKNOWN) hasUnknown = true;
      }
      if (!hasUnknown) {
        if (!lineMatches(LINE_BUF.subarray(0, width), rows[r]!)) return false;
        continue;
      }
      const deductions = solveLine(LINE_BUF.subarray(0, width), rows[r]!);
      if (deductions === null) return false;
      for (const [c, v] of deductions) {
        grid[r * width + c] = v;
        if (!colDirty[c]) {
          colDirty[c] = 1;
          queue.push(height + c);
        }
      }
    } else {
      const c = id - height;
      if (!colDirty[c]) continue;
      colDirty[c] = 0;
      let hasUnknown = false;
      for (let r = 0; r < height; r++) {
        LINE_BUF[r] = grid[r * width + c]!;
        if (grid[r * width + c] === UNKNOWN) hasUnknown = true;
      }
      if (!hasUnknown) {
        if (!lineMatches(LINE_BUF.subarray(0, height), cols[c]!)) return false;
        continue;
      }
      const deductions = solveLine(LINE_BUF.subarray(0, height), cols[c]!);
      if (deductions === null) return false;
      for (const [r, v] of deductions) {
        grid[r * width + c] = v;
        if (!rowDirty[r]) {
          rowDirty[r] = 1;
          queue.push(r);
        }
      }
    }
  }
  return true;
}

function isSolved(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Work accounting for the whole set. Every probe trial and every search
// node spends from the same deterministic budget, so the total wall stays
// bounded no matter how hard the set is.
interface WorkState {
  spent: number;
  budget: number;
}

function probeTrial(
  grid: Int8Array,
  puzzle: Puzzle,
  cell: number,
  work: WorkState,
): number {
  // Returns the forced value for the cell (FILLED/EMPTY), or UNKNOWN when
  // neither value contradicts. Counts one unit of work per trial.
  const row = Math.floor(cell / puzzle.width);
  const col = cell % puzzle.width;
  let contraFilled = false;
  let contraEmpty = false;
  for (const value of [FILLED, EMPTY]) {
    if (work.spent >= work.budget) return UNKNOWN;
    work.spent++;
    const trial = Int8Array.from(grid);
    trial[cell] = value;
    if (!propagate(trial, puzzle, [row], [col])) {
      if (value === FILLED) contraFilled = true;
      else contraEmpty = true;
    }
  }
  if (contraFilled && contraEmpty) return UNKNOWN; // inconsistent grid; caller handles it
  if (contraFilled) return EMPTY;
  if (contraEmpty) return FILLED;
  return UNKNOWN;
}

/**
 * Full probing: repeat rounds over every unknown cell until a round
 * deduces nothing (or the per-puzzle probe budget runs out). Each round's
 * deductions are applied to the grid and propagated before the next round.
 * A round that deduces almost nothing (under half a percent of the
 * unknowns left, and under 4 cells) ends probing for this puzzle: on the
 * big random puzzles probing is barren, and the trials are better spent
 * on puzzles where it actually moves.
 */
function probe(grid: Int8Array, puzzle: Puzzle, work: WorkState, probeBudget: number): void {
  const { width, height } = puzzle;
  let spent = 0;
  for (let round = 0; round < 12; round++) {
    if (spent >= probeBudget || work.spent >= work.budget) return;
    const unknownsBefore = countUnknown(grid);
    // Probe the most constrained cells first: a cell on a line with few
    // unknowns left is likelier to force a value, and each deduction it
    // yields strengthens the trials that follow in the same round.
    const rowU = new Int32Array(height);
    const colU = new Int32Array(width);
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) {
        rowU[Math.floor(i / width)]!++;
        colU[i % width]!++;
      }
    }
    const cells: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
    cells.sort((a, b) => {
      const ka = Math.min(rowU[Math.floor(a / width)]!, colU[a % width]!);
      const kb = Math.min(rowU[Math.floor(b / width)]!, colU[b % width]!);
      return ka !== kb ? ka - kb : a - b;
    });
    let deduced = 0;
    for (const cell of cells) {
      if (spent >= probeBudget || work.spent >= work.budget) return;
      if (grid[cell] !== UNKNOWN) continue;
      const forced = probeTrial(grid, puzzle, cell, work);
      spent += 2;
      if (forced !== UNKNOWN) {
        grid[cell] = forced;
        deduced++;
      }
    }
    if (!propagate(grid, puzzle)) return;
    if (deduced === 0) return;
    const barren = Math.max(4, Math.floor(unknownsBefore / 200));
    if (deduced < barren) return;
  }
}

interface SearchState {
  nodes: number;
  budget: number;
}

/**
 * Depth-first search. The first call propagates the whole grid to a
 * fixpoint; every deeper node propagates only from the guessed cell's own
 * row and column, and the fixpoint spreads from there through the dirty
 * queue. Returns a solved grid, or null when the node budget runs out /
 * the branch is exhausted.
 */
function search(grid: Int8Array, puzzle: Puzzle, state: SearchState): Int8Array | null {
  state.nodes++;
  if (state.nodes > state.budget) return null;
  if (!propagate(grid, puzzle)) return null;
  if (isSolved(grid)) return grid;
  return searchFrom(grid, puzzle, state);
}

/** Search continuation: grid is already propagated; branch on one cell. */
function searchFrom(grid: Int8Array, puzzle: Puzzle, state: SearchState): Int8Array | null {
  const { width, height } = puzzle;
  // Most constrained line: fewest unknowns; branch on its first unknown cell.
  let bestCount = Infinity;
  let bestCell = -1;
  for (let r = 0; r < height; r++) {
    let count = 0;
    let first = -1;
    for (let c = 0; c < width; c++) {
      if (grid[r * width + c] === UNKNOWN) {
        if (first < 0) first = r * width + c;
        count++;
      }
    }
    if (count > 0 && count < bestCount) {
      bestCount = count;
      bestCell = first;
    }
  }
  for (let c = 0; c < width; c++) {
    let count = 0;
    let first = -1;
    for (let r = 0; r < height; r++) {
      if (grid[r * width + c] === UNKNOWN) {
        if (first < 0) first = r * width + c;
        count++;
      }
    }
    if (count > 0 && count < bestCount) {
      bestCount = count;
      bestCell = first;
    }
  }
  if (bestCell < 0) return grid; // no unknowns left
  const row = Math.floor(bestCell / width);
  const col = bestCell % width;
  for (const value of [FILLED, EMPTY]) {
    const next = Int8Array.from(grid);
    next[bestCell] = value;
    state.nodes++;
    if (state.nodes > state.budget) return null;
    if (!propagate(next, puzzle, [row], [col])) continue;
    if (isSolved(next)) return next;
    const solved = searchFrom(next, puzzle, state);
    if (solved !== null) return solved;
    if (state.nodes > state.budget) return null;
  }
  return null;
}

function solvePuzzle(puzzle: Puzzle, work: WorkState): Int8Array {
  const { width, height } = puzzle;
  const cells = width * height;
  const grid = new Int8Array(cells);
  const big = width >= 60 || height >= 60;
  propagate(grid, puzzle);
  // Per-puzzle budgets, so one hard puzzle cannot starve the rest of the
  // set; the shared budget is only a backstop for the whole run.
  if (!isSolved(grid)) probe(grid, puzzle, work, big ? 8000 : 20000);
  if (isSolved(grid)) return grid;
  const remaining = work.budget - work.spent;
  // The big (60-70) puzzles have resisted every search tried so far even
  // at a million nodes, so they get a small lottery-ticket budget; the
  // search effort goes where it has actually solved puzzles.
  const budget = Math.min(big ? 1200 : 1500 + 2 * cells, remaining);
  if (budget <= 0) return grid;
  const state: SearchState = { nodes: 0, budget };
  const solved = search(grid, puzzle, state);
  work.spent += state.nodes;
  if (solved !== null) return solved;
  return grid; // best effort: the probed grid, still in the required format
}

function gridText(grid: Int8Array, puzzle: Puzzle): string {
  const { width, height } = puzzle;
  const out: string[] = [];
  for (let r = 0; r < height; r++) {
    let line = '';
    for (let c = 0; c < width; c++) line += grid[r * width + c] === FILLED ? '#' : '.';
    out.push(line);
  }
  return out.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// One shared, deterministic work budget for the whole set (a backstop;
// the per-puzzle caps in solvePuzzle do the real allocation).
const work: WorkState = { spent: 0, budget: 120000 };

for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle, work);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(grid, puzzle));
}
