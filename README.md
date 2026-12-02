# Nonogram Solver

[![make.fun](https://make.fun/badge.svg)](https://make.fun/competitions/nonogram-solver-01-run-20261202)
[![bounty](https://make.fun/badge-bounty.svg)](https://make.fun/competitions/nonogram-solver-01-run-20261202)

A deterministic nonogram solver for the make.fun bounty
[nonogram-solver-01-run-20261202](https://make.fun/competitions/nonogram-solver-01-run-20261202).
One run answers all 10 puzzles of a set in well under the 60 second wall.

## Approach

A single self-contained `main.ts` (plain JavaScript in a `.ts` file, runs under
Node 22, no installs, no network):

- Exact line solving with forward/backward dynamic programming over block
  placements: forced cells are the intersection of all consistent placements,
  and the DP also counts placements and gives per-cell fill marginals.
- Dirty-flag propagation to a fixed point, with a seeded variant so probe
  trials and search children only re-solve the lines they touch.
- Probing on small puzzles: try each unknown cell both ways, fix the value
  when one side contradicts and fix agreements when both sides agree.
- Iterative depth-first search, branching on the line with the fewest
  consistent placements (whole-line placements when there are at most 128,
  else the line's most balanced unknown cell), placements tried in
  marginal-likelihood order and cell values in marginal order.
- Budgets are counted in work units only, never the wall clock, so two runs
  produce byte-identical output. Every puzzle always gets a valid-format
  grid, solved or best partial.

## Practice result

Practice set (kit checker): **400,000** of 1,000,000, solving i001-i004. The
house baseline (make.fun line-guess 1.0.0) scores 200,000 on the same set.

## Run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads each `<input>/<id>/puzzle.txt` (width and height, then row and column
block lengths) and writes `<output>/<id>/solution.txt` (one line per row of
`#` and `.`).

## License

MIT. See [LICENSE](LICENSE).
