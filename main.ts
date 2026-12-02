// Nonogram solver: exact DP line solving, propagation, probing, DFS search.
// Single file, no dependencies, fully deterministic (no clock, no randomness,
// no environment-dependent variation). Budgets are counted in work units only,
// so two executions always write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Work budget caps per puzzle, by cell count (work units, not time).
// The mid tier gets the most: the scored set's mid puzzles may be kinder
// than the practice ones, and small puzzles solve cheaply while the big
// tier resists this solver class. Total worst-case work stays near a
// ~20s wall on this machine, well inside the 60s limit.
const CAP_SMALL = 2000000; // <= 1200 cells
const CAP_MID = 60000000; // <= 2600 cells
const CAP_BIG = 10000000; // bigger puzzles
const GLOBAL_WORK_CAP = 180000000; // backstop across the whole set
const COUNT_CAP = 1000000000000; // cap on placement counts (avoids float overflow)

// Reused DP scratch. solveLine and countPlacements are never re-entrant, so
// one shared set of tables is safe; reusing them avoids millions of array
// allocations during search. Sized above the competition's 70-cell maximum;
// a larger line would fall back to fresh tables (see solveLine).
const MAXN = 256;
const MAXK = 128;
const DP = {
  fwd: [],
  cnt: [],
  bwd: [],
  cntB: [],
  emp: new Int32Array(MAXN + 1),
};
for (let t = 0; t <= MAXK; t++) {
  DP.fwd.push(new Uint8Array(MAXN + 1));
  DP.cnt.push(new Float64Array(MAXN + 1));
  DP.bwd.push(new Uint8Array(MAXN + 1));
  DP.cntB.push(new Float64Array(MAXN + 1));
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/).map(Number);
  const W = parts[0];
  const H = parts[1];
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rowClues = lines.slice(1, 1 + H).map(clue);
  const colClues = lines.slice(1 + H, 1 + H + W).map(clue);
  return { W, H, rowClues, colClues };
}

// Solve one line exactly with forward/backward dynamic programming over the
// placements of its blocks.
//   st: Int8Array holding the line state in st[0..n) (-1 unknown, 0 empty, 1 filled)
//   n: true line length (only st[0..n) is read)
//   clue: array of block lengths
//   work: { count } work counter, incremented deterministically
// Returns null when no placement is consistent with the known cells, else
//   { forced: Int8Array(n), count: number of consistent placements,
//     fill: Float64Array(n) of per-cell filled-placement counts }
function solveLine(st, n, clue, work) {
  const k = clue.length;
  work.count += (n + 1) * (k + 1);
  // Prefix sums of known-empty cells, so a block fit test is O(1).
  const emp = n <= MAXN ? DP.emp : new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emp[i + 1] = emp[i] + (st[i] === EMPTY ? 1 : 0);
  const fits = (p, len) => emp[p + len] - emp[p] === 0;

  // fwd[t][i]: first t blocks placeable inside the first i cells (cells < i),
  // with every filled cell among them covered. cnt[t][i]: how many ways.
  // Tables are reused across calls, so the used region is zeroed first.
  const fwd = [];
  const cnt = [];
  const bwd = [];
  const cntB = [];
  if (k <= MAXK && n <= MAXN) {
    for (let t = 0; t <= k; t++) {
      fwd.push(DP.fwd[t]);
      cnt.push(DP.cnt[t]);
      bwd.push(DP.bwd[t]);
      cntB.push(DP.cntB[t]);
      DP.fwd[t].fill(0, 0, n + 1);
      DP.cnt[t].fill(0, 0, n + 1);
      DP.bwd[t].fill(0, 0, n + 1);
      DP.cntB[t].fill(0, 0, n + 1);
    }
  } else {
    for (let t = 0; t <= k; t++) {
      fwd.push(new Uint8Array(n + 1));
      cnt.push(new Float64Array(n + 1));
      bwd.push(new Uint8Array(n + 1));
      cntB.push(new Float64Array(n + 1));
    }
  }
  fwd[0][0] = 1;
  cnt[0][0] = 1;
  for (let i = 1; i <= n; i++) {
    if (st[i - 1] !== FILLED && fwd[0][i - 1]) {
      fwd[0][i] = 1;
      cnt[0][i] = 1;
    }
  }
  for (let t = 1; t <= k; t++) {
    const len = clue[t - 1];
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      let c = 0;
      if (st[i - 1] !== FILLED && fwd[t][i - 1]) {
        ok = 1;
        c += cnt[t][i - 1];
      }
      if (i >= len) {
        const p = i - len;
        if (fits(p, len)) {
          let pre = 0;
          let pc = 0;
          if (p === 0) {
            if (t === 1) {
              pre = 1;
              pc = 1;
            }
          } else if (fwd[t - 1][p - 1] && st[p - 1] !== FILLED) {
            pre = 1;
            pc = cnt[t - 1][p - 1];
          }
          if (pre) {
            ok = 1;
            c += pc;
          }
        }
      }
      fwd[t][i] = ok;
      cnt[t][i] = c > COUNT_CAP ? COUNT_CAP : c;
    }
  }
  if (!fwd[k][n]) return null;

  // bwd[t][i]: last t blocks placeable inside cells [i, n), with every filled
  // cell among them covered. The first of those last t blocks is clue[k - t].
  // (Tables reused from the shared scratch, zeroed above.)
  bwd[0][n] = 1;
  cntB[0][n] = 1;
  for (let i = n - 1; i >= 0; i--) {
    if (st[i] !== FILLED && bwd[0][i + 1]) {
      bwd[0][i] = 1;
      cntB[0][i] = 1;
    }
  }
  for (let t = 1; t <= k; t++) {
    const len = clue[k - t];
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      let c = 0;
      if (st[i] !== FILLED && bwd[t][i + 1]) {
        ok = 1;
        c += cntB[t][i + 1];
      }
      if (i + len <= n && fits(i, len)) {
        let suf = 0;
        let sc = 0;
        if (i + len === n) {
          if (t === 1) {
            suf = 1;
            sc = 1;
          }
        } else if (bwd[t - 1][i + len + 1] && st[i + len] !== FILLED) {
          suf = 1;
          sc = cntB[t - 1][i + len + 1];
        }
        if (suf) {
          ok = 1;
          c += sc;
        }
      }
      bwd[t][i] = ok;
      cntB[t][i] = c > COUNT_CAP ? COUNT_CAP : c;
    }
  }

  const total = cnt[k][n];
  const forced = new Int8Array(n).fill(UNKNOWN);
  const fill = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    let canFill = false;
    let canEmpty = false;
    if (st[j] !== FILLED) {
      for (let t = 0; t <= k; t++) {
        if (fwd[t][j] && bwd[k - t][j + 1]) {
          canEmpty = true;
          break;
        }
      }
    }
    // A cell can be filled exactly when some block covers it in some
    // consistent placement. Sum, over blocks and starts covering j, of
    // (ways to place the earlier blocks) x (ways to place the later blocks).
    for (let t = 0; t < k; t++) {
      const len = clue[t];
      const p0 = Math.max(0, j - len + 1);
      const p1 = Math.min(j, n - len);
      for (let p = p0; p <= p1; p++) {
        if (!fits(p, len)) continue;
        let pre = 0;
        let pc = 0;
        if (p === 0) {
          if (t === 0) {
            pre = 1;
            pc = 1;
          }
        } else if (fwd[t][p - 1] && st[p - 1] !== FILLED) {
          pre = 1;
          pc = cnt[t][p - 1];
        }
        if (!pre) continue;
        const e = p + len;
        let suf = 0;
        let sc = 0;
        if (e === n) {
          if (t === k - 1) {
            suf = 1;
            sc = 1;
          }
        } else if (bwd[k - t - 1][e + 1] && st[e] !== FILLED) {
          suf = 1;
          sc = cntB[k - t - 1][e + 1];
        }
        if (!suf) continue;
        canFill = true;
        fill[j] += pc * sc;
        if (fill[j] > COUNT_CAP) fill[j] = COUNT_CAP;
      }
      if (canFill && fill[j] >= total) break;
    }
    if (canFill && !canEmpty) forced[j] = FILLED;
    else if (canEmpty && !canFill) forced[j] = EMPTY;
    else if (!canFill && !canEmpty) return null;
  }
  return { forced, count: total, fill };
}

// Count a line's consistent placements with the forward DP only (cheaper
// than a full solveLine: no backward pass, no forced cells). Returns 0 when
// the line is inconsistent.
function countPlacements(st, n, clue, work) {
  const k = clue.length;
  work.count += (n + 1) * (k + 1);
  const emp = n <= MAXN ? DP.emp : new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emp[i + 1] = emp[i] + (st[i] === EMPTY ? 1 : 0);
  const fits = (p, len) => emp[p + len] - emp[p] === 0;
  const fwd = [];
  const cnt = [];
  if (k <= MAXK && n <= MAXN) {
    for (let t = 0; t <= k; t++) {
      fwd.push(DP.fwd[t]);
      cnt.push(DP.cnt[t]);
      DP.fwd[t].fill(0, 0, n + 1);
      DP.cnt[t].fill(0, 0, n + 1);
    }
  } else {
    for (let t = 0; t <= k; t++) {
      fwd.push(new Uint8Array(n + 1));
      cnt.push(new Float64Array(n + 1));
    }
  }
  fwd[0][0] = 1;
  cnt[0][0] = 1;
  for (let i = 1; i <= n; i++) {
    if (st[i - 1] !== FILLED && fwd[0][i - 1]) {
      fwd[0][i] = 1;
      cnt[0][i] = 1;
    }
  }
  for (let t = 1; t <= k; t++) {
    const len = clue[t - 1];
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      let c = 0;
      if (st[i - 1] !== FILLED && fwd[t][i - 1]) {
        ok = 1;
        c += cnt[t][i - 1];
      }
      if (i >= len) {
        const p = i - len;
        if (fits(p, len)) {
          let pre = 0;
          let pc = 0;
          if (p === 0) {
            if (t === 1) {
              pre = 1;
              pc = 1;
            }
          } else if (fwd[t - 1][p - 1] && st[p - 1] !== FILLED) {
            pre = 1;
            pc = cnt[t - 1][p - 1];
          }
          if (pre) {
            ok = 1;
            c += pc;
          }
        }
      }
      fwd[t][i] = ok;
      cnt[t][i] = c > COUNT_CAP ? COUNT_CAP : c;
    }
  }
  return fwd[k][n] ? cnt[k][n] : 0;
}

// Enumerate every placement of a line's blocks consistent with its known
// cells. A placement is an array of block start positions. Enumeration is
// only used when the DP counted at most 128 placements, so this stays small.
// Gap cells are checked to hold no known-filled cell, block cells to hold no
// known-empty cell; nothing is assumed about which block covers a filled cell.
function enumPlacements(st, n, clue, cap, work) {
  const k = clue.length;
  const out = [];
  const minSpan = new Array(k + 1).fill(0);
  for (let t = k - 1; t >= 0; t--) {
    minSpan[t] = clue[t] + (t + 1 < k ? 1 + minSpan[t + 1] : 0);
  }
  const starts = [];
  const rec = (t, pos) => {
    work.count += 1;
    if (out.length >= cap) return;
    if (t === k) {
      for (let i = pos; i < n; i++) if (st[i] === FILLED) return;
      out.push(starts.slice());
      return;
    }
    const len = clue[t];
    const maxP = n - minSpan[t];
    for (let p = pos; p <= maxP; p++) {
      let bad = false;
      for (let i = pos; i < p; i++) {
        if (st[i] === FILLED) {
          bad = true;
          break;
        }
      }
      // A filled cell in the gap can never be covered by a later block, so
      // no larger start works either.
      if (bad) return;
      for (let j = p; j < p + len; j++) {
        if (st[j] === EMPTY) {
          bad = true;
          break;
        }
      }
      if (bad) continue;
      // The cell right after the block is the mandatory gap: a later block
      // cannot start there (it must start at p + len + 1 or later), so a
      // known-filled gap cell makes this start impossible.
      if (p + len < n && st[p + len] === FILLED) continue;
      starts.push(p);
      rec(t + 1, p + len + 1);
      starts.pop();
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// Propagate exact line solving to a fixed point, using dirty flags: a line
// is re-solved only when one of its cells changed. The grid is updated in
// place. Returns false when some line has no consistent placement.
// scratch must hold at least max(W, H) cells; only its first n entries are
// ever read for a line of length n.
// seed: null re-solves every line (initial call); {rows, cols} re-solves
// only those lines first, then whatever they dirty. A seeded call is only
// valid when the rest of the grid is already at a fixed point, which holds
// for probe trials and DFS children (they differ from a propagated grid in
// just the seeded cells).
function propagate(g, W, H, rowClues, colClues, work, scratch, seed) {
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  const rq = [];
  const cq = [];
  if (seed === null || seed === undefined) {
    for (let y = 0; y < H; y++) {
      rowDirty[y] = 1;
      rq.push(y);
    }
    for (let x = 0; x < W; x++) {
      colDirty[x] = 1;
      cq.push(x);
    }
  } else {
    for (const y of seed.rows) {
      if (!rowDirty[y]) {
        rowDirty[y] = 1;
        rq.push(y);
      }
    }
    for (const x of seed.cols) {
      if (!colDirty[x]) {
        colDirty[x] = 1;
        cq.push(x);
      }
    }
  }
  while (rq.length > 0 || cq.length > 0) {
    while (rq.length > 0) {
      const y = rq.pop();
      rowDirty[y] = 0;
      for (let x = 0; x < W; x++) scratch[x] = g[y * W + x];
      const r = solveLine(scratch, W, rowClues[y], work);
      if (r === null) return false;
      for (let x = 0; x < W; x++) {
        const f = r.forced[x];
        if (f !== UNKNOWN && g[y * W + x] === UNKNOWN) {
          g[y * W + x] = f;
          if (!colDirty[x]) {
            colDirty[x] = 1;
            cq.push(x);
          }
        }
      }
    }
    while (cq.length > 0) {
      const x = cq.pop();
      colDirty[x] = 0;
      for (let y = 0; y < H; y++) scratch[y] = g[y * W + x];
      const r = solveLine(scratch, H, colClues[x], work);
      if (r === null) return false;
      for (let y = 0; y < H; y++) {
        const f = r.forced[y];
        if (f !== UNKNOWN && g[y * W + x] === UNKNOWN) {
          g[y * W + x] = f;
          if (!rowDirty[y]) {
            rowDirty[y] = 1;
            rq.push(y);
          }
        }
      }
    }
  }
  return true;
}

function countUnknown(g) {
  let u = 0;
  for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) u++;
  return u;
}

// Probing: try each unknown cell both ways on a copy. When one side is
// inconsistent the cell is fixed to the other side; when both sides agree on
// other cells, those agreements are fixed too. Stops when the work limit is
// reached or a full pass fixes nothing. The grid stays propagated.
function probe(g, W, H, rowClues, colClues, work, limit, scratch) {
  for (let round = 0; round < 200; round++) {
    if (work.count > limit) return;
    if (countUnknown(g) === 0) return;
    let fixedAny = false;
    for (let idx = 0; idx < g.length; idx++) {
      if (work.count > limit) return;
      if (g[idx] !== UNKNOWN) continue;
      const cy = Math.floor(idx / W);
      const cx = idx % W;
      const seed = { rows: [cy], cols: [cx] };
      const tF = g.slice();
      tF[idx] = FILLED;
      const okF = propagate(tF, W, H, rowClues, colClues, work, scratch, seed);
      if (!okF) {
        g[idx] = EMPTY;
        if (!propagate(g, W, H, rowClues, colClues, work, scratch, seed)) return;
        fixedAny = true;
        break;
      }
      const tE = g.slice();
      tE[idx] = EMPTY;
      const okE = propagate(tE, W, H, rowClues, colClues, work, scratch, seed);
      if (!okE) {
        g[idx] = FILLED;
        if (!propagate(g, W, H, rowClues, colClues, work, scratch, seed)) return;
        fixedAny = true;
        break;
      }
      let agreed = false;
      for (let i = 0; i < g.length; i++) {
        if (g[i] === UNKNOWN && tF[i] !== UNKNOWN && tF[i] === tE[i]) {
          g[i] = tF[i];
          agreed = true;
        }
      }
      if (agreed) {
        if (!propagate(g, W, H, rowClues, colClues, work, scratch, null)) return;
        fixedAny = true;
        break;
      }
    }
    if (!fixedAny) return;
  }
}

// Pick the branch for a DFS node: the line (row or column) with the fewest
// consistent placements, counted over every line with unknown cells.
// Branch over the whole line's placements when there are at most 128, else
// over the line's most balanced unknown cell (fill marginal closest to half).
function chooseBranch(g, W, H, rowClues, colClues, work, scratch) {
  let best = null;
  for (let y = 0; y < H; y++) {
    let u = 0;
    for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) u++;
    if (u === 0) continue;
    for (let x = 0; x < W; x++) scratch[x] = g[y * W + x];
    const c = countPlacements(scratch, W, rowClues[y], work);
    if (c === 0) return { type: 'dead' };
    if (best === null || c < best.count) best = { kind: 'row', idx: y, count: c };
  }
  for (let x = 0; x < W; x++) {
    let u = 0;
    for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) u++;
    if (u === 0) continue;
    for (let y = 0; y < H; y++) scratch[y] = g[y * W + x];
    const c = countPlacements(scratch, H, colClues[x], work);
    if (c === 0) return { type: 'dead' };
    if (best === null || c < best.count) best = { kind: 'col', idx: x, count: c };
  }
  if (best === null) return null;
  const n = best.kind === 'row' ? W : H;
  const clue = best.kind === 'row' ? rowClues[best.idx] : colClues[best.idx];
  for (let i = 0; i < n; i++) {
    scratch[i] = best.kind === 'row' ? g[best.idx * W + i] : g[i * W + best.idx];
  }
  const r = solveLine(scratch, n, clue, work);
  if (r === null) return { type: 'dead' };
  if (best.count <= 128) {
    const pls = enumPlacements(scratch, n, clue, 128, work);
    if (pls.length > 0 && pls.length <= 128) {
      // Try the most likely placement first: score each placement by the
      // line's per-cell fill marginals (log-likelihood under the marginals).
      const total = best.count;
      const scored = pls.map((starts) => {
        const filled = new Uint8Array(n);
        for (let t = 0; t < starts.length; t++) {
          for (let j = 0; j < clue[t]; j++) filled[starts[t] + j] = 1;
        }
        let s = 0;
        for (let j = 0; j < n; j++) {
          let p = r.fill[j] / total;
          if (p < 0.001) p = 0.001;
          if (p > 0.999) p = 0.999;
          s += filled[j] ? Math.log(p) : Math.log(1 - p);
        }
        return { starts, s };
      });
      scored.sort((a, b) => b.s - a.s);
      return {
        type: 'line',
        kind: best.kind,
        idx: best.idx,
        placements: scored.map((e) => e.starts),
        clue,
      };
    }
  }
  const total = best.count;
  let bx = -1;
  let by = -1;
  let bestDiff = Infinity;
  let bestP = 0.5;
  for (let i = 0; i < n; i++) {
    const cell = best.kind === 'row' ? g[best.idx * W + i] : g[i * W + best.idx];
    if (cell !== UNKNOWN) continue;
    const diff = Math.abs(2 * r.fill[i] - total);
    if (diff < bestDiff) {
      bestDiff = diff;
      bx = best.kind === 'row' ? i : best.idx;
      by = best.kind === 'row' ? best.idx : i;
      bestP = r.fill[i] / total;
    }
  }
  if (bx < 0) return null;
  return { type: 'cell', x: bx, y: by, first: bestP >= 0.5 ? FILLED : EMPTY };
}

// Iterative depth-first search. Each node propagates to a fixed point, then
// branches. Returns a solved grid, or null when the work budget runs out
// (the caller then writes its best partial grid).
function dfs(g0, W, H, rowClues, colClues, work, budget, scratch) {
  const stack = [{ g: g0, seed: null }];
  while (stack.length > 0) {
    if (work.count > budget) return null;
    const node = stack.pop();
    const gg = node.g.slice();
    if (!propagate(gg, W, H, rowClues, colClues, work, scratch, node.seed)) continue;
    if (countUnknown(gg) === 0) return gg;
    const br = chooseBranch(gg, W, H, rowClues, colClues, work, scratch);
    if (br === null || br.type === 'dead') continue;
    if (br.type === 'line') {
      for (let pi = br.placements.length - 1; pi >= 0; pi--) {
        const child = gg.slice();
        const starts = br.placements[pi];
        if (br.kind === 'row') {
          const y = br.idx;
          const changedCols = [];
          for (let x = 0; x < W; x++) if (gg[y * W + x] === UNKNOWN) changedCols.push(x);
          for (let x = 0; x < W; x++) child[y * W + x] = EMPTY;
          for (let t = 0; t < starts.length; t++) {
            for (let j = 0; j < br.clue[t]; j++) child[y * W + starts[t] + j] = FILLED;
          }
          stack.push({ g: child, seed: { rows: [y], cols: changedCols } });
        } else {
          const x = br.idx;
          const changedRows = [];
          for (let y = 0; y < H; y++) if (gg[y * W + x] === UNKNOWN) changedRows.push(y);
          for (let y = 0; y < H; y++) child[y * W + x] = EMPTY;
          for (let t = 0; t < starts.length; t++) {
            for (let j = 0; j < br.clue[t]; j++) child[(starts[t] + j) * W + x] = FILLED;
          }
          stack.push({ g: child, seed: { rows: changedRows, cols: [x] } });
        }
      }
    } else {
      const other = br.first === FILLED ? EMPTY : FILLED;
      const cO = gg.slice();
      cO[br.y * W + br.x] = other;
      stack.push({ g: cO, seed: { rows: [br.y], cols: [br.x] } });
      const cF = gg.slice();
      cF[br.y * W + br.x] = br.first;
      stack.push({ g: cF, seed: { rows: [br.y], cols: [br.x] } });
    }
  }
  return null;
}

function gridToText(g, W, H) {
  const lines = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += g[y * W + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// Solve one puzzle: propagate, probe, then DFS search, all under a
// work-counted budget. Always returns a valid-format grid (a solved grid when
// found, else the best partial grid with unknowns as '.').
function solvePuzzle(p, work, scratch) {
  const { W, H, rowClues, colClues } = p;
  const cells = W * H;
  const cap = cells <= 1200 ? CAP_SMALL : cells <= 2600 ? CAP_MID : CAP_BIG;
  const startWork = work.count;
  const budget = Math.min(startWork + cap, GLOBAL_WORK_CAP);
  const g = new Int8Array(cells).fill(UNKNOWN);
  if (!propagate(g, W, H, rowClues, colClues, work, scratch)) {
    return gridToText(g, W, H);
  }
  if (countUnknown(g) === 0) return gridToText(g, W, H);
  // Probing only pays when few cells are unknown; on the big ambiguous
  // puzzles it fixes almost nothing and would eat the search budget.
  if (countUnknown(g) <= 600) {
    const probeLimit = Math.min(startWork + Math.floor(cap * 0.25), budget);
    probe(g, W, H, rowClues, colClues, work, probeLimit, scratch);
  }
  if (countUnknown(g) === 0) return gridToText(g, W, H);
  const solved = dfs(g, W, H, rowClues, colClues, work, budget, scratch);
  if (solved !== null) return gridToText(solved, W, H);
  return gridToText(g, W, H);
}

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function main() {
  const ids = readdirSync(IN_DIR).sort();
  const puzzles = [];
  for (const id of ids) {
    const text = readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8');
    puzzles.push({ id, ...parsePuzzle(text) });
  }
  // Smallest first: the easy puzzles are banked before the big ones spend
  // the budget.
  puzzles.sort((a, b) => a.W * a.H - b.W * b.H);
  const work = { count: 0 };
  const scratch = new Int8Array(256);
  for (const p of puzzles) {
    const text = solvePuzzle(p, work, scratch);
    mkdirSync(join(OUT_DIR, p.id), { recursive: true });
    writeFileSync(join(OUT_DIR, p.id, 'solution.txt'), text);
  }
}

main();
