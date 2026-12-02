// Nonogram solver: exact DP line solving + belief-propagation guided search.
//
// Design:
//  - Every row/column line is analysed with an exact dynamic program over
//    block placements. The boolean DP gives the cells forced by that line
//    alone; the counting DP gives the exact fraction of consistent
//    placements that fill each cell (the line marginal).
//  - Propagation applies forced cells to a fixed point across all lines.
//  - Belief propagation combines each cell's row marginal and column
//    marginal (odds product) into a belief. Search branches on the most
//    believed cell, tries the believed value first, and probes candidate
//    cells both ways at each node: a value that contradicts propagation
//    is refuted for free, and cells where both trials agree are fixed.
//  - When some line has few consistent placements left, search branches
//    over that line's placements instead of a single cell.
//  - All budgets are counted in work units, never the clock, and every
//    iteration order is fixed, so runs are byte-for-byte deterministic.

import { readFileSync, writeFileSync, mkdirSync, readdirSync } from "node:fs";
import { join } from "node:path";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const IN_ROOT = process.argv[2] || "/input";
const OUT_ROOT = process.argv[3] || "/output";

// ---------------------------------------------------------------- puzzles

function parseClue(text) {
  const t = text.trim();
  if (t === "" || t === "0") return [];
  return t.split(/\s+/).map((x) => parseInt(x, 10));
}

function loadPuzzle(path) {
  const raw = readFileSync(path, "utf8");
  const lines = raw.split(/\r?\n/);
  const head = lines[0].trim().split(/\s+/).map((x) => parseInt(x, 10));
  const W = head[0];
  const H = head[1];
  const rowClues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r] || "0"));
  const colClues = [];
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c] || "0"));

  // Line tables: lines 0..H-1 are rows, H..H+W-1 are columns.
  const nLines = H + W;
  const lineCells = new Array(nLines);
  const lineCross = new Array(nLines);
  const lineClue = new Array(nLines);
  const lineLen = new Int32Array(nLines);
  for (let r = 0; r < H; r++) {
    const cells = new Int32Array(W);
    const cross = new Int32Array(W);
    for (let c = 0; c < W; c++) {
      cells[c] = r * W + c;
      cross[c] = H + c;
    }
    lineCells[r] = cells;
    lineCross[r] = cross;
    lineClue[r] = rowClues[r];
    lineLen[r] = W;
  }
  for (let c = 0; c < W; c++) {
    const cells = new Int32Array(H);
    const cross = new Int32Array(H);
    for (let r = 0; r < H; r++) {
      cells[r] = r * W + c;
      cross[r] = r;
    }
    lineCells[H + c] = cells;
    lineCross[H + c] = cross;
    lineClue[H + c] = colClues[c];
    lineLen[H + c] = H;
  }
  return {
    W, H, rowClues, colClues,
    nLines, lineCells, lineCross, lineClue, lineLen,
    cells: W * H,
  };
}

function gridToText(P, g) {
  const rows = [];
  for (let r = 0; r < P.H; r++) {
    let s = "";
    for (let c = 0; c < P.W; c++) s += g[r * P.W + c] === FILLED ? "#" : ".";
    rows.push(s);
  }
  return rows.join("\n") + "\n";
}

// Verify a complete grid against every clue (used before accepting a
// search result, so a solver bug can never turn into a wrong answer).
function verifyGrid(P, g) {
  for (let r = 0; r < P.H; r++) {
    const runs = [];
    let run = 0;
    for (let c = 0; c < P.W; c++) {
      if (g[r * P.W + c] === FILLED) run++;
      else if (run > 0) { runs.push(run); run = 0; }
    }
    if (run > 0) runs.push(run);
    const clue = P.rowClues[r];
    if (runs.length !== clue.length) return false;
    for (let i = 0; i < runs.length; i++) if (runs[i] !== clue[i]) return false;
  }
  for (let c = 0; c < P.W; c++) {
    const runs = [];
    let run = 0;
    for (let r = 0; r < P.H; r++) {
      if (g[r * P.W + c] === FILLED) run++;
      else if (run > 0) { runs.push(run); run = 0; }
    }
    if (run > 0) runs.push(run);
    const clue = P.colClues[c];
    if (runs.length !== clue.length) return false;
    for (let i = 0; i < runs.length; i++) if (runs[i] !== clue[i]) return false;
  }
  return true;
}

// ------------------------------------------------------------- line DP
// Scratch buffers, sized for the largest line this program will meet
// (a side is at most 70 in this competition; 128 leaves headroom).
const MAXN = 128;
const MAXM = 66;
const STRIDE = MAXM + 1;
const stLine = new Int8Array(MAXN);       // states of the line being solved
const noFillPref = new Int32Array(MAXN + 1);
const tabA = new Uint8Array((MAXN + 1) * STRIDE);
const tabB = new Uint8Array((MAXN + 1) * STRIDE);
const cntA = new Float64Array((MAXN + 1) * STRIDE);
const cntB = new Float64Array((MAXN + 1) * STRIDE);
const coverD = new Float64Array(MAXN + 1);
const changedPos = new Int32Array(MAXN);

function blockFits(s, len) {
  return noFillPref[s + len] - noFillPref[s] === 0;
}

// Fill tabA/tabB for the line currently in stLine (length n, blocks b).
// Returns true when at least one placement is consistent with the line.
function lineDP(n, b) {
  const m = b.length;
  noFillPref[0] = 0;
  for (let i = 0; i < n; i++) {
    noFillPref[i + 1] = noFillPref[i] + (stLine[i] === EMPTY ? 1 : 0);
  }
  const size = (n + 1) * STRIDE;
  tabA.fill(0, 0, size);
  tabB.fill(0, 0, size);
  tabA[0] = 1;
  for (let i = 0; i <= n; i++) {
    const base = i * STRIDE;
    for (let k = 0; k <= m; k++) {
      if (tabA[base + k] === 0) continue;
      if (i < n && stLine[i] !== FILLED) tabA[base + STRIDE + k] = 1;
      if (k < m) {
        const len = b[k];
        if (i + len <= n && blockFits(i, len)) {
          const e = i + len;
          if (e === n) tabA[n * STRIDE + k + 1] = 1;
          else if (stLine[e] !== FILLED) tabA[(e + 1) * STRIDE + k + 1] = 1;
        }
      }
    }
  }
  tabB[n * STRIDE + m] = 1;
  for (let j = n - 1; j >= 0; j--) {
    const base = j * STRIDE;
    const next = (j + 1) * STRIDE;
    for (let k = m; k >= 0; k--) {
      let v = 0;
      if (stLine[j] !== FILLED && tabB[next + k] === 1) v = 1;
      if (v === 0 && k < m) {
        const len = b[k];
        const e = j + len;
        if (e <= n && blockFits(j, len)) {
          if (e === n) { if (k + 1 === m) v = 1; }
          else if (stLine[e] !== FILLED && tabB[(e + 1) * STRIDE + k + 1] === 1) v = 1;
        }
      }
      tabB[base + k] = v;
    }
  }
  return tabA[n * STRIDE + m] === 1;
}

// Exact line solving: apply every cell forced by this line alone.
// stLine is updated in place; returns the number of changed positions
// (their indices are in changedPos), or -1 on contradiction.
function solveLine(n, b) {
  if (!lineDP(n, b)) return -1;
  const m = b.length;
  // Coverage: how many consistent placements fill each cell.
  coverD.fill(0, 0, n + 1);
  for (let k = 0; k < m; k++) {
    const len = b[k];
    for (let s = 0; s + len <= n; s++) {
      if (tabA[s * STRIDE + k] === 0 || !blockFits(s, len)) continue;
      const e = s + len;
      let ok;
      if (e === n) ok = k + 1 === m;
      else ok = stLine[e] !== FILLED && tabB[(e + 1) * STRIDE + k + 1] === 1;
      if (ok) { coverD[s] += 1; coverD[e] -= 1; }
    }
  }
  let nChanged = 0;
  let cover = 0;
  for (let i = 0; i < n; i++) {
    cover += coverD[i];
    const canFill = cover > 0;
    let canEmpty = false;
    if (stLine[i] !== FILLED) {
      const base = i * STRIDE;
      const next = (i + 1) * STRIDE;
      for (let k = 0; k <= m; k++) {
        if (tabA[base + k] === 1 && tabB[next + k] === 1) { canEmpty = true; break; }
      }
      if (!canEmpty) {
        // Cell i as the mandatory gap right after a block ending at i.
        for (let k = 1; k <= m; k++) {
          const s = i - b[k - 1];
          if (s < 0) continue;
          if (tabA[s * STRIDE + k - 1] === 1 && blockFits(s, b[k - 1]) &&
              tabB[next + k] === 1) { canEmpty = true; break; }
        }
      }
    }
    const cur = stLine[i];
    if (!canFill && !canEmpty) return -1;
    if (cur === FILLED && !canFill) return -1;
    if (cur === EMPTY && !canEmpty) return -1;
    if (cur === UNKNOWN) {
      if (!canEmpty) { stLine[i] = FILLED; changedPos[nChanged++] = i; }
      else if (!canFill) { stLine[i] = EMPTY; changedPos[nChanged++] = i; }
    }
  }
  return nChanged;
}

// Counting DP: exact per-cell fill marginals for the line in stLine and
// the number of consistent placements. Writes marginals into out[0..n-1].
// Returns the placement count, or 0 when the line is contradictory.
function lineMarginals(n, b, out) {
  if (!lineDP(n, b)) return 0;
  const m = b.length;
  const size = (n + 1) * STRIDE;
  cntA.fill(0, 0, size);
  cntB.fill(0, 0, size);
  cntA[0] = 1;
  for (let i = 0; i <= n; i++) {
    const base = i * STRIDE;
    for (let k = 0; k <= m; k++) {
      const v = cntA[base + k];
      if (v === 0) continue;
      if (i < n && stLine[i] !== FILLED) cntA[base + STRIDE + k] += v;
      if (k < m) {
        const len = b[k];
        if (i + len <= n && blockFits(i, len)) {
          const e = i + len;
          if (e === n) cntA[n * STRIDE + k + 1] += v;
          else if (stLine[e] !== FILLED) cntA[(e + 1) * STRIDE + k + 1] += v;
        }
      }
    }
  }
  cntB[n * STRIDE + m] = 1;
  for (let j = n - 1; j >= 0; j--) {
    const base = j * STRIDE;
    const next = (j + 1) * STRIDE;
    for (let k = m; k >= 0; k--) {
      let v = 0;
      if (stLine[j] !== FILLED) v += cntB[next + k];
      if (k < m) {
        const len = b[k];
        const e = j + len;
        if (e <= n && blockFits(j, len)) {
          if (e === n) { if (k + 1 === m) v += 1; }
          else if (stLine[e] !== FILLED) v += cntB[(e + 1) * STRIDE + k + 1];
        }
      }
      cntB[base + k] = v;
    }
  }
  const total = cntA[n * STRIDE + m];
  if (total === 0) return 0;
  coverD.fill(0, 0, n + 1);
  for (let k = 0; k < m; k++) {
    const len = b[k];
    for (let s = 0; s + len <= n; s++) {
      const ways0 = cntA[s * STRIDE + k];
      if (ways0 === 0 || !blockFits(s, len)) continue;
      const e = s + len;
      let ways = 0;
      if (e === n) { if (k + 1 === m) ways = ways0; }
      else if (stLine[e] !== FILLED) ways = ways0 * cntB[(e + 1) * STRIDE + k + 1];
      if (ways > 0) { coverD[s] += ways; coverD[e] -= ways; }
    }
  }
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc += coverD[i];
    out[i] = acc / total;
  }
  return total;
}

// Weighted counting DP: like lineMarginals, but each placement is
// weighted by the product of the incoming per-cell odds over its
// filled cells (an empty cell weighs 1). This is one belief-propagation
// message computation: the outgoing message for a cell is the weighted
// fill marginal with that cell's own incoming odds divided back out
// (done by the caller). oddsIn holds raw incoming odds per position;
// they are clamped before use so products stay in float range.
const oddsScratch = new Float64Array(MAXN);
const prefProd = new Float64Array(MAXN + 1);
function lineMarginalsWeighted(n, b, oddsIn, out) {
  if (!lineDP(n, b)) return 0;
  const m = b.length;
  for (let i = 0; i < n; i++) {
    let o = oddsIn[i];
    if (o < 0.02) o = 0.02; else if (o > 50) o = 50;
    oddsScratch[i] = o;
  }
  prefProd[0] = 1;
  for (let i = 0; i < n; i++) prefProd[i + 1] = prefProd[i] * oddsScratch[i];
  const size = (n + 1) * STRIDE;
  cntA.fill(0, 0, size);
  cntB.fill(0, 0, size);
  cntA[0] = 1;
  for (let i = 0; i <= n; i++) {
    const base = i * STRIDE;
    for (let k = 0; k <= m; k++) {
      const v = cntA[base + k];
      if (v === 0) continue;
      if (i < n && stLine[i] !== FILLED) cntA[base + STRIDE + k] += v;
      if (k < m) {
        const len = b[k];
        if (i + len <= n && blockFits(i, len)) {
          const e = i + len;
          const w = v * (prefProd[e] / prefProd[i]);
          if (e === n) cntA[n * STRIDE + k + 1] += w;
          else if (stLine[e] !== FILLED) cntA[(e + 1) * STRIDE + k + 1] += w;
        }
      }
    }
  }
  cntB[n * STRIDE + m] = 1;
  for (let j = n - 1; j >= 0; j--) {
    const base = j * STRIDE;
    const next = (j + 1) * STRIDE;
    for (let k = m; k >= 0; k--) {
      let v = 0;
      if (stLine[j] !== FILLED) v += cntB[next + k];
      if (k < m) {
        const len = b[k];
        const e = j + len;
        if (e <= n && blockFits(j, len)) {
          const w = prefProd[e] / prefProd[j];
          if (e === n) { if (k + 1 === m) v += w; }
          else if (stLine[e] !== FILLED) v += w * cntB[(e + 1) * STRIDE + k + 1];
        }
      }
      cntB[base + k] = v;
    }
  }
  const total = cntA[n * STRIDE + m];
  if (total === 0 || !Number.isFinite(total)) return 0;
  coverD.fill(0, 0, n + 1);
  for (let k = 0; k < m; k++) {
    const len = b[k];
    for (let s = 0; s + len <= n; s++) {
      const ways0 = cntA[s * STRIDE + k];
      if (ways0 === 0 || !blockFits(s, len)) continue;
      const e = s + len;
      let ways = 0;
      if (e === n) { if (k + 1 === m) ways = ways0 * (prefProd[e] / prefProd[s]); }
      else if (stLine[e] !== FILLED) {
        ways = ways0 * (prefProd[e] / prefProd[s]) * cntB[(e + 1) * STRIDE + k + 1];
      }
      if (ways > 0) { coverD[s] += ways; coverD[e] -= ways; }
    }
  }
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc += coverD[i];
    out[i] = acc / total;
  }
  return total;
}

// Enumerate up to `cap` consistent placements of the line in stLine.
// Each placement is an Int8Array of FILLED/EMPTY over the line.
function enumeratePlacements(n, b, cap) {
  const out = [];
  if (!lineDP(n, b)) return out;
  const m = b.length;
  const cur = new Int8Array(n);
  function rec(i, k) {
    if (out.length >= cap) return;
    if (k === m) {
      for (let j = i; j < n; j++) {
        if (stLine[j] === FILLED) return;
        cur[j] = EMPTY;
      }
      out.push(cur.slice());
      return;
    }
    const len = b[k];
    for (let s = i; s + len <= n; s++) {
      if (s > i && stLine[s - 1] === FILLED) break;
      if (!blockFits(s, len)) continue;
      const e = s + len;
      let ok;
      if (e === n) ok = k + 1 === m;
      else ok = stLine[e] !== FILLED && tabB[(e + 1) * STRIDE + k + 1] === 1;
      if (!ok) continue;
      for (let j = i; j < s; j++) cur[j] = EMPTY;
      for (let j = s; j < e; j++) cur[j] = FILLED;
      if (e === n) {
        out.push(cur.slice());
        if (out.length >= cap) return;
      } else {
        cur[e] = EMPTY;
        rec(e + 1, k + 1);
        if (out.length >= cap) return;
      }
    }
  }
  rec(0, 0);
  return out;
}

// ------------------------------------------------------------ search core
const BUDGET = { tag: "budget-exhausted" };
const margScratch = new Float64Array(MAXN);
const oddsLine = new Float64Array(MAXN);
let beliefs = null;    // per-cell belief from belief propagation
let cellOddsR = null;  // per-cell message odds contributed by its row
let cellOddsC = null;  // per-cell message odds contributed by its column
let lineTotals = null; // per-line count of consistent placements

function clampOdds(o, lo, hi) {
  if (o < lo) return lo;
  if (o > hi) return hi;
  return o;
}

function newState(P) {
  const lineUnk = new Int32Array(P.nLines);
  for (let L = 0; L < P.nLines; L++) lineUnk[L] = P.lineLen[L];
  const seed = [];
  for (let L = 0; L < P.nLines; L++) seed.push(L);
  return { g: new Int8Array(P.cells), unk: P.cells, lineUnk, seed };
}

function cloneState(S) {
  return { g: S.g.slice(), unk: S.unk, lineUnk: S.lineUnk.slice(), seed: [] };
}

// Propagate forced cells from the state's seed lines to a fixed point.
// Returns false on contradiction. Charges work to bud.
function propagate(P, S, bud) {
  const q = [];
  const inQ = new Uint8Array(P.nLines);
  for (const L of S.seed) {
    if (!inQ[L]) { inQ[L] = 1; q.push(L); }
  }
  S.seed = [];
  let qh = 0;
  while (qh < q.length) {
    const L = q[qh++];
    inQ[L] = 0;
    const cells = P.lineCells[L];
    const cross = P.lineCross[L];
    const n = P.lineLen[L];
    const clue = P.lineClue[L];
    for (let i = 0; i < n; i++) stLine[i] = S.g[cells[i]];
    const ch = solveLine(n, clue);
    bud.work += n * (clue.length + 2) * 2 + 16;
    if (bud.work > bud.cap) throw BUDGET;
    if (ch < 0) return false;
    for (let t = 0; t < ch; t++) {
      const p = changedPos[t];
      S.g[cells[p]] = stLine[p];
      S.unk--;
      S.lineUnk[L]--;
      const cl = cross[p];
      S.lineUnk[cl]--;
      if (!inQ[cl]) { inQ[cl] = 1; q.push(cl); }
    }
  }
  return true;
}

// Belief propagation over the row/column factor graph. Round 0 is the
// exact counting-DP marginal of every line (also yielding the exact
// placement counts used for branch-line choice). Later rounds recompute
// each line's marginals with placements weighted by the incoming odds
// from the crossing lines, and divide the incoming odds back out, which
// is the sum-product message update (damped by a geometric mean with
// the previous message, which steadies the iteration). Beliefs combine
// both directions.
function marginalPass(P, S, bud, rounds) {
  for (let L = 0; L < P.nLines; L++) {
    const cells = P.lineCells[L];
    const n = P.lineLen[L];
    const target = L < P.H ? cellOddsR : cellOddsC;
    if (S.lineUnk[L] === 0) {
      lineTotals[L] = 1;
      for (let i = 0; i < n; i++) target[cells[i]] = 1;
      continue;
    }
    const clue = P.lineClue[L];
    for (let i = 0; i < n; i++) stLine[i] = S.g[cells[i]];
    const total = lineMarginals(n, clue, margScratch);
    bud.work += n * (clue.length + 2) * 3 + n * clue.length + 16;
    if (bud.work > bud.cap) throw BUDGET;
    if (total === 0) return false;
    lineTotals[L] = total;
    for (let i = 0; i < n; i++) {
      const p = margScratch[i];
      target[cells[i]] = clampOdds(p / (1 - p), 1e-4, 1e4);
    }
  }
  combineBeliefs(P, S);
  for (let round = 0; round < rounds; round++) {
    for (let L = 0; L < P.nLines; L++) {
      if (S.lineUnk[L] === 0) continue;
      const cells = P.lineCells[L];
      const n = P.lineLen[L];
      const clue = P.lineClue[L];
      const incoming = L < P.H ? cellOddsC : cellOddsR;
      const target = L < P.H ? cellOddsR : cellOddsC;
      for (let i = 0; i < n; i++) {
        stLine[i] = S.g[cells[i]];
        oddsLine[i] = incoming[cells[i]];
      }
      const total = lineMarginalsWeighted(n, clue, oddsLine, margScratch);
      bud.work += n * (clue.length + 2) * 3 + n * clue.length + 16;
      if (bud.work > bud.cap) throw BUDGET;
      if (total === 0) continue; // keep the previous message
      for (let i = 0; i < n; i++) {
        const gi = cells[i];
        if (S.g[gi] !== UNKNOWN) { target[gi] = 1; continue; }
        let p = margScratch[i];
        if (p < 1e-9) p = 1e-9; else if (p > 1 - 1e-9) p = 1 - 1e-9;
        const postOdds = p / (1 - p);
        const raw = clampOdds(postOdds / clampOdds(oddsLine[i], 0.02, 50), 1e-4, 1e4);
        target[gi] = clampOdds(Math.sqrt(raw * target[gi]), 1e-4, 1e4);
      }
    }
    combineBeliefs(P, S);
  }
  return true;
}

function combineBeliefs(P, S) {
  for (let i = 0; i < P.cells; i++) {
    if (S.g[i] !== UNKNOWN) { beliefs[i] = S.g[i] === FILLED ? 1 : 0; continue; }
    const odds = clampOdds(cellOddsR[i], 1e-4, 1e4) * clampOdds(cellOddsC[i], 1e-4, 1e4);
    beliefs[i] = odds / (1 + odds);
  }
}

const PROBE_FAIL = 0;
const PROBE_NONE = 1;
const PROBE_CHANGED = 2;

// Probe the most believed unknown cells both ways. A trial that
// contradicts refutes that value; cells forced identically by both
// trials are fixed by agreement. Applies at most one round of fixes.
function probe(P, S, bud, maxCand, workSlice) {
  const stopWork = bud.work + workSlice;
  const cand = [];
  for (let i = 0; i < P.cells; i++) {
    if (S.g[i] === UNKNOWN) {
      const conf = beliefs[i] >= 0.5 ? beliefs[i] : 1 - beliefs[i];
      cand.push([conf, i]);
    }
  }
  cand.sort((a, b) => (b[0] - a[0]) || (a[1] - b[1]));
  const nTry = Math.min(maxCand, cand.length);
  for (let t = 0; t < nTry; t++) {
    if (bud.work > stopWork) return PROBE_NONE;
    const x = cand[t][1];
    if (S.g[x] !== UNKNOWN) continue;
    const rowL = (x / P.W) | 0;
    const colL = P.H + (x % P.W);
    const A = cloneState(S);
    A.g[x] = FILLED; A.unk--; A.lineUnk[rowL]--; A.lineUnk[colL]--;
    A.seed = [rowL, colL];
    const okA = propagate(P, A, bud);
    const B = cloneState(S);
    B.g[x] = EMPTY; B.unk--; B.lineUnk[rowL]--; B.lineUnk[colL]--;
    B.seed = [rowL, colL];
    const okB = propagate(P, B, bud);
    if (!okA && !okB) return PROBE_FAIL;
    if (!okA || !okB) {
      const v = okA ? FILLED : EMPTY;
      S.g[x] = v; S.unk--; S.lineUnk[rowL]--; S.lineUnk[colL]--;
      S.seed = [rowL, colL];
      if (!propagate(P, S, bud)) return PROBE_FAIL;
      return PROBE_CHANGED;
    }
    // Agreement: cells both trials set to the same value.
    let applied = 0;
    const seedSet = new Set();
    for (let i = 0; i < P.cells; i++) {
      if (S.g[i] === UNKNOWN && A.g[i] !== UNKNOWN && A.g[i] === B.g[i]) {
        S.g[i] = A.g[i];
        S.unk--;
        const r = (i / P.W) | 0;
        const c = i % P.W;
        S.lineUnk[r]--;
        S.lineUnk[P.H + c]--;
        seedSet.add(r);
        seedSet.add(P.H + c);
        applied++;
      }
    }
    if (applied > 0) {
      S.seed = Array.from(seedSet);
      if (!propagate(P, S, bud)) return PROBE_FAIL;
      return PROBE_CHANGED;
    }
  }
  return PROBE_NONE;
}

function search(P, S, bud, depth, mode, sinceBP) {
  bud.nodes++;
  if (bud.nodes > bud.nodeCap || bud.work > bud.cap || depth > 4000) {
    throw BUDGET;
  }
  if (!propagate(P, S, bud)) return null;
  if (S.unk === 0) return verifyGrid(P, S.g) ? S : null;
  // Belief propagation and probing are the expensive per-node steps;
  // they run at the root and then only every bpEvery levels, with
  // branching in between guided by the most recent beliefs. Probing
  // runs only near the root, where its refutations prune the most.
  const maxCand = P.cells > 3000 ? 8 : P.cells > 1200 ? 12 : 16;
  const probeSlice = P.cells > 3000 ? 4000000 : P.cells > 1200 ? 2000000 : 500000;
  let effSince = sinceBP;
  if (sinceBP >= mode.bpEvery) {
    while (true) {
      if (S.unk === 0) return verifyGrid(P, S.g) ? S : null;
      if (!marginalPass(P, S, bud, mode.bpRounds)) return null;
      if (depth > mode.probeDepth) break;
      const res = probe(P, S, bud, maxCand, probeSlice);
      if (res === PROBE_FAIL) return null;
      if (res === PROBE_CHANGED) continue;
      break;
    }
    effSince = 0;
  }
  // Branch over the placements of the most constrained line when it
  // has few enough of them; that prunes far harder than one cell.
  let bestLine = -1;
  let bestTotal = Infinity;
  for (let L = 0; L < P.nLines; L++) {
    if (S.lineUnk[L] === 0) continue;
    const t = lineTotals[L];
    if (t > 1.5 && t < bestTotal) { bestTotal = t; bestLine = L; }
  }
  if (bestLine >= 0 && bestTotal <= mode.lineCap) {
    const cells = P.lineCells[bestLine];
    const cross = P.lineCross[bestLine];
    const n = P.lineLen[bestLine];
    for (let i = 0; i < n; i++) stLine[i] = S.g[cells[i]];
    const placements = enumeratePlacements(n, P.lineClue[bestLine], mode.lineCap + 8);
    if (placements.length >= 2 && placements.length <= mode.lineCap) {
      // Try first the placements that agree most with the line's own
      // exact marginals (log-odds agreement score, enumeration order
      // breaks ties, so this stays deterministic).
      for (let i = 0; i < n; i++) stLine[i] = S.g[cells[i]];
      lineMarginals(n, P.lineClue[bestLine], margScratch);
      const scored = placements.map((pl, idx) => {
        let score = 0;
        for (let p = 0; p < n; p++) {
          let pr = margScratch[p];
          if (pr < 1e-6) pr = 1e-6; else if (pr > 1 - 1e-6) pr = 1 - 1e-6;
          const lo = Math.log(pr / (1 - pr));
          score += pl[p] === FILLED ? lo : -lo;
        }
        return [score, idx, pl];
      });
      if (mode.seed % 2 === 1) scored.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
      else scored.sort((a, b) => (b[0] - a[0]) || (a[1] - b[1]));
      for (const [, , pl] of scored) {
        const S2 = cloneState(S);
        const seedSet = new Set();
        for (let p = 0; p < n; p++) {
          const gi = cells[p];
          if (S2.g[gi] === UNKNOWN) {
            S2.g[gi] = pl[p];
            S2.unk--;
            S2.lineUnk[bestLine]--;
            S2.lineUnk[cross[p]]--;
            seedSet.add(cross[p]);
          }
        }
        S2.seed = Array.from(seedSet);
        const r = search(P, S2, bud, depth + 1, mode, effSince + 1);
        if (r) return r;
      }
      return null;
    }
  }
  // Otherwise branch on one unknown cell: the most believed one in
  // confident mode, or the most balanced one (belief nearest 1/2,
  // preferring cells of the most constrained line) in balanced mode.
  let cell = -1;
  if (mode.style === "balanced") {
    let bestDist = Infinity;
    const scan = (gi) => {
      if (S.g[gi] !== UNKNOWN) return;
      const d = Math.abs(beliefs[gi] - 0.5);
      if (d < bestDist) { bestDist = d; cell = gi; }
    };
    if (bestLine >= 0) {
      const cells = P.lineCells[bestLine];
      for (let p = 0; p < cells.length; p++) scan(cells[p]);
    }
    if (cell < 0) for (let i = 0; i < P.cells; i++) scan(i);
  } else if (mode.seed > 0) {
    // Diversified dive: branch on a rotating pick among the most
    // believed cells instead of always the single most believed one.
    const top = [];
    for (let i = 0; i < P.cells; i++) {
      if (S.g[i] !== UNKNOWN) {
        const conf = beliefs[i] >= 0.5 ? beliefs[i] : 1 - beliefs[i];
        top.push([conf, i]);
      }
    }
    top.sort((a, b) => (b[0] - a[0]) || (a[1] - b[1]));
    const pick = top[(mode.seed + depth) % Math.min(6, top.length)];
    if (pick) cell = pick[1];
  } else {
    let bestConf = -1;
    for (let i = 0; i < P.cells; i++) {
      if (S.g[i] !== UNKNOWN) continue;
      const conf = beliefs[i] >= 0.5 ? beliefs[i] : 1 - beliefs[i];
      if (conf > bestConf) { bestConf = conf; cell = i; }
    }
  }
  if (cell < 0) return null;
  const rowL = (cell / P.W) | 0;
  const colL = P.H + (cell % P.W);
  let first = beliefs[cell] >= 0.5 ? FILLED : EMPTY;
  if (mode.seed % 2 === 1) first = first === FILLED ? EMPTY : FILLED;
  const second = first === FILLED ? EMPTY : FILLED;
  for (const v of [first, second]) {
    const S2 = cloneState(S);
    S2.g[cell] = v;
    S2.unk--;
    S2.lineUnk[rowL]--;
    S2.lineUnk[colL]--;
    S2.seed = [rowL, colL];
    const r = search(P, S2, bud, depth + 1, mode, effSince + 1);
    if (r) return r;
  }
  return null;
}

// --------------------------------------------------------------- driver
function solvePuzzle(P) {
  beliefs = new Float64Array(P.cells);
  cellOddsR = new Float64Array(P.cells);
  cellOddsC = new Float64Array(P.cells);
  lineTotals = new Float64Array(P.nLines);

  // Fallback answer: whatever plain propagation forces. Always a
  // valid-format grid, so the instance stays answered even when the
  // search budget runs out mid-puzzle.
  const fb = newState(P);
  const fbBud = { work: 0, cap: 1e18, nodes: 0, nodeCap: 1e18 };
  propagate(P, fb, fbBud);
  const fallback = fb.g;

  let cap, nodeCap;
  if (P.cells <= 700) { cap = 3e7; nodeCap = 80000; }
  else if (P.cells <= 1300) { cap = 6e7; nodeCap = 150000; }
  else if (P.cells <= 2700) { cap = 4.5e8; nodeCap = 500000; }
  else { cap = 2.4e8; nodeCap = 500000; }
  // Deterministic multi-attempt driver: if one search strategy burns
  // its share of the work budget without solving, the next attempt
  // starts again from the propagated root with a different strategy.
  const attempts = P.cells <= 1300
    ? [{ style: "confident", lineCap: 40, probeDepth: 99, bpEvery: 1, bpRounds: 2, seed: 0, frac: 1 }]
    : [
        { style: "confident", lineCap: 64, probeDepth: 3, bpEvery: 5, bpRounds: 2, seed: 0, frac: 0.5 },
        { style: "confident", lineCap: 40, probeDepth: -1, bpEvery: 1, bpRounds: 2, seed: 0, frac: 0.3 },
        { style: "confident", lineCap: 40, probeDepth: 99, bpEvery: 1, bpRounds: 2, seed: 0, frac: 0.2 },
      ];
  for (const att of attempts) {
    const bud = { work: 0, cap: cap * att.frac, nodes: 0, nodeCap };
    const S = cloneState(fb);
    let sol = null;
    try {
      sol = search(P, S, bud, 0, att, att.bpEvery);
    } catch (e) {
      if (e !== BUDGET) throw e;
    }
    if (sol) return sol.g;
  }
  return fallback;
}

function main() {
  const entries = readdirSync(IN_ROOT, { withFileTypes: true });
  const ids = entries
    .filter((e) => e.isDirectory())
    .map((e) => e.name)
    .sort();
  for (const id of ids) {
    const P = loadPuzzle(join(IN_ROOT, id, "puzzle.txt"));
    const g = solvePuzzle(P);
    const dir = join(OUT_ROOT, id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, "solution.txt"), gridToText(P, g));
  }
}

main();
