// Original nonogram solver v2 (written from scratch for this entry).
// v2 changes vs v1: LNS with incremental distance maintenance and seeded
// continuation restarts; an exact bounded flip search (flipSearch2) over the
// best complete candidate (branch on the broken line with the fewest
// placements within dist+slack flips, total-cost excursion bound, flip
// budget, transposition table); probing skipped when the free region is
// large (measured useless there in v1); larger per-puzzle work budgets for
// the big tier, all charged to one global account.
// Method: exact line solving by automaton DP (forward/backward reachability
// over block placements), queue-driven row/column propagation to a fixpoint,
// root probing (failed-literal checks), then depth-first search that branches
// on whole-line placements for nearly-decided lines and on single cells
// otherwise, with propagation at every node.
// All limits are deterministic work budgets (line-DP evaluations and search
// nodes counted, never the clock), so two runs produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// ---------- line automaton ----------
function makeLine(clues, n, isRow, index, offset, step) {
  const k = clues.length;
  // states: B_b (b=0..k) id=b ; C_b (b=0..k-1) id=k+1+b ; I_{b,r} after that
  const inId = [];
  let S = k + 1 + k;
  for (let b = 0; b < k; b++) {
    inId.push([]);
    for (let r = 1; r < clues[b]; r++) { inId[b][r] = S++; }
  }
  const tF = new Int16Array(S).fill(-1);
  const tE = new Int16Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let b = 0; b <= k; b++) {
    tE[b] = b; // B_b on empty stays
    if (b < k) tF[b] = clues[b] === 1 ? (k + 1 + b) : inId[b][1];
  }
  accept[k] = 1; // B_k
  for (let b = 0; b < k; b++) {
    const c = k + 1 + b;
    tE[c] = b + 1; // C_b on empty -> B_{b+1}
    if (b === k - 1) accept[c] = 1;
    for (let r = 1; r < clues[b]; r++) {
      const id = inId[b][r];
      tF[id] = (r + 1 === clues[b]) ? c : inId[b][r + 1];
    }
  }
  return {
    clues, n, isRow, index, offset, step, S, tF, tE, accept,
    fwd: new Uint8Array((n + 1) * S), bwd: new Uint8Array((n + 1) * S),
    fwdC: new Float64Array((n + 1) * S), bwdC: new Float64Array((n + 1) * S),
    frac: new Float64Array(n),
    msg: new Float64Array(n),
    dpC: new Float64Array((n + 1) * S), dpChoice: new Int8Array((n + 1) * S),
    distCur: new Float64Array(S), distNxt: new Float64Array(S),
  };
}

// Run the DP for one line against grid; returns deductions [[cellIdx, val]...]
// or null on contradiction. work counter incremented by caller.
function lineSolve(line, grid) {
  const { n, S, tF, tE, accept, fwd, bwd, offset, step } = line;
  fwd.fill(0); bwd.fill(0);
  fwd[0] = 1; // B_0 = state 0
  for (let i = 0; i < n; i++) {
    const cell = grid[offset + i * step];
    const base = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (cell !== EMPTY && tF[s] >= 0) fwd[nxt + tF[s]] = 1;
      if (cell !== FILLED && tE[s] >= 0) fwd[nxt + tE[s]] = 1;
    }
  }
  const nb = n * S;
  for (let s = 0; s < S; s++) if (accept[s]) bwd[nb + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const cell = grid[offset + i * step];
    const base = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (cell !== EMPTY && tF[s] >= 0 && bwd[nxt + tF[s]]) { bwd[base + s] = 1; continue; }
      if (cell !== FILLED && tE[s] >= 0 && bwd[nxt + tE[s]]) bwd[base + s] = 1;
    }
  }
  let ded = null;
  for (let i = 0; i < n; i++) {
    const gi = offset + i * step;
    const cell = grid[gi];
    const base = i * S, nxt = (i + 1) * S;
    let canF = 0, canE = 0;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (tF[s] >= 0 && bwd[nxt + tF[s]]) canF = 1;
      if (tE[s] >= 0 && bwd[nxt + tE[s]]) canE = 1;
      if (canF && canE) break;
    }
    if (!canF && !canE) return null;
    if (cell === UNKNOWN && canF !== canE) {
      if (!ded) ded = [];
      ded.push(gi, canF ? FILLED : EMPTY);
    }
    if (cell === FILLED && !canF) return null;
    if (cell === EMPTY && !canE) return null;
  }
  return ded || [];
}

// Counting DP: number of placements of the line consistent with the grid,
// and for each cell the fraction of those placements that fill it.
// Fills line.frac and returns the total placement count (>0 if consistent).
function countLine(line, grid) {
  const { n, S, tF, tE, accept, fwdC, bwdC, offset, step } = line;
  fwdC.fill(0); bwdC.fill(0);
  fwdC[0] = 1;
  for (let i = 0; i < n; i++) {
    const cell = grid[offset + i * step];
    const base = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const v = fwdC[base + s];
      if (!v) continue;
      if (cell !== EMPTY && tF[s] >= 0) fwdC[nxt + tF[s]] += v;
      if (cell !== FILLED && tE[s] >= 0) fwdC[nxt + tE[s]] += v;
    }
  }
  const nb = n * S;
  let total = 0;
  for (let s = 0; s < S; s++) if (accept[s]) { bwdC[nb + s] = 1; total += fwdC[nb + s]; }
  for (let i = n - 1; i >= 0; i--) {
    const cell = grid[offset + i * step];
    const base = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let acc = 0;
      if (cell !== EMPTY && tF[s] >= 0) acc += bwdC[nxt + tF[s]];
      if (cell !== FILLED && tE[s] >= 0) acc += bwdC[nxt + tE[s]];
      bwdC[base + s] = acc;
    }
  }
  for (let i = 0; i < n; i++) {
    const base = i * S, nxt = (i + 1) * S;
    let f = 0;
    for (let s = 0; s < S; s++) {
      const v = fwdC[base + s];
      if (v && tF[s] >= 0) f += v * bwdC[nxt + tF[s]];
    }
    line.frac[i] = total > 0 ? f / total : 0;
  }
  return total;
}

// ---------- puzzle ----------
class Puzzle {
  constructor(W, H, rowClues, colClues) {
    this.W = W; this.H = H;
    this.lines = [];
    this.rowLines = []; this.colLines = [];
    for (let y = 0; y < H; y++) {
      const l = makeLine(rowClues[y], W, true, y, y * W, 1);
      this.rowLines.push(l); this.lines.push(l);
    }
    for (let x = 0; x < W; x++) {
      const l = makeLine(colClues[x], H, false, x, x, W);
      this.colLines.push(l); this.lines.push(l);
    }
    this.work = 0;       // line-DP evaluations
    this.nodes = 0;      // search nodes
    this.workLimit = Infinity;
    this.nodeLimit = Infinity;
  }
  // propagate grid from a set of initially dirty lines; false = contradiction.
  // Throws 'budget' when the work limit is exceeded.
  propagate(grid, dirty) {
    const inQ = new Uint8Array(this.lines.length);
    const queue = [];
    for (const l of dirty) {
      const id = l.isRow ? l.index : this.H + l.index;
      if (!inQ[id]) { inQ[id] = 1; queue.push(l); }
    }
    let head = 0;
    while (head < queue.length) {
      const line = queue[head++];
      const lid = line.isRow ? line.index : this.H + line.index;
      inQ[lid] = 0;
      if (++this.work > (this.workCap || this.workLimit)) throw 'budget';
      const ded = lineSolve(line, grid);
      if (ded === null) return false;
      for (let i = 0; i < ded.length; i += 2) {
        const gi = ded[i], val = ded[i + 1];
        if (grid[gi] !== UNKNOWN) continue;
        grid[gi] = val;
        const perp = line.isRow ? this.colLines[gi % this.W] : this.rowLines[(gi / this.W) | 0];
        const pid = perp.isRow ? perp.index : this.H + perp.index;
        if (!inQ[pid]) { inQ[pid] = 1; queue.push(perp); }
      }
    }
    return true;
  }
  unknownCount(grid) {
    let c = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) c++;
    return c;
  }
  lineUnknowns(line, grid) {
    let c = 0;
    for (let i = 0; i < line.n; i++) if (grid[line.offset + i * line.step] === UNKNOWN) c++;
    return c;
  }
}

// Enumerate placements of a line consistent with known cells, up to cap.
// Returns array of Int8Array patterns (FILLED/EMPTY per cell).
function enumeratePlacements(line, grid, cap, puz) {
  const { clues, n } = line;
  const cells = new Int8Array(n);
  for (let i = 0; i < n; i++) cells[i] = grid[line.offset + i * line.step];
  const out = [];
  const pat = new Int8Array(n).fill(EMPTY);
  const k = clues.length;
  // suffix minimum length from block b (incl. separators)
  const suf = new Int32Array(k + 1);
  for (let b = k - 1; b >= 0; b--) suf[b] = suf[b + 1] + clues[b] + (b + 1 < k ? 1 : 0);
  function rec(b, start) {
    if (puz) puz.work++;
    if (out.length >= cap) return;
    if (b === k) {
      for (let i = start; i < n; i++) if (cells[i] === FILLED) return;
      out.push(Int8Array.from(pat));
      return;
    }
    const len = clues[b];
    const maxStart = n - suf[b];
    for (let s = start; s <= maxStart; s++) {
      // gap cells [start..s) must not hold a known FILLED (they are EMPTY in pat already)
      let bad = false;
      for (let i = start; i < s; i++) if (cells[i] === FILLED) { bad = true; break; }
      if (bad) break; // moving s further only grows the gap
      for (let i = s; i < s + len; i++) if (cells[i] === EMPTY) { bad = true; break; }
      if (!bad && s + len < n && cells[s + len] === FILLED) bad = true;
      if (!bad) {
        for (let i = s; i < s + len; i++) pat[i] = FILLED;
        rec(b + 1, s + len + 1);
        for (let i = s; i < s + len; i++) pat[i] = EMPTY;
      }
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out;
}

// ---------- belief propagation ----------
// Weighted counting DP over a line's automaton: with per-cell cavity weights
// wF/wE, fills line.msg[i] = probability that cell i is filled, under the
// distribution over this line's placements weighted by the cavity weights.
function factorMsg(line, grid, wF, wE) {
  const { n, S, tF, tE, accept, fwdC, bwdC, offset, step } = line;
  const fwd = fwdC, bwd = bwdC;
  fwd.fill(0); fwd[0] = 1;
  for (let i = 0; i < n; i++) {
    const cell = grid[offset + i * step];
    const wf = cell === EMPTY ? 0 : wF[i], we = cell === FILLED ? 0 : wE[i];
    const base = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const v = fwd[base + s];
      if (!v) continue;
      if (tF[s] >= 0) fwd[nxt + tF[s]] += v * wf;
      if (tE[s] >= 0) fwd[nxt + tE[s]] += v * we;
    }
    let mx = 0;
    for (let s = 0; s < S; s++) if (fwd[nxt + s] > mx) mx = fwd[nxt + s];
    if (mx > 0) for (let s = 0; s < S; s++) fwd[nxt + s] /= mx;
  }
  bwd.fill(0);
  for (let s = 0; s < S; s++) if (accept[s]) bwd[n * S + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const cell = grid[offset + i * step];
    const wf = cell === EMPTY ? 0 : wF[i], we = cell === FILLED ? 0 : wE[i];
    const base = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let a = 0;
      if (tF[s] >= 0) a += bwd[nxt + tF[s]] * wf;
      if (tE[s] >= 0) a += bwd[nxt + tE[s]] * we;
      bwd[base + s] = a;
    }
    let mx = 0;
    for (let s = 0; s < S; s++) if (bwd[base + s] > mx) mx = bwd[base + s];
    if (mx > 0) for (let s = 0; s < S; s++) bwd[base + s] /= mx;
  }
  for (let i = 0; i < n; i++) {
    const cell = grid[offset + i * step];
    if (cell === FILLED) { line.msg[i] = 1; continue; }
    if (cell === EMPTY) { line.msg[i] = 0; continue; }
    const base = i * S, nxt = (i + 1) * S;
    let f = 0, e = 0;
    for (let s = 0; s < S; s++) {
      const v = fwd[base + s];
      if (!v) continue;
      if (tF[s] >= 0) f += v * bwd[nxt + tF[s]];
      if (tE[s] >= 0) e += v * bwd[nxt + tE[s]];
    }
    line.msg[i] = (f + e) > 0 ? f / (f + e) : 0.5;
  }
}

// Loopy BP over row/column factors. Returns per-cell belief P(filled).
// Deterministic: fixed sweep order, fixed damping, convergence tested on the
// beliefs themselves (a function of the puzzle, not of the environment).
function bpBeliefs(puz, grid, maxIter, jitterSeed) {
  const { W, H } = puz;
  const N = W * H;
  const rMsg = new Float64Array(N).fill(0.5);
  const cMsg = new Float64Array(N).fill(0.5);
  const belief = new Float64Array(N).fill(0.5);
  const wF = new Float64Array(Math.max(W, H));
  const wE = new Float64Array(Math.max(W, H));
  const DAMP = 0.5;
  const jrng = jitterSeed ? makeRng(jitterSeed) : null;
  for (let i = 0; i < N; i++) {
    if (grid[i] === FILLED) { rMsg[i] = 1; cMsg[i] = 1; belief[i] = 1; }
    else if (grid[i] === EMPTY) { rMsg[i] = 0; cMsg[i] = 0; belief[i] = 0; }
    else if (jrng) {
      const j = 0.5 + (jrng() - 0.5) * 0.44;
      rMsg[i] = j; cMsg[i] = 1 - j; belief[i] = j;
    }
  }
  for (let iter = 0; iter < maxIter; iter++) {
    for (const l of puz.rowLines) {
      for (let i = 0; i < l.n; i++) { const m = cMsg[l.offset + i * l.step]; wF[i] = m; wE[i] = 1 - m; }
      factorMsg(l, grid, wF, wE);
      for (let i = 0; i < l.n; i++) {
        const gi = l.offset + i * l.step;
        if (grid[gi] === UNKNOWN) rMsg[gi] = DAMP * rMsg[gi] + (1 - DAMP) * l.msg[i];
      }
    }
    for (const l of puz.colLines) {
      for (let i = 0; i < l.n; i++) { const m = rMsg[l.offset + i * l.step]; wF[i] = m; wE[i] = 1 - m; }
      factorMsg(l, grid, wF, wE);
      for (let i = 0; i < l.n; i++) {
        const gi = l.offset + i * l.step;
        if (grid[gi] === UNKNOWN) cMsg[gi] = DAMP * cMsg[gi] + (1 - DAMP) * l.msg[i];
      }
    }
    let maxDelta = 0;
    for (let i = 0; i < N; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const a = rMsg[i], b = cMsg[i];
      const bel = (a * b) / (a * b + (1 - a) * (1 - b) + 1e-300);
      const d = Math.abs(bel - belief[i]);
      if (d > maxDelta) maxDelta = d;
      belief[i] = bel;
    }
    puz.bpIters = iter + 1;
    puz.bpSweeps = (puz.bpSweeps || 0) + 2;
    if (maxDelta < 0.0005) break;
  }
  return belief;
}

// ---------- large-neighbourhood search on a complete grid ----------
// Line distance: min number of cell flips turning the line into a valid one.
function lineDist(line, grid) {
  const { n, S, tF, tE, accept, distCur, distNxt, offset, step } = line;
  const INF = 1e9;
  const cur = distCur, nxt = distNxt;
  cur.fill(INF); cur[0] = 0;
  for (let i = 0; i < n; i++) {
    nxt.fill(INF);
    const isF = grid[offset + i * step] === FILLED;
    for (let s = 0; s < S; s++) {
      const v = cur[s];
      if (v >= INF) continue;
      const tf = tF[s], te = tE[s];
      if (tf >= 0) { const c = v + (isF ? 0 : 1); if (c < nxt[tf]) nxt[tf] = c; }
      if (te >= 0) { const c = v + (isF ? 1 : 0); if (c < nxt[te]) nxt[te] = c; }
    }
    for (let s = 0; s < S; s++) cur[s] = nxt[s];
  }
  let best = INF;
  for (let s = 0; s < S; s++) if (accept[s] && cur[s] < best) best = cur[s];
  return best;
}

// Cheapest valid placement of a line under per-cell costs; returns pattern.
function bestPlacement(line, costF, costE) {
  const { n, S, tF, tE, accept, dpC, dpChoice } = line;
  const INF = 1e9;
  const dp = dpC;
  dp.fill(INF); dp[0] = 0;
  for (let i = 0; i < n; i++) {
    const base = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const v = dp[base + s];
      if (v >= INF) continue;
      if (tF[s] >= 0) { const c = v + costF[i]; if (c < dp[nxt + tF[s]]) { dp[nxt + tF[s]] = c; dpChoice[nxt + tF[s]] = 1; } }
      if (tE[s] >= 0) { const c = v + costE[i]; if (c < dp[nxt + tE[s]]) { dp[nxt + tE[s]] = c; dpChoice[nxt + tE[s]] = 2; } }
    }
  }
  let bestS = -1, bestV = INF;
  for (let s = 0; s < S; s++) if (accept[s] && dp[n * S + s] < bestV) { bestV = dp[n * S + s]; bestS = s; }
  const pat = new Int8Array(n);
  let s = bestS;
  for (let i = n - 1; i >= 0; i--) {
    const ch = dpChoice[(i + 1) * S + s];
    pat[i] = ch === 1 ? FILLED : EMPTY;
    for (let q = 0; q < S; q++) {
      const t = ch === 1 ? tF[q] : tE[q];
      if (t === s && dp[i * S + q] < INF && Math.abs(dp[i * S + q] + (ch === 1 ? costF[i] : costE[i]) - dp[(i + 1) * S + s]) < 1e-9) { s = q; break; }
    }
  }
  return pat;
}

// Descent by optimal single-line re-placement, with seeded perturbations.
// Deterministic: budgets count line moves and perturbations, never time.
function lnsImprove(puz, start, moveBudget, rng, attemptBudget) {
  const { W, H } = puz;
  const grid = Int8Array.from(start);
  const rowCost = new Float64Array(H), colCost = new Float64Array(W);
  let total = 0;
  for (let y = 0; y < H; y++) { rowCost[y] = lineDist(puz.rowLines[y], grid); total += rowCost[y]; }
  for (let x = 0; x < W; x++) { colCost[x] = lineDist(puz.colLines[x], grid); total += colCost[x]; }
  let best = Int8Array.from(grid), bestTotal = total;
  const costF = new Float64Array(Math.max(W, H)), costE = new Float64Array(Math.max(W, H));
  let moves = 0, sideways = 0, perturbs = 0, attempts = 0;
  // Incremental refresh: recompute distances only for the lines through the
  // given changed cells (exact: other lines' distances cannot change).
  const refreshCells = (cells) => {
    const rowsSeen = new Set(), colsSeen = new Set();
    for (const gi of cells) { rowsSeen.add((gi / W) | 0); colsSeen.add(gi % W); }
    for (const y of rowsSeen) { const nd = lineDist(puz.rowLines[y], grid); total += nd - rowCost[y]; rowCost[y] = nd; }
    for (const x of colsSeen) { const nd = lineDist(puz.colLines[x], grid); total += nd - colCost[x]; colCost[x] = nd; }
  };
  const refresh = () => {
    total = 0;
    for (let y = 0; y < H; y++) { rowCost[y] = lineDist(puz.rowLines[y], grid); total += rowCost[y]; }
    for (let x = 0; x < W; x++) { colCost[x] = lineDist(puz.colLines[x], grid); total += colCost[x]; }
  };
  while (total > 0 && moves < moveBudget && (attemptBudget === undefined || attempts <= attemptBudget)) {
    let improved = false;
    const order = [];
    for (let y = 0; y < H; y++) if (rowCost[y] > 0) order.push([true, y]);
    for (let x = 0; x < W; x++) if (colCost[x] > 0) order.push([false, x]);
    for (let i = order.length - 1; i > 0; i--) { const j = (rng() * (i + 1)) | 0; const t = order[i]; order[i] = order[j]; order[j] = t; }
    for (const [isRow, li] of order) {
      if (total === 0 || moves >= moveBudget) break;
      if (attemptBudget !== undefined && ++attempts > attemptBudget) break;
      puz.lnsAttempts = (puz.lnsAttempts || 0) + 1;
      const line = isRow ? puz.rowLines[li] : puz.colLines[li];
      const n = line.n, off = line.offset, stp = line.step;
      const perpCosts = isRow ? colCost : rowCost;
      let perpSum = 0;
      for (let i = 0; i < n; i++) {
        const gi = off + i * stp;
        const cur = grid[gi];
        const pIdx = isRow ? gi % W : (gi / W) | 0;
        const pLine = isRow ? puz.colLines[pIdx] : puz.rowLines[pIdx];
        grid[gi] = cur === FILLED ? EMPTY : FILLED;
        const alt = lineDist(pLine, grid);
        grid[gi] = cur;
        if (cur === FILLED) { costF[i] = perpCosts[pIdx]; costE[i] = alt; }
        else { costE[i] = perpCosts[pIdx]; costF[i] = alt; }
        perpSum += perpCosts[pIdx];
      }
      const pat = bestPlacement(line, costF, costE);
      let newPerp = 0;
      for (let i = 0; i < n; i++) newPerp += pat[i] === FILLED ? costF[i] : costE[i];
      const lineCostNow = isRow ? rowCost[li] : colCost[li];
      const delta = newPerp - perpSum - lineCostNow;
      if (delta < 0 || (delta === 0 && sideways < 40)) {
        const changedCells = [];
        for (let i = 0; i < n; i++) { const gi = off + i * stp; if (grid[gi] !== pat[i]) { grid[gi] = pat[i]; changedCells.push(gi); } }
        if (!changedCells.length) continue;
        moves++;
        if (delta === 0) sideways++; else sideways = 0;
        if (isRow) { total -= rowCost[li]; rowCost[li] = 0; } else { total -= colCost[li]; colCost[li] = 0; }
        refreshCells(changedCells);
        improved = true;
        if (total < bestTotal) { bestTotal = total; best = Int8Array.from(grid); }
      }
    }
    if (!improved && total > 0) {
      if (++perturbs > 24) break;
      if (attemptBudget !== undefined && attempts > attemptBudget) break;
      grid.set(best);
      refresh();
      const badCells = [];
      for (let y = 0; y < H; y++) if (rowCost[y] > 0) for (let x = 0; x < W; x++) badCells.push(y * W + x);
      for (let x = 0; x < W; x++) if (colCost[x] > 0) for (let y = 0; y < H; y++) badCells.push(y * W + x);
      if (!badCells.length) break;
      const flips = 3 + ((rng() * 5) | 0);
      const flipped = [];
      for (let f = 0; f < flips; f++) {
        const gi = badCells[(rng() * badCells.length) | 0];
        grid[gi] = grid[gi] === FILLED ? EMPTY : FILLED;
        flipped.push(gi);
      }
      refreshCells(flipped);
      sideways = 0;
    }
  }
  puz.lnsMoves = (puz.lnsMoves || 0) + moves + perturbs;
  return { grid: best, cost: bestTotal };
}


// ---- exact bounded-flip search over a complete candidate grid ----
// placements of `line` within Hamming distance dmax of cur[] (FILLED/EMPTY)
function placementsWithin(line, cur, dmax, cap) {
  const { clues, n } = line;
  const out = [];
  const pat = new Int8Array(n).fill(EMPTY);
  const k = clues.length;
  const suf = new Int32Array(k + 1);
  for (let b = k - 1; b >= 0; b--) suf[b] = suf[b + 1] + clues[b] + (b + 1 < k ? 1 : 0);
  const filledSuffix = new Int32Array(n + 1);
  for (let i = n - 1; i >= 0; i--) filledSuffix[i] = filledSuffix[i + 1] + (cur[i] === FILLED ? 1 : 0);
  const filledPrefix = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) filledPrefix[i + 1] = filledPrefix[i] + (cur[i] === FILLED ? 1 : 0);
  function rec(b, start, flips) {
    if (out.length >= cap) return;
    if (b === k) {
      const f = flips + (start <= n ? filledSuffix[start] : 0);
      if (f <= dmax) out.push({ pat: Int8Array.from(pat), cost: f });
      return;
    }
    if (flips > dmax) return;
    const len = clues[b], maxStart = n - suf[b];
    for (let s = start; s <= maxStart; s++) {
      const gapFlips = filledPrefix[s] - filledPrefix[start];
      let blockFlips = 0;
      for (let i = s; i < s + len; i++) if (cur[i] !== FILLED) blockFlips++;
      const sep = (s + len < n && cur[s + len] === FILLED) ? 1 : 0;
      const nf = flips + gapFlips + blockFlips + sep;
      if (nf <= dmax) {
        for (let i = s; i < s + len; i++) pat[i] = FILLED;
        rec(b + 1, s + len + 1, nf);
        for (let i = s; i < s + len; i++) pat[i] = EMPTY;
      }
      if (out.length >= cap) return;
    }
  }
  rec(0, 0, 0);
  return out;
}

// ---- flip search v2: exact bounded search over complete grids ----
// State: complete grid, rowDist/colDist maintained incrementally.
// Branch: broken line with the fewest placements within (dist+slack)
// (enumeration capped). Prune: total lineDist above an excursion bound B,
// total flips above T, and a transposition table keyed by the set of cells
// differing from the start grid (revisited with >= flips is pruned).
function flipSearch2(puz, cand, pref, nodeBudget, slack, flipBudget, boundExtra, capEnum) {
  const { W, H } = puz;
  const grid = Int8Array.from(cand);
  const start = Int8Array.from(cand);
  const rowDist = new Int32Array(H), colDist = new Int32Array(W);
  let total = 0;
  for (let y = 0; y < H; y++) { rowDist[y] = lineDist(puz.rowLines[y], grid); total += rowDist[y]; }
  for (let x = 0; x < W; x++) { colDist[x] = lineDist(puz.colLines[x], grid); total += colDist[x]; }
  const B = total + boundExtra;
  let nodes = 0, hit = false;
  const tt = new Map();
  const diffList = []; // cells currently differing from start
  const inDiff = new Uint8Array(W * H);
  const cur = new Int8Array(Math.max(W, H));
  function keyOf() {
    // sorted diff indices joined; diffList maintained unsorted, sort a copy
    if (diffList.length > 60) return null; // too big to key cheaply; skip TT
    const a = diffList.slice().sort((x, y) => x - y);
    return a.join(',');
  }
  function dfs(flipsUsed) {
    if (total === 0) return true;
    if (hit) return false;
    if (++nodes > nodeBudget || puz.work > (puz.workCap || puz.workLimit)) { hit = true; return false; }
    if (total > B || flipsUsed > flipBudget) return false;
    const key = keyOf();
    if (key !== null) {
      const seen = tt.get(key);
      if (seen !== undefined && seen <= flipsUsed) return false;
      tt.set(key, flipsUsed);
    }
    // choose broken line: enumerate each broken line's placements with a
    // small cap; pick the line with the fewest (forced if 1)
    let chosen = null;
    for (let pass = 0; pass < 2 && !chosen; pass++) {
      for (let y = 0; y < H; y++) {
        if (rowDist[y] === 0) continue;
        const line = puz.rowLines[y];
        for (let i = 0; i < line.n; i++) cur[i] = grid[line.offset + i * line.step];
        const pls = placementsWithin(line, cur.subarray(0, line.n), Math.min(rowDist[y] + slack, flipBudget - flipsUsed), capEnum);
        if (pls.length === 0) return false; // this line cannot be fixed within bounds -> dead
        if (!chosen || pls.length < chosen.pls.length) chosen = { isRow: true, li: y, line, pls, dist: rowDist[y] };
        if (pls.length === 1) break;
      }
      if (chosen && chosen.pls.length === 1) break;
      for (let x = 0; x < W; x++) {
        if (colDist[x] === 0) continue;
        const line = puz.colLines[x];
        for (let i = 0; i < line.n; i++) cur[i] = grid[line.offset + i * line.step];
        const pls = placementsWithin(line, cur.subarray(0, line.n), Math.min(colDist[x] + slack, flipBudget - flipsUsed), capEnum);
        if (pls.length === 0) return false;
        if (!chosen || pls.length < chosen.pls.length) chosen = { isRow: false, li: x, line, pls, dist: colDist[x] };
        if (pls.length === 1) break;
      }
    }
    if (!chosen) return total === 0;
    const { isRow, li, line, pls, dist } = chosen;
    const n = line.n, off = line.offset, stp = line.step;
    const scored = pls.map((p) => {
      let agree = 0;
      for (let i = 0; i < n; i++) { const gi = off + i * stp; if (p.pat[i] === pref[gi]) agree++; }
      return [p.cost, -agree, p.pat];
    });
    scored.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
    for (const [pcost, , pat] of scored) {
      if (flipsUsed + pcost > flipBudget) continue;
      const changed = [];
      for (let i = 0; i < n; i++) {
        const gi = off + i * stp;
        if (grid[gi] !== pat[i]) { changed.push(gi); grid[gi] = pat[i]; }
      }
      for (const gi of changed) {
        if (inDiff[gi]) { inDiff[gi] = 0; diffList.splice(diffList.indexOf(gi), 1); }
        else { inDiff[gi] = 1; diffList.push(gi); }
      }
      const savedTotal = total;
      if (isRow) { total -= rowDist[li]; rowDist[li] = 0; } else { total -= colDist[li]; colDist[li] = 0; }
      const touched = [], savedDist = [];
      for (const gi of changed) {
        const pi = isRow ? gi % W : (gi / W) | 0;
        if (!touched.includes(pi)) touched.push(pi);
      }
      for (const pi of touched) {
        const pl = isRow ? puz.colLines[pi] : puz.rowLines[pi];
        const old = isRow ? colDist[pi] : rowDist[pi];
        savedDist.push(old);
        const nd = lineDist(pl, grid);
        if (isRow) colDist[pi] = nd; else rowDist[pi] = nd;
        total += nd - old;
      }
      if (total <= B && dfs(flipsUsed + pcost)) return true;
      for (let t = 0; t < touched.length; t++) {
        const pi = touched[t];
        if (isRow) colDist[pi] = savedDist[t]; else rowDist[pi] = savedDist[t];
      }
      if (isRow) rowDist[li] = dist; else colDist[li] = dist;
      total = savedTotal;
      for (const gi of changed) {
        grid[gi] = grid[gi] === FILLED ? EMPTY : FILLED;
        if (inDiff[gi]) { inDiff[gi] = 0; diffList.splice(diffList.indexOf(gi), 1); }
        else { inDiff[gi] = 1; diffList.push(gi); }
      }
      if (hit) return false;
    }
    return false;
  }
  const ok = dfs(0);
  puz.flipNodes = (puz.flipNodes || 0) + nodes;
  flipSearch2.lastNodes = nodes;
  flipSearch2.lastHit = hit;
  flipSearch2.lastTT = tt.size;
  return ok ? grid : null;
}

// ---------- solver ----------
// Deterministic seeded PRNG (xoshiro-style LCG); the seed sequence is fixed
// in code, so restarts diversify the search without any environmental input.
function makeRng(seed) {
  let a = (seed >>> 0) || 1;
  return () => {
    a = (a * 1664525 + 1013904223) >>> 0;
    return a / 4294967296;
  };
}

function solvePuzzle(puz, opts) {
  const { W, H } = puz;
  puz.workLimit = opts.workLimit;
  const root = new Int8Array(W * H);
  let rootOk = true;
  try { rootOk = puz.propagate(root, puz.lines); }
  catch (e) { if (e !== 'budget') throw e; }
  if (!rootOk) return root;
  if (puz.unknownCount(root) === 0) return root;

  let bestPartial = root;
  let bestUnknown = puz.unknownCount(root);

  // DFS that branches on unknown cells in a fixed order, trying each cell's
  // preferred value first. Returns {sol} or {hit:true} when a budget ends it.
  function orderedDfs(startGrid, order, pref, nodeBudget) {
    let left = nodeBudget;
    let hit = false;
    function dfs(grid, dirty) {
      if (hit) return null;
      if (--left < 0 || puz.nodes >= opts.nodeLimit || puz.work > (puz.workCap || puz.workLimit)) { hit = true; return null; }
      puz.nodes++;
      let ok;
      try { ok = puz.propagate(grid, dirty); }
      catch (e) { if (e === 'budget') { hit = true; return null; } throw e; }
      if (!ok) return null;
      const unk = puz.unknownCount(grid);
      if (unk === 0) return grid;
      if (unk < bestUnknown) { bestUnknown = unk; bestPartial = grid; }
      let gi = -1;
      for (let oi = 0; oi < order.length; oi++) if (grid[order[oi]] === UNKNOWN) { gi = order[oi]; break; }
      if (gi < 0) return null;
      const y = (gi / W) | 0, x = gi % W;
      const first = pref[gi], second = first === FILLED ? EMPTY : FILLED;
      for (const val of [first, second]) {
        const copy = Int8Array.from(grid);
        copy[gi] = val;
        const r = dfs(copy, [puz.rowLines[y], puz.colLines[x]]);
        if (r) return r;
        if (hit) return null;
      }
      return null;
    }
    const sol = dfs(startGrid, puz.lines);
    return { sol, hit };
  }

  // DFS with dynamic branching: at each node pick the line with the fewest
  // unknowns and branch on its most BP/counting-confident unknown cell.
  function dynamicDfs(startGrid, pref, confArr, nodeBudget) {
    let left = nodeBudget;
    let hit = false;
    function dfs(grid, dirty) {
      if (hit) return null;
      if (--left < 0 || puz.nodes >= opts.nodeLimit || puz.work > (puz.workCap || puz.workLimit)) { hit = true; return null; }
      puz.nodes++;
      let ok;
      try { ok = puz.propagate(grid, dirty); }
      catch (e) { if (e === 'budget') { hit = true; return null; } throw e; }
      if (!ok) return null;
      const unk = puz.unknownCount(grid);
      if (unk === 0) return grid;
      if (unk < bestUnknown) { bestUnknown = unk; bestPartial = grid; }
      let bestLine = null, bestU = Infinity;
      for (const l of puz.lines) {
        const u = puz.lineUnknowns(l, grid);
        if (u > 0 && u < bestU) { bestU = u; bestLine = l; if (u === 1) break; }
      }
      if (bestU <= 14) {
        const placements = enumeratePlacements(bestLine, grid, 25);
        if (placements.length >= 2 && placements.length <= 24) {
          for (const pat of placements) {
            const copy = Int8Array.from(grid);
            const dirtySet = new Set([bestLine]);
            for (let i = 0; i < bestLine.n; i++) {
              const g2 = bestLine.offset + i * bestLine.step;
              if (copy[g2] === UNKNOWN) {
                copy[g2] = pat[i];
                dirtySet.add(bestLine.isRow ? puz.colLines[g2 % W] : puz.rowLines[(g2 / W) | 0]);
              }
            }
            const r = dfs(copy, [...dirtySet]);
            if (r) return r;
            if (hit) return null;
          }
          return null;
        }
      }
      let gi = -1, bestC = -1;
      for (let i = 0; i < bestLine.n; i++) {
        const g = bestLine.offset + i * bestLine.step;
        if (grid[g] === UNKNOWN && confArr[g] > bestC) { bestC = confArr[g]; gi = g; }
      }
      const y = (gi / W) | 0, x = gi % W;
      const first = pref[gi], second = first === FILLED ? EMPTY : FILLED;
      for (const val of [first, second]) {
        const copy = Int8Array.from(grid);
        copy[gi] = val;
        const r = dfs(copy, [puz.rowLines[y], puz.colLines[x]]);
        if (r) return r;
        if (hit) return null;
      }
      return null;
    }
    const sol = dfs(startGrid, puz.lines);
    return { sol, hit };
  }

  // Core DFS: branch on whole-line placements. At each node, among lines
  // with few unknowns, enumerate placements (capped) and branch on the line
  // with the fewest; placements are tried in BP-preference order. Falls back
  // to a single-cell branch when every line has too many placements.
  function coreDfs(startGrid, pref, confArr, nodeBudget) {
    let left = nodeBudget;
    let hit = false;
    function dfs(grid, dirty) {
      if (hit) return null;
      if (--left < 0 || puz.nodes >= opts.nodeLimit || puz.work > (puz.workCap || puz.workLimit)) { hit = true; return null; }
      puz.nodes++;
      let ok;
      try { ok = puz.propagate(grid, dirty); }
      catch (e) { if (e === 'budget') { hit = true; return null; } throw e; }
      if (!ok) return null;
      const unk = puz.unknownCount(grid);
      if (unk === 0) return grid;
      if (unk < bestUnknown) { bestUnknown = unk; bestPartial = grid; }
      let bestLine = null, bestPlacements = null, bestU = Infinity;
      for (const l of puz.lines) {
        const u = puz.lineUnknowns(l, grid);
        if (u === 0 || u > 22) continue;
        const pls = enumeratePlacements(l, grid, 160, puz);
        if (pls.length >= 2 && pls.length <= 159 && (!bestPlacements || pls.length < bestPlacements.length)) {
          bestLine = l; bestPlacements = pls;
          if (pls.length === 2) break;
        }
        if (u < bestU) bestU = u;
      }
      if (bestLine) {
        const scored = bestPlacements.map((pat) => {
          let s = 0;
          for (let i = 0; i < bestLine.n; i++) {
            const g = bestLine.offset + i * bestLine.step;
            if (grid[g] === UNKNOWN && pat[i] === pref[g]) s++;
          }
          return [s, pat];
        });
        scored.sort((a, b) => b[0] - a[0]);
        for (const [, pat] of scored) {
          const copy = Int8Array.from(grid);
          const dirtySet = new Set([bestLine]);
          for (let i = 0; i < bestLine.n; i++) {
            const g2 = bestLine.offset + i * bestLine.step;
            if (copy[g2] === UNKNOWN) {
              copy[g2] = pat[i];
              dirtySet.add(bestLine.isRow ? puz.colLines[g2 % W] : puz.rowLines[(g2 / W) | 0]);
            }
          }
          const r = dfs(copy, [...dirtySet]);
          if (r) return r;
          if (hit) return null;
        }
        return null;
      }
      // cell fallback on the line with fewest unknowns
      let line2 = null, u2 = Infinity;
      for (const l of puz.lines) {
        const u = puz.lineUnknowns(l, grid);
        if (u > 0 && u < u2) { u2 = u; line2 = l; if (u === 1) break; }
      }
      let gi = -1, bestC = -1;
      for (let i = 0; i < line2.n; i++) {
        const g = line2.offset + i * line2.step;
        if (grid[g] === UNKNOWN && confArr[g] > bestC) { bestC = confArr[g]; gi = g; }
      }
      const y = (gi / W) | 0, x = gi % W;
      const first = pref[gi], second = first === FILLED ? EMPTY : FILLED;
      for (const val of [first, second]) {
        const copy = Int8Array.from(grid);
        copy[gi] = val;
        const r = dfs(copy, [puz.rowLines[y], puz.colLines[x]]);
        if (r) return r;
        if (hit) return null;
      }
      return null;
    }
    const sol = dfs(startGrid, puz.lines);
    return { sol, hit };
  }

  // --- phase A: counting-guided order (first BP iteration, flat priors) ---
  const rootLogit = new Float64Array(W * H);
  for (const l of puz.lines) {
    countLine(l, root);
    for (let i = 0; i < l.n; i++) {
      const gi = l.offset + i * l.step;
      if (root[gi] !== UNKNOWN) continue;
      let f = l.frac[i];
      if (f < 1e-9) f = 1e-9; else if (f > 1 - 1e-9) f = 1 - 1e-9;
      rootLogit[gi] += Math.log(f / (1 - f));
    }
  }
  const prefA = new Int8Array(W * H);
  const orderA = [];
  for (let gi = 0; gi < W * H; gi++) {
    if (root[gi] !== UNKNOWN) { prefA[gi] = root[gi]; continue; }
    prefA[gi] = rootLogit[gi] >= 0 ? FILLED : EMPTY;
    orderA.push(gi);
  }
  orderA.sort((a, b) => Math.abs(rootLogit[b]) - Math.abs(rootLogit[a]) || a - b);
  {
    const r = orderedDfs(Int8Array.from(root), orderA, prefA, 500);
    if (r.sol) return r.sol;
  }

  // --- phase B: belief propagation + tiered freezing ---
  const area = W * H;
  const bpRuns = puz.bpRuns || 2;
  const runBeliefs = [];
  for (let r = 0; r < bpRuns; r++) {
    runBeliefs.push(bpBeliefs(puz, root, (area > 2000 ? 80 : 60), r === 0 ? 0 : 424243 + r * 131071));
  }
  const belief = new Float64Array(area);
  const conf = new Float64Array(area);       // min confidence across runs (with sign agreement)
  const prefB = new Int8Array(area);
  for (let i = 0; i < area; i++) {
    let logitSum = 0, sign = 0, minConf = 1, ok = true;
    for (const rb of runBeliefs) {
      let b = rb[i];
      if (b < 1e-9) b = 1e-9; else if (b > 1 - 1e-9) b = 1 - 1e-9;
      logitSum += Math.log(b / (1 - b));
      const s = rb[i] >= 0.5 ? 1 : -1;
      if (sign === 0) sign = s; else if (s !== sign) ok = false;
      const c = Math.abs(rb[i] - 0.5) * 2;
      if (c < minConf) minConf = c;
    }
    const avg = logitSum / bpRuns;
    belief[i] = 1 / (1 + Math.exp(-avg));
    prefB[i] = belief[i] >= 0.5 ? FILLED : EMPTY;
    conf[i] = ok ? minConf : 0;
  }
  // Rounded BP grid: if it is not already a solution, repair it exactly.
  // Every cell that differs from any nearby solution must touch a line the
  // rounded grid breaks (or be a cell BP was unsure about), so freeze the
  // rounded grid outside bad lines + unsure cells and search only there,
  // widening the free set if the search proves the freeze wrong.
  const rounded = new Int8Array(area);
  for (let i = 0; i < area; i++) rounded[i] = root[i] !== UNKNOWN ? root[i] : prefB[i];
  if (verify(puz, rounded)) return rounded;
  const lineBad = (line, grid) => {
    let run = 0, ci = 0;
    for (let i = 0; i <= line.n; i++) {
      const f = i < line.n && grid[line.offset + i * line.step] === FILLED;
      if (f) run++;
      else if (run > 0) { if (line.clues[ci] !== run) return true; ci++; run = 0; }
    }
    return ci !== line.clues.length;
  };

  // Probing with consensus on a mostly-fixed grid: trial each unknown cell
  // both ways under propagation; a contradicting value is excluded, and
  // cells both trials agree on are fixed. Repeats to a fixpoint or budget.
  function coreProbe(grid, maxPasses) {
    const g = Int8Array.from(grid);
    for (let pass = 0; pass < maxPasses; pass++) {
      let changed = false;
      for (let gi = 0; gi < g.length; gi++) {
        if (g[gi] !== UNKNOWN) continue;
        const y = (gi / W) | 0, x = gi % W;
        const trials = [];
        for (const val of [FILLED, EMPTY]) {
          const copy = Int8Array.from(g);
          copy[gi] = val;
          let ok;
          try { ok = puz.propagate(copy, [puz.rowLines[y], puz.colLines[x]]); }
          catch (e) { if (e === 'budget') return g; throw e; }
          trials.push(ok ? copy : null);
        }
        const a = trials[0], b = trials[1];
        if (!a && !b) return null;
        if (!a || !b) {
          const src2 = a || b;
          for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN && src2[i] !== UNKNOWN) { g[i] = src2[i]; changed = true; }
        } else {
          for (let i = 0; i < g.length; i++) {
            if (g[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) { g[i] = a[i]; changed = true; }
          }
        }
        if (puz.work > (puz.workCap || puz.workLimit)) return g;
      }
      let ok;
      try { ok = puz.propagate(g, puz.lines); }
      catch (e) { if (e === 'budget') return g; throw e; }
      if (!ok) return null;
      if (puz.unknownCount(g) === 0) return g;
      if (!changed) break;
    }
    return g;
  }
  function tryRepair(startGrid, pref) {
    const badRow = puz.rowLines.map((l) => lineBad(l, startGrid));
    const badCol = puz.colLines.map((l) => lineBad(l, startGrid));
    for (const widenConf of [0.85, 0.97, 1.01]) {
      if (puz.work >= puz.workLimit) break;
      const g = Int8Array.from(startGrid);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (root[i] !== UNKNOWN) continue;
        if (badRow[y] || badCol[x] || conf[i] < widenConf || switchCell[i]) g[i] = UNKNOWN;
        else g[i] = startGrid[i];
      }
      for (let i = 0; i < area; i++) if (root[i] !== UNKNOWN) g[i] = root[i];
      const frac = widenConf === 0.85 ? 0.3 : widenConf === 0.97 ? 0.55 : 1.0;
      puz.workCap = Math.min(Math.floor(puz.workLimit * 0.7), puz.work + Math.floor((puz.workLimit - puz.work) * frac) + 20000);
      const rc = coreDfs(g, pref, conf, 60000);
      if (rc.sol) { puz.workCap = puz.workLimit; return rc.sol; }
      if (!rc.hit) {
        const rd = dynamicDfs(g, pref, conf, 20000);
        if (rd.sol) { puz.workCap = puz.workLimit; return rd.sol; }
      }
    }
    puz.workCap = puz.workLimit;
    return null;
  }
  // Consolidated hard-puzzle pipeline: LNS-improve the rounded grid, build
  // ONE repair grid from the better of the two, probe it to a fixpoint, then
  // give the exact core search the whole remaining budget.
  {
    let bestGrid = rounded, bestCost = 0;
    for (const l of puz.lines) bestCost += lineDist(l, rounded);
    const bigTier = area > 2000;
    // First LNS run uses v1's exact parameters, so candA below is exactly
    // the candidate v1's repair pipeline saw.
    const lns = lnsImprove(puz, rounded, bigTier ? 80 : 55, makeRng(987654321));
    puz.lnsCost = lns.cost;
    if (lns.cost === 0 && verify(puz, lns.grid)) return lns.grid;
    if (lns.cost > 0 && lns.cost < bestCost) { bestGrid = lns.grid; bestCost = lns.cost; }
    const candA = bestGrid;
    const prefA = Int8Array.from(prefB);
    for (let i = 0; i < area; i++) if (root[i] === UNKNOWN) prefA[i] = candA[i];
    // Continuation restarts from the best grid with fresh seeds: a better
    // (lower line-distance) candidate for the flip finisher and for a
    // second repair attempt.
    if (bigTier && bestCost > 0) {
      for (let s = 0; s < 2; s++) {
        const l2 = lnsImprove(puz, bestGrid, 220, makeRng(7654321 + s * 999983), 500);
        if (l2.cost === 0 && verify(puz, l2.grid)) return l2.grid;
        if (l2.cost > 0 && l2.cost < bestCost) { bestGrid = l2.grid; bestCost = l2.cost; puz.lnsCost = l2.cost; }
        if (bestCost <= 2) break;
      }
    }
    const prefL = Int8Array.from(prefB);
    for (let i = 0; i < area; i++) if (root[i] === UNKNOWN) prefL[i] = bestGrid[i];

    const evidence = (cand) => {
      const badRow = puz.rowLines.map((l) => lineBad(l, cand));
      const badCol = puz.colLines.map((l) => lineBad(l, cand));
      const sw = new Uint8Array(area);
      for (let y = 0; y + 1 < H; y++) for (let x = 0; x + 1 < W; x++) {
        const a = cand[y * W + x], b = cand[y * W + x + 1];
        const c = cand[(y + 1) * W + x], d = cand[(y + 1) * W + x + 1];
        if (a === d && b === c && a !== b) {
          sw[y * W + x] = sw[y * W + x + 1] = 1;
          sw[(y + 1) * W + x] = sw[(y + 1) * W + x + 1] = 1;
        }
      }
      return { badRow, badCol, sw };
    };
    // One repair attempt over a candidate: v1's widen loop (freeze the
    // candidate outside its broken lines + low-confidence + switching
    // cells [+ an optional extra free mask], probe, exact core search,
    // widening the free set if the freeze proves wrong).
    function attemptRepair(cand, pref, extraFree) {
      const { badRow, badCol, sw } = evidence(cand);
      for (const widenConf of [0.97, 0.995, 1.01]) {
        if (puz.work >= puz.workLimit) break;
        const g = Int8Array.from(cand);
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (root[i] !== UNKNOWN) { g[i] = root[i]; continue; }
          if (badRow[y] || badCol[x] || conf[i] < widenConf || sw[i] || (extraFree && extraFree[i])) g[i] = UNKNOWN;
        }
        puz.workCap = Math.min(puz.workLimit, puz.work + Math.floor((puz.workLimit - puz.work) * 0.3) + 10000);
        const pg = coreProbe(g, 2);
        if (pg === null) { puz.workCap = puz.workLimit; continue; }
        if (puz.unknownCount(pg) === 0 && verify(puz, pg)) { puz.workCap = puz.workLimit; return pg; }
        puz.workCap = puz.workLimit;
        const rc = coreDfs(pg, pref, conf, 80000);
        if (rc.sol) return rc.sol;
        if (rc.hit) break;
        const rd = dynamicDfs(pg, pref, conf, 20000);
        if (rd.sol) return rd.sol;
        if (rd.hit) break;
      }
      return null;
    }
    // Attempt 1: v1's exact repair configuration.
    {
      const sol = attemptRepair(candA, prefA, null);
      if (sol) return sol;
    }
    // Flip finisher over the best (restarted) candidate: exhaustive at
    // slack <= 1, one wider attempt when the candidate is very close.
    // Bounded by node caps, not by puz.work, so it cannot starve phase C.
    if (bestCost > 0 && puz.work < puz.workLimit) {
      const attempts = [[0, 16, 2, 20000], [1, 24, 6, 20000]];
      if (bestCost <= 3) attempts.push([2, 36, 12, 12000]);
      for (const [sl, T, be, nb] of attempts) {
        const fs = flipSearch2(puz, bestGrid, prefL, nb, sl, T, be, 48);
        if (fs && verify(puz, fs)) return fs;
      }
    }
    // Attempt 2: repair from the restarted candidate, with the free set
    // unioned with attempt 1's evidence (broken lines of candA and every
    // cell the two candidates disagree on stay free).
    if (bestGrid !== candA && puz.work < puz.workLimit * 0.55) {
      const evA = evidence(candA);
      const extraFree = new Uint8Array(area);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (evA.badRow[y] || evA.badCol[x] || evA.sw[i] || candA[i] !== bestGrid[i]) extraFree[i] = 1;
      }
      const sol = attemptRepair(bestGrid, prefL, extraFree);
      if (sol) return sol;
    }
  }

  // --- phase C: counting-guided restarts with seeded jitter ---
  let budget = 1500;
  let restart = 0;
  const phaseCStart = puz.nodes;
  while (puz.nodes < opts.nodeLimit && puz.nodes - phaseCStart < 1400 && restart <= 24) {
    const rng = makeRng(0x9e3779b9 + restart * 7919);
    const jitter = restart === 0 ? 0 : 0.35 + 0.15 * (restart % 4);
    const score = new Float64Array(area);
    const order = [];
    for (let i = 0; i < area; i++) {
      if (root[i] !== UNKNOWN) continue;
      score[i] = Math.abs(rootLogit[i]) + (jitter > 0 ? rng() * jitter : 0);
      order.push(i);
    }
    order.sort((a, b) => score[b] - score[a] || a - b);
    const r = orderedDfs(Int8Array.from(root), order, prefA, Math.min(budget, opts.nodeLimit - puz.nodes));
    if (r.sol) return r.sol;
    restart++;
    budget = Math.min(budget * 3, 300000);
  }
  return bestPartial;
}

// Best-effort completion of a partial grid: per row, hit the clue's total
// filled count using still-unknown cells (keeps the answer well formed).
function completeGrid(puz, grid) {
  const { W, H } = puz;
  const out = Int8Array.from(grid);
  for (let y = 0; y < H; y++) {
    let need = 0, have = 0;
    for (const c of puz.rowLines[y].clues) need += c;
    for (let x = 0; x < W; x++) if (out[y * W + x] === FILLED) have++;
    for (let x = 0; x < W && have < need; x++) {
      if (out[y * W + x] === UNKNOWN) { out[y * W + x] = FILLED; have++; }
    }
    for (let x = 0; x < W; x++) if (out[y * W + x] === UNKNOWN) out[y * W + x] = EMPTY;
  }
  return out;
}

function verify(puz, grid) {
  const clueOf = (cells) => {
    const out = []; let run = 0;
    for (const c of cells) { if (c === FILLED) run++; else if (run) { out.push(run); run = 0; } }
    if (run) out.push(run);
    return out;
  };
  const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < puz.H; y++) {
    const cells = [];
    for (let x = 0; x < puz.W; x++) cells.push(grid[y * puz.W + x]);
    if (!eq(clueOf(cells), puz.rowLines[y].clues)) return false;
  }
  for (let x = 0; x < puz.W; x++) {
    const cells = [];
    for (let y = 0; y < puz.H; y++) cells.push(grid[y * puz.W + x]);
    if (!eq(clueOf(cells), puz.colLines[x].clues)) return false;
  }
  return true;
}

// ---------- main ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const jobs = [];
for (const id of ids) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  jobs.push({ id, W, H, rows, cols });
}
// cheap puzzles first; deterministic order (area, then id)
jobs.sort((a, b) => (a.W * a.H - b.W * b.H) || (a.id < b.id ? -1 : 1));

const GLOBAL_UNITS = 2300000;
let spentUnits = 0;
for (const job of jobs) {
  const puz = new Puzzle(job.W, job.H, job.rows, job.cols);
  const area = job.W * job.H;
  // deterministic work budgets, scaled by size, and bounded by a global
  // account shared by the whole set (charged in line-DP equivalents:
  // work + 380 per BP sweep + 180 per LNS move) so a run of pathological
  // puzzles early in the order cannot starve or overrun the set's wall
  const remaining = GLOBAL_UNITS - spentUnits;
  const opts = {
    workLimit: Math.max(55000, Math.min(50000 + area * 17, remaining)),
    nodeLimit: 4000 + area * 14,
  };

  let grid;
  try {
    grid = solvePuzzle(puz, opts);
  } catch (e) {
    // never let one puzzle take down the set: fall back to a well-formed grid
    grid = new Int8Array(area);
  }
  if (!verify(puz, grid)) grid = completeGrid(puz, grid);
  const rowsOut = [];
  for (let y = 0; y < job.H; y++) {
    let s = '';
    for (let x = 0; x < job.W; x++) s += grid[y * job.W + x] === FILLED ? '#' : '.';
    rowsOut.push(s);
  }
  mkdirSync(join(O, job.id), { recursive: true });
  writeFileSync(join(O, job.id, 'solution.txt'), rowsOut.join('\n') + '\n');
  spentUnits += puz.work + (puz.bpSweeps || 0) * 500 + (puz.lnsAttempts || 0) * 200 + (puz.flipNodes || 0) * 6;
  console.error(`${job.id} ${job.W}x${job.H} work=${puz.work} nodes=${puz.nodes} bp=${puz.bpIters || 0} lns=${puz.lnsCost === undefined ? '-' : puz.lnsCost} solved=${verify(puz, grid)} spent=${spentUnits}`);
}
