// Nonogram solver for make.fun bounty.
// Usage: node main.ts <set-dir>
// Input:  <set-dir>/<instance>/puzzle.txt  (W H, then H row clues, then W column clues;
//         each clue line: comma-separated run lengths, "0" = empty)
// Output: <set-dir>/<instance>/solution.txt ("#" filled, "." empty, one line per row)
// No dependencies, no network, no shell, deterministic. Erasable TypeScript only.
import { readdirSync, readFileSync, writeFileSync, statSync } from "node:fs";
import { join } from "node:path";

type Clue = number[];

const START = Date.now();
const TOTAL_LIMIT_MS = 55000;

function parsePuzzle(text: string): { w: number; h: number; rows: Clue[]; cols: Clue[] } {
  const lines = text.split(/\r?\n/).map((s) => s.trim()).filter((s) => s.length > 0);
  if (lines.length < 1) throw new Error("empty puzzle");
  const head = lines[0].split(/[\s,]+/).map(Number);
  const w = head[0];
  const h = head[1];
  if (!w || !h) throw new Error("bad dimensions: " + lines[0]);
  const parseClue = (s: string): Clue => {
    const t = s.trim();
    if (t === "0" || t === "") return [];
    return t.split(/[\s,]+/).filter(Boolean).map(Number);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let i = 0; i < h; i++) rows.push(parseClue(lines[1 + i] ?? "0"));
  for (let j = 0; j < w; j++) cols.push(parseClue(lines[1 + h + j] ?? "0"));
  return { w, h, rows, cols };
}

// Line solver via forward/backward DP over (position, runs placed).
// Returns forced values for the line (-1 unknown, 0 empty, 1 filled), or null on contradiction.
// known: Int8Array length n, values -1/0/1.
function solveLine(clues: Clue, known: Int8Array): Int8Array | null {
  const n = known.length;
  const k = clues.length;
  // prefix count of cells known empty (blocked for a run)
  const pref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + (known[i] === 0 ? 1 : 0);
  const runOk = (pos: number, r: number): boolean => {
    const L = clues[r];
    if (pos + L > n) return false;
    if (pref[pos + L] - pref[pos] !== 0) return false;
    if (pos + L < n && known[pos + L] === 1) return false;
    return true;
  };
  const targetPos = (pos: number, r: number): number => {
    const L = clues[r];
    return pos + L + (pos + L < n ? 1 : 0);
  };
  // f[pos][r], b[pos][r] as flat arrays indexed pos*(k+1)+r
  const W = k + 1;
  const f = new Uint8Array((n + 1) * W);
  const b = new Uint8Array((n + 1) * W);
  f[0 * W + 0] = 1;
  for (let pos = 0; pos < n; pos++) {
    for (let r = 0; r <= k; r++) {
      if (!f[pos * W + r]) continue;
      if (known[pos] !== 1) f[(pos + 1) * W + r] = 1; // empty
      if (r < k && runOk(pos, r)) f[targetPos(pos, r) * W + (r + 1)] = 1; // run
    }
  }
  if (!f[n * W + k]) return null;
  b[n * W + k] = 1;
  for (let pos = n - 1; pos >= 0; pos--) {
    for (let r = k; r >= 0; r--) {
      let ok = 0;
      if (known[pos] !== 1 && b[(pos + 1) * W + r]) ok = 1;
      if (!ok && r < k && runOk(pos, r) && b[targetPos(pos, r) * W + (r + 1)]) ok = 1;
      b[pos * W + r] = ok;
    }
  }
  // Also need backward for pos==n handled above; cells at pos n-1 etc. covered.
  const canFill = new Uint8Array(n);
  const canEmpty = new Uint8Array(n);
  for (let pos = 0; pos < n; pos++) {
    for (let r = 0; r <= k; r++) {
      if (f[pos * W + r] && known[pos] !== 1 && b[(pos + 1) * W + r]) canEmpty[pos] = 1;
      if (r < k && f[pos * W + r] && runOk(pos, r) && b[targetPos(pos, r) * W + (r + 1)]) {
        const L = clues[r];
        for (let i = pos; i < pos + L; i++) canFill[i] = 1;
        if (pos + L < n) canEmpty[pos + L] = 1; // separator cell
      }
    }
  }
  const out = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    if (!canFill[i] && !canEmpty[i]) return null;
    if (canFill[i] && !canEmpty[i]) out[i] = 1;
    else if (canEmpty[i] && !canFill[i]) out[i] = 0;
    else out[i] = -1;
  }
  return out;
}

class Solver {
  w: number;
  h: number;
  rows: Clue[];
  cols: Clue[];
  grid: Int8Array; // h*w, -1/0/1
  deadline: number;
  constructor(w: number, h: number, rows: Clue[], cols: Clue[], deadline: number) {
    this.w = w; this.h = h; this.rows = rows; this.cols = cols;
    this.grid = new Int8Array(w * h).fill(-1);
    this.deadline = deadline;
  }
  // Propagate with a work queue of dirty lines. Returns false on contradiction.
  propagate(): boolean {
    const rowQ: number[] = [];
    const colQ: number[] = [];
    let rowHead = 0;
    let colHead = 0;
    const inRowQ = new Uint8Array(this.h);
    const inColQ = new Uint8Array(this.w);
    for (let i = 0; i < this.h; i++) { rowQ.push(i); inRowQ[i] = 1; }
    for (let j = 0; j < this.w; j++) { colQ.push(j); inColQ[j] = 1; }
    const line = new Int8Array(Math.max(this.w, this.h));
    while (rowHead < rowQ.length || colHead < colQ.length) {
      // Process rows first, then cols, deterministically.
      while (rowHead < rowQ.length) {
        const r = rowQ[rowHead++];
        inRowQ[r] = 0;
        for (let j = 0; j < this.w; j++) line[j] = this.grid[r * this.w + j];
        const forced = solveLine(this.rows[r], line.subarray(0, this.w));
        if (!forced) return false;
        for (let j = 0; j < this.w; j++) {
          if (forced[j] !== -1 && this.grid[r * this.w + j] === -1) {
            this.grid[r * this.w + j] = forced[j];
            if (!inColQ[j]) { colQ.push(j); inColQ[j] = 1; }
          }
        }
      }
      while (colHead < colQ.length) {
        const c = colQ[colHead++];
        inColQ[c] = 0;
        for (let i = 0; i < this.h; i++) line[i] = this.grid[i * this.w + c];
        const forced = solveLine(this.cols[c], line.subarray(0, this.h));
        if (!forced) return false;
        for (let i = 0; i < this.h; i++) {
          if (forced[i] !== -1 && this.grid[i * this.w + c] === -1) {
            this.grid[i * this.w + c] = forced[i];
            if (!inRowQ[i]) { rowQ.push(i); inRowQ[i] = 1; }
          }
        }
      }
    }
    return true;
  }
  isSolved(): boolean {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === -1) return false;
    return true;
  }
  // Pick the unknown cell in the shortest (fewest unknowns) non-empty line.
  pickCell(): number {
    let bestIdx = -1;
    let bestScore = Infinity;
    for (let r = 0; r < this.h; r++) {
      let unk = 0; let first = -1;
      for (let j = 0; j < this.w; j++) {
        if (this.grid[r * this.w + j] === -1) { unk++; if (first < 0) first = r * this.w + j; }
      }
      if (unk > 0 && unk < bestScore) { bestScore = unk; bestIdx = first; }
    }
    for (let c = 0; c < this.w; c++) {
      let unk = 0; let first = -1;
      for (let i = 0; i < this.h; i++) {
        if (this.grid[i * this.w + c] === -1) { unk++; if (first < 0) first = i * this.w + c; }
      }
      if (unk > 0 && unk < bestScore) { bestScore = unk; bestIdx = first; }
    }
    return bestIdx;
  }
  // Enumerate all placements of a line consistent with known cells, up to cap.
  // Returns placements (full -1-free lines) or null if more than cap exist.
  enumeratePlacements(clues: Clue, known: Int8Array, cap: number): Int8Array[] | null {
    const n = known.length;
    const k = clues.length;
    const out: Int8Array[] = [];
    const cur = new Int8Array(n).fill(0);
    let over = false;
    let calls = 0;
    // Minimum cells still needed for runs r..k-1 (runs + mandatory separators).
    const minNeed = new Int32Array(k + 1);
    for (let r = k - 1; r >= 0; r--) minNeed[r] = minNeed[r + 1] + clues[r] + (r + 1 < k ? 1 : 0);
    const rec = (pos: number, r: number): void => {
      if (over) return;
      if (++calls > 30000) { over = true; return; } // treat as too many placements
      if (out.length > cap) { over = true; return; }
      if (pos + minNeed[r] > n) return; // remaining runs cannot fit
      if (r === k) {
        for (let i = pos; i < n; i++) if (known[i] === 1) return;
        out.push(cur.slice());
        return;
      }
      // Empty at pos
      if (pos < n && known[pos] !== 1) {
        cur[pos] = 0;
        rec(pos + 1, r);
        if (over) return;
      }
      // Run r at pos
      const L = clues[r];
      if (pos + L <= n) {
        let ok = true;
        for (let i = pos; i < pos + L; i++) if (known[i] === 0) { ok = false; break; }
        if (ok && (pos + L === n || known[pos + L] !== 1)) {
          const saved = cur.slice(pos, pos + L);
          for (let i = pos; i < pos + L; i++) cur[i] = 1;
          const next = pos + L + (pos + L < n ? 1 : 0);
          if (pos + L < n) cur[pos + L] = 0;
          rec(next, r + 1);
          for (let i = pos; i < pos + L; i++) cur[i] = saved[i - pos];
          if (pos + L < n) cur[pos + L] = 0;
        }
      }
    };
    rec(0, 0);
    return over ? null : out;
  }
  search(): boolean {
    if (!this.propagate()) return false;
    if (this.isSolved()) return true;
    if (Date.now() > this.deadline) return false;
    // Branch on the line (row or column) with fewest valid placements.
    const line = new Int8Array(Math.max(this.w, this.h));
    let bestKind = -1; // 0=row, 1=col
    let bestIdx = -1;
    let bestPlacements: Int8Array[] | null = null;
    let bestCount = Infinity;
    const CAP = 40;
    // Enumerate lines in order of fewest unknowns; stop once a low-branching line is found.
    const rowOrder: number[] = [];
    for (let r = 0; r < this.h; r++) {
      let unk = 0;
      for (let j = 0; j < this.w; j++) if (this.grid[r * this.w + j] === -1) unk++;
      if (unk > 0) rowOrder.push(r);
    }
    rowOrder.sort((a, b) => {
      let ua = 0, ub = 0;
      for (let j = 0; j < this.w; j++) { if (this.grid[a * this.w + j] === -1) ua++; if (this.grid[b * this.w + j] === -1) ub++; }
      return ua - ub;
    });
    for (const r of rowOrder) {
      for (let j = 0; j < this.w; j++) line[j] = this.grid[r * this.w + j];
      const p = this.enumeratePlacements(this.rows[r], line.subarray(0, this.w), CAP);
      if (p !== null && p.length < bestCount) { bestCount = p.length; bestKind = 0; bestIdx = r; bestPlacements = p; if (bestCount <= 3) break; }
    }
    if (bestCount > 3) {
      const colOrder: number[] = [];
      for (let c = 0; c < this.w; c++) {
        let unk = 0;
        for (let i = 0; i < this.h; i++) if (this.grid[i * this.w + c] === -1) unk++;
        if (unk > 0) colOrder.push(c);
      }
      colOrder.sort((a, b) => {
        let ua = 0, ub = 0;
        for (let i = 0; i < this.h; i++) { if (this.grid[i * this.w + a] === -1) ua++; if (this.grid[i * this.w + b] === -1) ub++; }
        return ua - ub;
      });
      for (const c of colOrder) {
        for (let i = 0; i < this.h; i++) line[i] = this.grid[i * this.w + c];
        const p = this.enumeratePlacements(this.cols[c], line.subarray(0, this.h), CAP);
        if (p !== null && p.length < bestCount) { bestCount = p.length; bestKind = 1; bestIdx = c; bestPlacements = p; if (bestCount <= 3) break; }
      }
    }
    const saved = this.grid.slice();
    if (bestPlacements !== null && bestCount > 0) {
      for (const placement of bestPlacements) {
        this.grid.set(saved);
        if (bestKind === 0) {
          for (let j = 0; j < this.w; j++) this.grid[bestIdx * this.w + j] = placement[j];
        } else {
          for (let i = 0; i < this.h; i++) this.grid[i * this.w + bestIdx] = placement[i];
        }
        if (this.search()) return true;
        if (Date.now() > this.deadline) { this.grid.set(saved); return false; }
      }
      this.grid.set(saved);
      return false;
    }
    // No line had <= CAP placements: fall back to a single cell.
    const idx = this.pickCell();
    if (idx < 0) return false;
    for (const v of [1, 0]) {
      this.grid.set(saved);
      this.grid[idx] = v;
      if (this.search()) return true;
      if (Date.now() > this.deadline) { this.grid.set(saved); return false; }
    }
    this.grid.set(saved);
    return false;
  }
}

function solveInstance(dir: string, budgetMs: number): void {
  const { w, h, rows, cols } = parsePuzzle(readFileSync(join(dir, "puzzle.txt"), "utf8"));
  const deadline = Math.min(Date.now() + budgetMs, START + TOTAL_LIMIT_MS);
  const solver = new Solver(w, h, rows, cols, deadline);
  const ok = solver.search();
  const out: string[] = [];
  for (let r = 0; r < h; r++) {
    let line = "";
    for (let j = 0; j < w; j++) {
      const v = solver.grid[r * w + j];
      line += v === 1 ? "#" : ".";
    }
    out.push(line);
  }
  if (!ok) {
    // Fallback: emit the (possibly partial) grid rather than failing the whole set.
    // Unknown cells are emitted as ".".
    process.stderr.write(`warning: ${dir} not fully solved\n`);
  }
  writeFileSync(join(dir, "solution.txt"), out.join("\n") + "\n");
}

function main(): void {
  const setDir = process.argv[2];
  if (!setDir) { process.stderr.write("usage: node main.ts <set-dir>\n"); process.exit(1); }
  const entries = readdirSync(setDir).sort();
  const dirs: string[] = [];
  for (const e of entries) {
    const dir = join(setDir, e);
    try {
      if (!statSync(dir).isDirectory()) continue;
    } catch { continue; }
    try { statSync(join(dir, "puzzle.txt")); } catch { continue; }
    dirs.push(dir);
  }
  for (let i = 0; i < dirs.length; i++) {
    // Fair per-instance budget: remaining time split over remaining instances.
    const remaining = dirs.length - i;
    const budgetMs = Math.max(500, Math.floor((START + TOTAL_LIMIT_MS - Date.now()) / remaining));
    solveInstance(dirs[i], budgetMs);
  }
}

main();
