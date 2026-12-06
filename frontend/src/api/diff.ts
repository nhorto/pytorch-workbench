/**
 * Line diffs, minimal text changes and a three-way merge. Pure functions, no DOM: the editor
 * applies `textChanges()` to CodeMirror, the edit preview draws `diffRows()`, and saving rebases
 * an unsaved buffer onto a newer file with `merge3()`.
 */

/** A changed region: lines [aStart, aEnd) of `a` became lines [bStart, bEnd) of `b` (0-based). */
export interface Hunk {
  aStart: number;
  aEnd: number;
  bStart: number;
  bEnd: number;
}

/** A replacement in character offsets of the old text (the shape CodeMirror's changes take). */
export interface TextChange {
  from: number;
  to: number;
  insert: string;
}

/** Splits like Python's str.split("\n"): "a\nb\n" has a third, empty line. Keeps any "\r". */
export function splitLines(text: string): string[] {
  return text.split("\n");
}

/** Past this many edit steps, give up on a minimal diff and replace the differing middle. */
const MAX_EDIT_DISTANCE = 2000;

/** Matched (i, j) pairs of a longest common subsequence of A and B (Myers' O(ND) algorithm). */
function matches(A: string[], B: string[]): Array<[number, number]> | null {
  const n = A.length;
  const m = B.length;
  if (n === 0 || m === 0) return [];
  const max = Math.min(n + m, MAX_EDIT_DISTANCE);
  const offset = max + 1;
  const v = new Int32Array(2 * max + 3);
  // trace[d] holds v[-d-1 .. d+1] as it was when step d started.
  const trace: Int32Array[] = [];
  for (let d = 0; d <= max; d++) {
    trace.push(v.slice(offset - d - 1, offset + d + 2));
    for (let k = -d; k <= d; k += 2) {
      let x = k === -d || (k !== d && v[offset + k - 1]! < v[offset + k + 1]!)
        ? v[offset + k + 1]!
        : v[offset + k - 1]! + 1;
      let y = x - k;
      while (x < n && y < m && A[x] === B[y]) {
        x++;
        y++;
      }
      v[offset + k] = x;
      if (x >= n && y >= m) return backtrack(trace, n, m);
    }
  }
  return null;
}

function backtrack(trace: Int32Array[], n: number, m: number): Array<[number, number]> {
  const out: Array<[number, number]> = [];
  let x = n;
  let y = m;
  for (let d = trace.length - 1; d >= 0; d--) {
    const v = trace[d]!;
    const at = (k: number) => v[k + d + 1]!;
    const k = x - y;
    const prevK = k === -d || (k !== d && at(k - 1) < at(k + 1)) ? k + 1 : k - 1;
    const prevX = d === 0 ? 0 : at(prevK);
    const prevY = d === 0 ? 0 : prevX - prevK;
    while (x > prevX && y > prevY) {
      out.push([x - 1, y - 1]);
      x--;
      y--;
    }
    x = prevX;
    y = prevY;
  }
  return out.reverse();
}

/** The changed regions between two arrays of lines, in order. */
export function diffLines(a: string[], b: string[]): Hunk[] {
  let pre = 0;
  while (pre < a.length && pre < b.length && a[pre] === b[pre]) pre++;
  let suf = 0;
  while (suf < a.length - pre && suf < b.length - pre && a[a.length - 1 - suf] === b[b.length - 1 - suf]) suf++;
  const A = a.slice(pre, a.length - suf);
  const B = b.slice(pre, b.length - suf);
  const pairs = matches(A, B);
  const hunks: Hunk[] = [];
  if (pairs === null) {
    hunks.push({ aStart: pre, aEnd: pre + A.length, bStart: pre, bEnd: pre + B.length });
    return hunks;
  }
  let i = 0;
  let j = 0;
  for (const [x, y] of [...pairs, [A.length, B.length] as [number, number]]) {
    if (x > i || y > j) hunks.push({ aStart: pre + i, aEnd: pre + x, bStart: pre + j, bEnd: pre + y });
    i = x + 1;
    j = y + 1;
  }
  return hunks;
}

/** 1-based line numbers of `b` that differ from `a` (the server's `changed_lines`). */
export function changedLines(a: string, b: string): number[] {
  const out: number[] = [];
  for (const h of diffLines(splitLines(a), splitLines(b))) {
    for (let line = h.bStart; line < h.bEnd; line++) out.push(line + 1);
  }
  return out;
}

/**
 * The smallest set of replacements that turns `a` into `b`: a line diff, then each changed
 * region trimmed to the characters that differ. Applied to an editor, everything outside the
 * changes (cursor, selection, scroll, folds, undo history of other lines) stays put.
 */
export function textChanges(a: string, b: string): TextChange[] {
  if (a === b) return [];
  const A = splitLines(a);
  const B = splitLines(b);
  const starts: number[] = [];
  let pos = 0;
  for (const line of A) {
    starts.push(pos);
    pos += line.length + 1;
  }
  starts.push(pos); // one past the end (a.length + 1)
  const changes: TextChange[] = [];
  for (const h of diffLines(A, B)) {
    let from: number;
    let to: number;
    let insert: string;
    if (h.aEnd === A.length && h.bEnd === B.length && h.aStart > 0) {
      // The last region: take the newline before it, so a removed or added final line works.
      from = starts[h.aStart]! - 1;
      to = a.length;
      insert = B.slice(h.bStart).map((line) => "\n" + line).join("");
    } else if (h.aEnd === A.length && h.bEnd === B.length) {
      from = 0;
      to = a.length;
      insert = B.join("\n");
    } else {
      from = starts[h.aStart]!;
      to = starts[h.aEnd]!;
      insert = B.slice(h.bStart, h.bEnd).map((line) => line + "\n").join("");
    }
    changes.push(trim({ from, to, insert }, a));
  }
  return changes;
}

function trim(change: TextChange, a: string): TextChange {
  const old = a.slice(change.from, change.to);
  const ins = change.insert;
  let p = 0;
  while (p < old.length && p < ins.length && old[p] === ins[p]) p++;
  let s = 0;
  while (s < old.length - p && s < ins.length - p && old[old.length - 1 - s] === ins[ins.length - 1 - s]) s++;
  return { from: change.from + p, to: change.to - s, insert: ins.slice(p, ins.length - s) };
}

/** Applies non-overlapping changes given in old-text offsets (ascending). */
export function applyChanges(a: string, changes: TextChange[]): string {
  let out = "";
  let pos = 0;
  for (const c of changes) {
    out += a.slice(pos, c.from) + c.insert;
    pos = c.to;
  }
  return out + a.slice(pos);
}

export type MergeResult =
  | { ok: true; text: string }
  | { ok: false; conflicts: Array<{ baseLine: number; mine: string[]; theirs: string[] }> };

/**
 * Three-way merge by lines: the changes base→mine and base→theirs together. Changes to the
 * same lines of base (or two insertions at the same place) conflict unless both sides made
 * the same change. Changes to neighbouring lines merge: a GUI edit rewrites shape comments
 * on lines next to ones the user is typing on, and that must not block a save.
 */
export function merge3(base: string, mine: string, theirs: string): MergeResult {
  if (mine === base || mine === theirs) return { ok: true, text: theirs };
  if (theirs === base) return { ok: true, text: mine };
  const O = splitLines(base);
  const M = splitLines(mine);
  const T = splitLines(theirs);
  const mh = diffLines(O, M).map((h) => ({ ...h, side: M }));
  const th = diffLines(O, T).map((h) => ({ ...h, side: T }));
  const out: string[] = [];
  const conflicts: Array<{ baseLine: number; mine: string[]; theirs: string[] }> = [];
  let pos = 0;
  let i = 0;
  let j = 0;
  const before = (a: Hunk, b: Hunk) => a.aStart < b.aStart || (a.aStart === b.aStart && a.aEnd <= b.aEnd);
  while (i < mh.length || j < th.length) {
    const takeMine = j >= th.length || (i < mh.length && before(mh[i]!, th[j]!));
    const first = takeMine ? mh[i++]! : th[j++]!;
    const group = { mine: takeMine ? [first] : [], theirs: takeMine ? [] : [first] };
    const start = first.aStart;
    let end = first.aEnd;
    // Pure insertions in the group, by base position: another insertion there is ambiguous.
    const inserts = new Set(first.aStart === first.aEnd ? [first.aStart] : []);
    const joins = (h: Hunk) => h.aStart < end || (h.aStart === h.aEnd && inserts.has(h.aStart));
    for (;;) {
      const side = i < mh.length && joins(mh[i]!) ? "mine" : j < th.length && joins(th[j]!) ? "theirs" : null;
      if (!side) break;
      const h = side === "mine" ? mh[i++]! : th[j++]!;
      group[side].push(h);
      end = Math.max(end, h.aEnd);
      if (h.aStart === h.aEnd) inserts.add(h.aStart);
    }
    out.push(...O.slice(pos, start));
    const version = (hunks: typeof mh) => {
      const lines: string[] = [];
      let p = start;
      for (const h of hunks) {
        lines.push(...O.slice(p, h.aStart), ...h.side.slice(h.bStart, h.bEnd));
        p = h.aEnd;
      }
      return [...lines, ...O.slice(p, end)];
    };
    const mineLines = version(group.mine);
    const theirLines = version(group.theirs);
    if (!group.theirs.length) out.push(...mineLines);
    else if (!group.mine.length) out.push(...theirLines);
    else if (mineLines.join("\n") === theirLines.join("\n")) out.push(...mineLines);
    else {
      conflicts.push({ baseLine: start + 1, mine: mineLines, theirs: theirLines });
      out.push(...mineLines);
    }
    pos = end;
  }
  out.push(...O.slice(pos));
  return conflicts.length ? { ok: false, conflicts } : { ok: true, text: out.join("\n") };
}

/** Rows of a unified, whole-file diff view (context lines included). */
export interface DiffRow {
  kind: "same" | "add" | "del";
  text: string;
  oldLine: number | null;
  newLine: number | null;
}

/** A unified diff of a and b with `context` unchanged lines around each change ("gap" rows elide the rest). */
export function diffRows(a: string, b: string, context = 2): Array<DiffRow | { kind: "gap"; lines: number }> {
  const A = splitLines(a);
  const B = splitLines(b);
  const hunks = diffLines(A, B);
  const rows: Array<DiffRow | { kind: "gap"; lines: number }> = [];
  let ai = 0;
  let bi = 0;
  const same = (from: number, to: number) => {
    // unchanged lines A[from, to), with B lines offset by bi - ai
    const shift = bi - ai;
    const keep = (k: number) => rows.push({ kind: "same", text: A[k]!, oldLine: k + 1, newLine: k + shift + 1 });
    const head = from === 0 ? 0 : context; // lines after the previous change
    const tail = to === A.length ? 0 : context; // lines before the next change
    if (to - from <= head + tail + 1) {
      for (let k = from; k < to; k++) keep(k);
      return;
    }
    for (let k = from; k < from + head; k++) keep(k);
    rows.push({ kind: "gap", lines: to - from - head - tail });
    for (let k = to - tail; k < to; k++) keep(k);
  };
  for (const h of hunks) {
    same(ai, h.aStart);
    for (let k = h.aStart; k < h.aEnd; k++) rows.push({ kind: "del", text: A[k]!, oldLine: k + 1, newLine: null });
    for (let k = h.bStart; k < h.bEnd; k++) rows.push({ kind: "add", text: B[k]!, oldLine: null, newLine: k + 1 });
    ai = h.aEnd;
    bi = h.bEnd;
  }
  same(ai, A.length);
  return rows;
}
