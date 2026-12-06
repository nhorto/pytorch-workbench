import { EditorSelection, EditorState } from "@codemirror/state";
import { describe, expect, it } from "vitest";
import { applyChanges, changedLines, diffLines, diffRows, merge3, splitLines, textChanges } from "../api/diff";
import { MODEL, SET_CONV2_64 } from "./fixtures";

describe("diffLines", () => {
  it("finds the changed regions", () => {
    expect(diffLines(["a", "b", "c"], ["a", "B", "c"])).toEqual([{ aStart: 1, aEnd: 2, bStart: 1, bEnd: 2 }]);
    expect(diffLines(["a", "c"], ["a", "b", "c"])).toEqual([{ aStart: 1, aEnd: 1, bStart: 1, bEnd: 2 }]);
    expect(diffLines(["a", "b", "c"], ["a", "c"])).toEqual([{ aStart: 1, aEnd: 2, bStart: 1, bEnd: 1 }]);
    expect(diffLines([], ["x"])).toEqual([{ aStart: 0, aEnd: 0, bStart: 0, bEnd: 1 }]);
    expect(diffLines(["x", "y"], ["x", "y"])).toEqual([]);
  });

  it("matches the server's changed_lines for the conv2 edit", () => {
    expect(changedLines(MODEL, SET_CONV2_64)).toEqual([10, 12, 17, 18, 19]);
  });

  it("handles interleaved changes", () => {
    const a = "1\n2\n3\n4\n5\n6\n7\n8".split("\n");
    const b = "1\nx\n3\n4\n6\n7\ny\n8\nz".split("\n");
    const hunks = diffLines(a, b);
    // replaying the hunks reproduces b
    const out: string[] = [];
    let pos = 0;
    for (const h of hunks) {
      out.push(...a.slice(pos, h.aStart), ...b.slice(h.bStart, h.bEnd));
      pos = h.aEnd;
    }
    out.push(...a.slice(pos));
    expect(out).toEqual(b);
  });
});

describe("textChanges", () => {
  const cases: Array<[string, string]> = [
    [MODEL, SET_CONV2_64],
    ["x", "x\ny"],
    ["x\ny", "x"],
    ["x\ny\n", "x\n"],
    ["x\n", "x\ny\n"],
    ["", "hello\n"],
    ["hello\n", ""],
    ["a\nb\nc", "z\nb\nq"],
    ["a\r\nb\r\n", "a\r\nB\r\n"],
    ["same", "same"],
  ];
  it.each(cases)("turns %j into %j", (a, b) => {
    expect(applyChanges(a, textChanges(a, b))).toBe(b);
  });

  it("is minimal: one number in one line", () => {
    const a = "self.fc1 = nn.Linear(32 * 6 * 6, 10)\n";
    const b = "self.fc1 = nn.Linear(64 * 6 * 6, 10)\n";
    expect(textChanges(a, b)).toEqual([{ from: 21, to: 23, insert: "64" }]);
  });

  it("keeps the cursor where it was in CodeMirror", () => {
    // Cursor at the end of the `return x` line (below every change), then a second one inside
    // `dropout` on line 11, which the edit does not touch.
    const returnLine = splitLines(MODEL).findIndex((l) => l.trim() === "return x");
    const lines = splitLines(MODEL);
    const offset = (line: number, col: number) => lines.slice(0, line).reduce((n, l) => n + l.length + 1, 0) + col;
    const cursor = offset(returnLine, 16);
    const inDropout = offset(10, 14);
    let state = EditorState.create({
      doc: MODEL,
      selection: EditorSelection.create([EditorSelection.cursor(cursor), EditorSelection.cursor(inDropout)]),
      extensions: EditorState.allowMultipleSelections.of(true),
    });
    state = state.update({ changes: textChanges(MODEL, SET_CONV2_64) }).state;
    expect(state.doc.toString()).toBe(SET_CONV2_64);
    const after = splitLines(SET_CONV2_64);
    const at = (pos: number) => {
      const line = state.doc.lineAt(pos);
      return [line.number - 1, pos - line.from];
    };
    expect(at(state.selection.ranges[1]!.head)).toEqual([after.findIndex((l) => l.trim() === "return x"), 16]);
    expect(at(state.selection.ranges[0]!.head)).toEqual([10, 14]);
  });
});

describe("merge3", () => {
  const base = "a\nb\nc\nd\ne\n";
  it("merges changes in different places", () => {
    expect(merge3(base, "A\nb\nc\nd\ne\n", "a\nb\nc\nd\nE\n")).toEqual({ ok: true, text: "A\nb\nc\nd\nE\n" });
  });
  it("takes identical changes once", () => {
    expect(merge3(base, "a\nB\nc\nd\ne\n", "a\nB\nc\nd\ne\n")).toEqual({ ok: true, text: "a\nB\nc\nd\ne\n" });
  });
  it("reports overlapping changes", () => {
    const result = merge3(base, "a\nmine\nc\nd\ne\n", "a\ntheirs\nc\nd\ne\n");
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.conflicts).toEqual([{ baseLine: 2, mine: ["mine"], theirs: ["theirs"] }]);
  });
  it("keeps an unsaved comment through a GUI edit", () => {
    const mine = MODEL.replace("        x = self.dropout(x)\n", "        x = self.dropout(x)  # try 0.5?\n");
    const result = merge3(MODEL, mine, SET_CONV2_64);
    expect(result).toEqual({ ok: true, text: SET_CONV2_64.replace("x = self.dropout(x)\n", "x = self.dropout(x)  # try 0.5?\n") });
  });
  it("merges changes on neighbouring lines", () => {
    expect(merge3(base, "a\nB\nc\nd\ne\n", "a\nb\nC\nd\ne\n")).toEqual({ ok: true, text: "a\nB\nC\nd\ne\n" });
    expect(merge3(base, "a\nB\nc\nd\ne\n", "a\nb\nnew\nc\nd\ne\n")).toEqual({ ok: true, text: "a\nB\nnew\nc\nd\ne\n" });
  });
  it("two different insertions at the same place conflict", () => {
    expect(merge3(base, "a\nx\nb\nc\nd\ne\n", "a\ny\nb\nc\nd\ne\n").ok).toBe(false);
  });
  it("one side unchanged returns the other", () => {
    expect(merge3(base, base, "x\n")).toEqual({ ok: true, text: "x\n" });
    expect(merge3(base, "y\n", base)).toEqual({ ok: true, text: "y\n" });
  });
});

describe("diffRows", () => {
  it("shows changes with context and elides the rest", () => {
    const rows = diffRows(MODEL, SET_CONV2_64, 1);
    const kinds = rows.map((r) => r.kind);
    expect(kinds[0]).toBe("gap");
    expect(rows.filter((r) => r.kind === "add").map((r) => (r as { newLine: number }).newLine)).toEqual([10, 12, 17, 18, 19]);
    expect(rows.filter((r) => r.kind === "del").map((r) => (r as { oldLine: number }).oldLine)).toEqual([10, 12, 17, 18, 19]);
    for (const row of rows) {
      if (row.kind === "same") expect(splitLines(MODEL)[row.oldLine! - 1]).toBe(row.text);
    }
  });
});
