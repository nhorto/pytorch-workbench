import { describe, expect, it } from "vitest";
import { annotationsFor, formatShape } from "../editor/annotations";
import { MODEL, modelResponse } from "./fixtures";

describe("annotationsFor", () => {
  it("puts a shape hint on forward() lines and notices matching comments", () => {
    const a = annotationsFor(modelResponse(), MODEL, null);
    expect(a.hints).toEqual([
      { line: 15, text: "[16, 28, 28]", same: true },
      { line: 20, text: "[1152]", same: false },
    ]);
    expect(a.marks).toEqual([]);
  });

  it("marks mismatch and error lines", () => {
    const desc = {
      ...modelResponse(),
      mismatches: [{ path: "fc1", param: "in_features", written: 1152, needed: 2304, line: 12, message: "fc1.in_features is 1152 but its input has 2304" }],
      error: { line: 21, message: "mat1 and mat2 shapes cannot be multiplied" },
    };
    expect(annotationsFor(desc, MODEL, null).marks).toEqual([
      { line: 12, kind: "mismatch", message: "fc1.in_features is 1152 but its input has 2304" },
      { line: 21, kind: "error", message: "mat1 and mat2 shapes cannot be multiplied" },
    ]);
  });

  it("selects a layer's definition and call lines, skipping lines past the end", () => {
    expect(annotationsFor(modelResponse(), MODEL, "conv2").selected).toEqual([10, 17]);
    expect(annotationsFor(modelResponse(), "short\n", "conv2").selected).toEqual([]);
  });

  it("formats shapes and tuples of shapes", () => {
    expect(formatShape([16, 28, 28])).toBe("[16, 28, 28]");
    expect(formatShape([[2, 3], [4]])).toBe("[2, 3], [4]");
    expect(formatShape(null)).toBe("");
  });
});
