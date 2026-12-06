import { describe, expect, it } from "vitest";
import { annotationsFor, formatShape, shapeComment } from "../editor/annotations";
import { MODEL, modelResponse } from "./fixtures";

describe("annotationsFor", () => {
  it("hints only lines without a matching shape comment", () => {
    // line 15 says "# [16, 28, 28]" already; line 20 (dropout) has no comment
    const a = annotationsFor(modelResponse(), MODEL, null);
    expect(a.hints).toEqual([{ line: 20, text: "[1152]", stale: null }]);
    expect(a.marks).toEqual([]);
  });

  it("marks a shape comment that disagrees with the trace as stale", () => {
    const desc = { ...modelResponse(), forward: [{ line: 15, code: "x = F.relu(self.conv1(x))", shape: [32, 28, 28] }] };
    expect(annotationsFor(desc, MODEL, null).hints).toEqual([{ line: 15, text: "[32, 28, 28]", stale: "[16,28,28]" }]);
  });

  it("reads shape comments, not other comments", () => {
    expect(shapeComment("x = f(x)  # [16, 28, 28]")).toBe("[16,28,28]");
    expect(shapeComment("x = f(x)  #[2, 3], [4]")).toBe("[2,3],[4]");
    expect(shapeComment("x = self.dropout(x)  # try 0.5?")).toBeNull();
    expect(shapeComment("x = f(x)")).toBeNull();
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
