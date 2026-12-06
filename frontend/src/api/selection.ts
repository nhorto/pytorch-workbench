/**
 * What a selection string means in the code. The stage, the layer list and the editor share
 * one selection in the store, in the stage's vocabulary:
 *
 *   "conv2", "block1.conv1"   a layer (describe()'s layers)
 *   "block1"                  a block: a user-defined module, also a group in the graph
 *   "encoder.layers.3.linear1" something inside a layer the source does not break down (a
 *                             torch.nn composite, a member of a collapsed repeat)
 *   "line:17"                 an op on forward() line 17 that is not a layer (F.max_pool2d)
 *
 * Pure: no DOM, no React.
 */
import type { ModelDescription } from "./types";

export interface SelectionTarget {
  /** The layer in describe()'s list this selection belongs to (itself, or its nearest ancestor). */
  layer: string | null;
  /** The forward() line, for "line:N". */
  line: number | null;
  /** Source lines to highlight: a layer's definition and the forward() lines that call it. */
  lines: number[];
}

export function lineSelection(path: string | null | undefined): number | null {
  const m = path ? /^line:(\d+)$/.exec(path) : null;
  return m ? Number(m[1]) : null;
}

/** The selection's place in the code, or null when the description has no such thing. */
export function resolveSelection(desc: ModelDescription | null | undefined, path: string | null | undefined):
  SelectionTarget | null {
  if (!desc || !path) return null;
  const line = lineSelection(path);
  if (line !== null) {
    return desc.forward?.some((f) => f.line === line) ? { layer: null, line, lines: [line] } : null;
  }
  // The layer itself, else its nearest ancestor ("encoder.layers.3.linear1" -> "encoder").
  let layer = desc.layers.find((l) => l.path === path);
  for (let prefix = path; !layer && prefix.includes(".");) {
    prefix = prefix.slice(0, prefix.lastIndexOf("."));
    layer = desc.layers.find((l) => l.path === prefix);
  }
  if (layer) {
    const lines: number[] = [];
    for (let n = layer.line; n <= (layer.end_line ?? layer.line); n++) lines.push(n);
    for (const n of layer.calls ?? []) if (!lines.includes(n)) lines.push(n);
    return { layer: layer.path, line: null, lines };
  }
  // A graph group that is not a layer of its own (a block reached through a container).
  const group = desc.graph?.groups?.find((g) => g.module === path || g.members.includes(path));
  if (group?.line) return { layer: null, line: null, lines: [group.line] };
  return null;
}

/** Keep a selection across a model change while it still points at something. */
export function selectionSurvives(desc: ModelDescription, path: string | null): string | null {
  return path && resolveSelection(desc, path) ? path : null;
}

/**
 * What the cursor on a source line selects: a layer whose definition or call is on it, else
 * "line:N" for a forward() line with ops but no layer. Null for anything else.
 */
export function selectionAtLine(desc: ModelDescription | null | undefined, line: number): string | null {
  if (!desc) return null;
  const defined = desc.layers.find((l) => line >= l.line && line <= (l.end_line ?? l.line));
  if (defined) return defined.path;
  const called = desc.layers.filter((l) => l.calls?.includes(line));
  // The innermost call is usually the last one listed for the line; prefer a leaf layer.
  if (called.length) return (called.find((l) => !l.container) ?? called[0]!).path;
  const fwd = desc.forward?.find((f) => f.line === line);
  if (fwd && !/^return\b/.test(fwd.code)) {
    const nodes = desc.graph?.nodes ?? [];
    if (!desc.graph || nodes.some((n) => n.line === line && n.kind !== "module" && n.kind !== "output")) return `line:${line}`;
  }
  return null;
}
