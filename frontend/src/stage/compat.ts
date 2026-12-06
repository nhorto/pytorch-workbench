// Does a probe report belong to the model as the code is now? A saved training snapshot was
// made from that run's code, which may have changed since; drawing it over different layers
// or shapes would be a lie. Pure.
import { isShape, sameShape } from "./layout";
import { shapeText } from "./labels";
import type { Describe, Probe } from "./types";

const fmt = (s: number[]) => shapeText(s);

/**
 * Why `probe` cannot be drawn on `desc`'s model, in words, or null when it can: another class,
 * other inputs, layers added or removed, or a layer whose output shape changed.
 */
export function probeMismatch(desc: Describe | null | undefined, probe: Probe | null | undefined): string | null {
  if (!desc || !probe) return null;
  if (desc.class && probe.class && desc.class !== probe.class) {
    return `This snapshot is of class ${probe.class}, but the code now defines ${desc.class}.`;
  }
  const problems: string[] = [];

  const nowInputs = new Map((desc.graph?.inputs ?? desc.inputs ?? []).map((i) => [i.name, i.shape]));
  for (const input of probe.inputs ?? []) {
    const now = nowInputs.get(input.name);
    if (!now) problems.push(`input ${input.name} is gone`);
    else if (!sameShape(now, input.shape)) problems.push(`input ${input.name} was ${fmt(input.shape)}, now ${fmt(now)}`);
  }

  // Output shapes of the layers, now (graph module nodes, else describe's layers) and then.
  const now = new Map<string, number[]>();
  for (const n of desc.graph?.nodes ?? []) {
    if (n.kind === "module" && n.module && isShape(n.shape) && !now.has(n.module)) now.set(n.module, n.shape);
  }
  if (!now.size) for (const l of desc.layers ?? []) if (isShape(l.out)) now.set(l.path, l.out);
  const then = new Map<string, number[]>();
  const leaves = new Set<string>();
  for (const s of probe.steps ?? []) {
    if (s.kind !== "module") continue;
    if (s.leaf) leaves.add(s.path);
    const t = probe.tensors?.[s.outputs?.[0] ?? ""];
    if (t && !then.has(s.path)) then.set(s.path, t.shape);
  }
  // Repeats collapsed in the graph (encoder.layers.1-5) are drawn as their first copy: only
  // layers the graph shows are compared, in both directions.
  const shown = (path: string) => now.has(path);
  for (const [path, shape] of then) {
    const cur = now.get(path);
    if (cur && !sameShape(cur, shape)) problems.push(`${path} was ${fmt(shape)}, now ${fmt(cur)}`);
  }
  const collapsedCopy = (path: string) =>
    (desc.graph?.groups ?? []).some((g) => g.members.slice(1).some((m) => path.startsWith(m + ".")));
  // a layer inside one the graph draws whole (MultiheadAttention's out_proj) is not "gone"
  const inside = (path: string) => [...now.keys()].some((m) => path.startsWith(m + "."));
  // (blocks such as a ResidualBlock are groups in the graph, not layers: only leaves can be gone)
  const gone = [...leaves].filter((p) => !shown(p) && !collapsedCopy(p) && !inside(p));
  const added = [...now.keys()].filter((p) => !then.has(p));
  if (gone.length) problems.push(`${list(gone)} ${gone.length === 1 ? "is" : "are"} no longer in the code`);
  if (added.length) problems.push(`${list(added)} ${added.length === 1 ? "is" : "are"} new since this snapshot`);

  if (!problems.length) return null;
  const head = problems.slice(0, 3).join("; ");
  const more = problems.length > 3 ? `; and ${problems.length - 3} more` : "";
  return `The model changed since this snapshot: ${head}${more}.`;
}

function list(paths: string[]): string {
  return paths.length <= 3 ? paths.join(", ") : `${paths.slice(0, 3).join(", ")} and ${paths.length - 3} more`;
}
