// Which probe tensor each station shows, and the values drawn from it. Pure.
//
// A station's tensor is found from its last node backwards: a layer's own output (module
// hooks), the output of a block the node ends (a ResidualBlock's final relu), or the value
// assigned on the node's forward() line. The first candidate with stored values wins; when
// the size budget dropped them all, the station is drawn as "values hidden to save space".
import type { Layout, Station } from "./layout";
import { sameShape } from "./layout";
import { decodeTensor, indexProbe, normalize, quantizedBytes, topThreshold, type ProbeIndex } from "./probe";
import type { Describe, GraphNode, Probe, ProbeTensor } from "./types";

export interface StationData {
  tensorId: string;
  tensor: ProbeTensor;
  /** the budget dropped this tensor's values (it still has shape and stats) */
  dropped: boolean;
  /** same signature: same geometry, so new values can be swapped in place */
  signature: string;
}

/** Graph facts the binding needs: the last node on each forward() line, and the blocks each node ends. */
export interface BindInfo {
  lastOnLine: Map<number, string>;
  endsGroups: Map<string, string[]>;
  groupOf: Map<string, string | null>;
}

export function bindInfo(desc: Describe | null | undefined): BindInfo {
  const g = desc?.graph;
  const lastOnLine = new Map<number, string>();
  const endsGroups = new Map<string, string[]>();
  const groupOf = new Map<string, string | null>();
  if (!g?.nodes) return { lastOnLine, endsGroups, groupOf };
  const num = (id: string) => Number(id.replace(/^\D+/, "")) || 0;
  for (const n of g.nodes) {
    groupOf.set(n.id, n.group);
    if (n.group !== null || n.line == null || n.kind === "output" || n.kind === "param" || n.kind === "const") continue;
    const prev = lastOnLine.get(n.line);
    if (prev === undefined || num(n.id) > num(prev)) lastOnLine.set(n.line, n.id);
  }
  for (const gr of g.groups ?? []) {
    const ids = gr.nodes.filter((id) => g.nodes.some((n) => n.id === id && n.kind !== "param" && n.kind !== "const"));
    if (!ids.length) continue;
    const last = ids.reduce((a, b) => (num(b) > num(a) ? b : a));
    (endsGroups.get(last) ?? endsGroups.set(last, []).get(last)!).push(gr.module);
  }
  return { lastOnLine, endsGroups, groupOf };
}

function candidates(st: Station, n: GraphNode, idx: ProbeIndex, info: BindInfo): string[] {
  const out: string[] = [];
  if (n.kind === "input") {
    const t = idx.inputByName.get(n.name);
    if (t) out.push(t);
    return out;
  }
  if (n.kind === "module" && n.module) {
    const t = idx.moduleOut.get(n.module);
    if (t) out.push(t);
  }
  for (const m of info.endsGroups.get(n.id) ?? []) {
    const t = idx.moduleOut.get(m);
    if (t) out.push(t);
  }
  if (n.group === null && n.line != null && info.lastOnLine.get(n.line) === n.id) {
    const vals = idx.lineValues.get(n.line) ?? [];
    for (let i = vals.length - 1; i >= 0; i--) out.push(vals[i]);
  }
  if (st.collapsed && n === st.anchor) {
    const t = idx.moduleOut.get(st.collapsed.module);
    if (t) out.unshift(t);
  }
  return out;
}

export function signatureOf(t: ProbeTensor): string {
  if (!t.data) return t.dropped ? "dropped" : "none";
  return `${t.kind}:${t.data.shape.join("x")}:${(t.channels_shown ?? []).join(",")}`;
}

/** The tensor drawn for each station (null: none found, e.g. no probe or a stale one). */
export function bindProbe(layout: Layout, probe: Probe | null | undefined, info: BindInfo): (StationData | null)[] {
  if (!probe?.tensors) return layout.stations.map(() => null);
  const idx = indexProbe(probe);
  return layout.stations.map((st) => {
    let dropped: StationData | null = null;
    for (let i = st.nodes.length - 1; i >= 0; i--) {
      const n = st.nodes[i];
      if (!sameShape(n.shape as number[], st.shape)) continue;
      for (const tid of candidates(st, n, idx, info)) {
        const t = probe.tensors[tid];
        if (!t || !sameShape(t.shape, st.shape)) continue;
        if (t.data) return { tensorId: tid, tensor: t, dropped: false, signature: signatureOf(t) };
        if (!dropped && t.dropped) dropped = { tensorId: tid, tensor: t, dropped: true, signature: "dropped" };
      }
    }
    return dropped;
  });
}

// --------------------------------------------------------------------------- values to draw

export const TOP_FRACTION = 0.07;

/**
 * Voxels of a [C, H, W] tensor: one per stored pixel of each kept channel. `v` is the value
 * within its own map (0..1, as stored: one min/max per channel), `on` is 1 for the brightest
 * TOP_FRACTION of each map (the sparse look of the v1 mockup), else 0.
 */
export function mapsField(t: ProbeTensor, frac = TOP_FRACTION) {
  const q = t.data!;
  const [k, h, w] = q.shape;
  const bytes = quantizedBytes(q);
  const n = h * w;
  const v = new Float32Array(k * n);
  const on = new Float32Array(k * n);
  for (let c = 0; c < k; c++) {
    const thr = topThreshold(bytes, c * n, n, frac);
    for (let i = c * n; i < (c + 1) * n; i++) {
      v[i] = bytes[i] / 255;
      on[i] = bytes[i] >= thr ? 1 : 0;
    }
  }
  const channels = t.channels_shown ?? Array.from({ length: k }, (_, i) => i);
  return { k, h, w, channels, total: t.channels_total ?? t.shape[0] ?? k, v, on };
}

/** A vector (or [C, 1, 1] maps) as `slots` wafer values, 0..1 over the whole tensor, bucket means. */
export function waferField(t: ProbeTensor, slots: number): Float32Array {
  const vals = normalize(decodeTensor(t) ?? new Float32Array(0));
  const out = new Float32Array(slots);
  const n = vals.length;
  if (!n) return out;
  for (let s = 0; s < slots; s++) {
    const a = Math.floor((s * n) / slots);
    const b = Math.max(a + 1, Math.floor(((s + 1) * n) / slots));
    let sum = 0;
    for (let i = a; i < b; i++) sum += vals[i];
    out[s] = sum / (b - a);
  }
  return out;
}

export function waferSlots(st: Station, withBars: boolean, t?: ProbeTensor | null): number {
  const n = st.shape.length === 1 ? st.shape[0] : st.shape[0];
  if (withBars) return n;
  const stored = t?.data ? t.data.shape.reduce((a, b) => a * b, 1) : n;
  return Math.max(1, Math.min(48, n, stored));
}

/**
 * A heat map as uint8 rows x cols, normalized over the whole tensor (tokens compared with
 * each other). Vectors give one row; `maps` give one image per kept channel (each on its own scale).
 */
export function heatField(t: ProbeTensor): { rows: number; cols: number; images: Uint8Array[] } {
  const q = t.data!;
  if (t.kind === "maps") {
    const [k, h, w] = q.shape;
    const bytes = quantizedBytes(q);
    const images = Array.from({ length: k }, (_, c) => bytes.slice(c * h * w, (c + 1) * h * w));
    return { rows: h, cols: w, images };
  }
  const vals = normalize(decodeTensor(t)!);
  const rows = q.shape.length === 2 ? q.shape[0] : 1;
  const cols = q.shape.length === 2 ? q.shape[1] : q.shape[0];
  const img = new Uint8Array(rows * cols);
  for (let i = 0; i < img.length; i++) img[i] = Math.round(vals[i] * 255);
  return { rows, cols, images: [img] };
}
