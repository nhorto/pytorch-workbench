// From describe()'s wb.graph/1 to what the stage draws: "stations" (one slab or card each),
// skip arcs, group spans, and where everything goes. Pure: no three.js, no DOM.
//
// A station is a run of graph nodes drawn as one thing, like the v1 mockup's "conv1 + relu":
// a layer, then the shape-keeping ops right after it (activation, norm, dropout, residual add).
// The main chain (graph.main) is one row; nodes off it (a 1x1 shortcut conv, a second input,
// a parallel branch) become stations on their own lane, beside the main row.
import type { Describe, Graph, GraphGroup, GraphNode, Shape } from "./types";

export type Mode = "cnn" | "flat";
export type StationKind = "maps" | "rows" | "vector" | "scalar" | "other";

export interface ConvGeom {
  kh: number; kw: number;
  sh: number; sw: number;
  ph: number; pw: number;
  /** "conv" (a kernel) or "pool" (a pooling window) */
  op: "conv" | "pool";
}

export interface Station {
  index: number;
  /** stable id: the first node's id */
  key: string;
  nodes: GraphNode[];
  /** the node whose output the station shows */
  anchor: GraphNode;
  label: string;
  /** what onSelect reports: a module path, or "line:N" for an op on a forward() line; null for inputs */
  path: string | null;
  shape: number[];
  kind: StationKind;
  lane: number;
  rank: number;
  isInput: boolean;
  inputName?: string;
  dtype?: string;
  /** flat mode: a whole sub-block (hand-written attention) drawn as one card */
  collapsed?: GraphGroup;
  /** stations whose output feeds this one */
  inputs: number[];
  /** the model's final output (gets class bars when it is a short vector) */
  isOutput: boolean;
  /** CNN: the first vector after the maps (the flatten wafer column) */
  flatten: boolean;
  conv: ConvGeom | null;
}

export interface SkipArc { from: number; to: number }

export interface GroupSpan {
  id: string;
  module: string;
  type: string;
  repeat: number;
  members: string[];
  depth: number;
  stations: number[];
}

export interface Layout {
  mode: Mode;
  stations: Station[];
  skips: SkipArc[];
  groups: GroupSpan[];
  /** set when there is nothing (or not everything) to draw, in words */
  message: string | null;
  /** token count of a token model, so per-token vectors stand up next to token x hidden maps */
  tokens: number | null;
}

/** Modules that keep the shape and read as part of the layer before them. */
const MERGE_TYPES = new Set([
  "ReLU", "ReLU6", "LeakyReLU", "PReLU", "ELU", "SELU", "CELU", "GELU", "SiLU", "Mish", "Sigmoid", "Tanh",
  "Hardswish", "Hardsigmoid", "Hardtanh", "Softplus", "Softsign", "Dropout", "Dropout1d", "Dropout2d",
  "Dropout3d", "AlphaDropout", "BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "LayerNorm", "GroupNorm",
  "InstanceNorm1d", "InstanceNorm2d", "LocalResponseNorm", "RMSNorm", "Identity",
]);
/** Ops that only rearrange values; in the flat view they ride along with the card before them. */
const RESHAPE = new Set([
  "view", "reshape", "squeeze", "unsqueeze", "flatten", "torch.flatten", "transpose", "permute", "contiguous",
  "expand", "expand_as", "unflatten", "T", "mT",
]);
const POOL_FUNCS = /^(F\.)?(max_pool2d|avg_pool2d|adaptive_avg_pool2d|adaptive_max_pool2d|lp_pool2d)$/;

export function isShape(s: unknown): s is number[] {
  return Array.isArray(s) && s.every((d) => typeof d === "number");
}

export function sameShape(a: Shape | null | undefined, b: Shape | null | undefined): boolean {
  return !!a && !!b && a.length === b.length && a.every((d, i) => d === b[i]);
}

export function numel(s: number[]): number {
  return s.reduce((a, b) => a * b, 1);
}

export function kindOf(shape: number[], mode: Mode): StationKind {
  if (shape.length === 3) return shape[1] * shape[2] === 1 && mode === "cnn" ? "vector" : "maps";
  if (shape.length === 2) return "rows";
  if (shape.length === 1) return "vector";
  if (shape.length === 0) return "scalar";
  return "other";
}

const OP_LABELS: Record<string, string> = {
  max_pool2d: "maxpool", avg_pool2d: "avgpool", adaptive_avg_pool2d: "avgpool", adaptive_max_pool2d: "maxpool",
  max_pool1d: "maxpool", avg_pool1d: "avgpool", masked_fill: "mask", scaled_dot_product_attention: "attention",
};

/** "F.max_pool2d" -> "maxpool", "torch.flatten" -> "flatten", "block1.conv2" -> "conv2". */
export function shortName(n: GraphNode): string {
  if (n.kind === "module" && n.module) {
    const last = n.module.split(".").pop() || n.module;
    return /^\d+$/.test(last) && n.type ? n.type.toLowerCase() : last; // "mlp.1" (GELU) -> "gelu"
  }
  const name = n.name.replace(/^(F|torch|nn\.functional)\./, "");
  return OP_LABELS[name] ?? name;
}

/** The first name in a label: a module's path inside its block ("block1.conv2" -> "conv2"; the
 *  block's bracket or frame says which block), kept whole when that would leave just a number. */
function fullName(n: GraphNode, blockModule?: string): string {
  if (n.kind === "module" && n.module) {
    if (blockModule && n.module.startsWith(blockModule + ".")) {
      const rest = n.module.slice(blockModule.length + 1);
      if (!/^\d+$/.test(rest)) return rest;
    }
    const parts = n.module.split(".");
    if (parts.length > 2 && /^\d+$/.test(parts[parts.length - 1])) return parts.slice(-2).join("."); // "mlp.0"
    return n.module;
  }
  if (n.kind === "input") return n.name;
  return shortName(n);
}

function isOp(n: GraphNode): boolean {
  return n.kind === "function" || n.kind === "method";
}

function nodeNum(id: string): number {
  return Number(id.replace(/^\D+/, "")) || 0;
}

/** 3-D (feature maps) when the main input is a float image [C, H, W]; else the flat, 2D-ish view. */
export function detectMode(desc: Describe | null | undefined): Mode {
  const inputs = desc?.graph?.inputs ?? desc?.inputs ?? [];
  const first = inputs[0];
  const shape = first?.shape ?? desc?.input_shape ?? null;
  const dtype = String(first?.dtype ?? "float32");
  const float = /float|double|half|bfloat/.test(dtype);
  return float && Array.isArray(shape) && shape.length === 3 ? "cnn" : "flat";
}

export function emptyLayout(message: string | null): Layout {
  return { mode: "cnn", stations: [], skips: [], groups: [], message, tokens: null };
}

export function buildLayout(desc: Describe | null | undefined): Layout {
  const g: Graph | null | undefined = desc?.graph;
  if (!g || !Array.isArray(g.nodes) || g.nodes.length === 0) {
    const why = g?.error?.message ?? desc?.error?.message ?? "the model has no graph to draw";
    return emptyLayout(why);
  }
  const mode = detectMode(desc);
  const byId = new Map(g.nodes.map((n) => [n.id, n]));
  const groups = new Map((g.groups ?? []).map((x) => [x.id, x]));
  const hasChild = new Set((g.groups ?? []).map((x) => x.parent).filter((p): p is string => !!p));
  const preds = new Map<string, string[]>();
  const succs = new Map<string, string[]>();
  for (const e of g.edges ?? []) {
    if (!byId.has(e.src) || !byId.has(e.dst)) continue;
    (preds.get(e.dst) ?? preds.set(e.dst, []).get(e.dst)!).push(e.src);
    (succs.get(e.src) ?? succs.set(e.src, []).get(e.src)!).push(e.dst);
  }

  const ancestors = (gid: string | null): string[] => {
    const out: string[] = [];
    for (let x = gid; x && groups.has(x) && out.length < 64; x = groups.get(x)!.parent) out.push(x);
    return out;
  };
  // Flat view: a leaf block with >2-D values inside (heads split out, attention scores) is one card.
  const collapsible = new Map<string, boolean>();
  const collapseOf = (n: GraphNode): GraphGroup | undefined => {
    if (mode !== "flat" || !n.group || !groups.has(n.group) || hasChild.has(n.group)) return undefined;
    if (!collapsible.has(n.group)) {
      const gr = groups.get(n.group)!;
      const deep = gr.nodes.some((id) => {
        const s = byId.get(id)?.shape;
        if (!s) return false;
        const shapes = isShape(s) ? [s] : (s as Shape[]);
        return shapes.some((x) => isShape(x) && x.length >= 3);
      });
      collapsible.set(n.group, deep && gr.nodes.length > 2);
    }
    return collapsible.get(n.group) ? groups.get(n.group) : undefined;
  };

  const stations: Station[] = [];
  const stationOf = new Map<string, number>();
  const inputDtype = new Map((g.inputs ?? desc?.inputs ?? []).map((i) => [i.name, i.dtype]));

  const start = (n: GraphNode, lane: number): Station => {
    const col = collapseOf(n);
    const shape = isShape(n.shape) ? n.shape : [];
    const st: Station = {
      index: stations.length, key: n.id, nodes: [n], anchor: n, label: "", path: null, shape,
      kind: kindOf(shape, mode), lane, rank: n.rank ?? 0, isInput: n.kind === "input",
      inputs: [], isOutput: false, flatten: false, conv: null,
    };
    if (st.isInput) {
      st.inputName = n.name;
      st.dtype = inputDtype.get(n.name);
    }
    if (col) st.collapsed = col;
    stations.push(st);
    stationOf.set(n.id, st.index);
    return st;
  };

  const tryMerge = (cur: Station, n: GraphNode): boolean => {
    if (cur.isInput || n.kind === "input") return false;
    const last = cur.nodes[cur.nodes.length - 1];
    const take = (anchor: boolean) => {
      cur.nodes.push(n);
      stationOf.set(n.id, cur.index);
      if (anchor && isShape(n.shape)) {
        cur.anchor = n;
        cur.shape = n.shape;
        cur.kind = kindOf(n.shape, mode);
      }
      return true;
    };
    const col = collapseOf(n);
    if (cur.collapsed) {
      if (col && col.id === cur.collapsed.id) return take(isShape(n.shape));
      if (n.group === cur.collapsed.parent && isOp(n) && sameShape(n.shape as Shape, cur.shape)) return take(true);
      return false;
    }
    if (col) return false;
    const sameGroup = n.group === last.group;
    const exiting = !sameGroup && isOp(n) && (n.group === null || ancestors(last.group).includes(n.group));
    if (!sameGroup && !exiting) return false;
    if (!isShape(n.shape)) return sameGroup && isOp(n) && take(false); // split(): several outputs
    if (sameShape(n.shape, cur.shape) && (isOp(n) || MERGE_TYPES.has(n.type ?? ""))) return take(true);
    if (mode === "flat" && isOp(n) && RESHAPE.has(n.name) && numel(n.shape) === numel(cur.shape)) return take(false);
    return false;
  };

  const chain = (nodes: GraphNode[], lane: number) => {
    let cur: Station | null = null;
    for (const n of nodes) {
      if (cur && tryMerge(cur, n)) continue;
      cur = start(n, lane);
    }
  };

  const drawable = (n: GraphNode | undefined): n is GraphNode =>
    !!n && n.kind !== "output" && n.kind !== "param" && n.kind !== "const" && !n.minor;
  const mainIds = (g.main?.length ? g.main : g.nodes.map((n) => n.id)).filter((id) => byId.has(id));
  const mainSet = new Set(mainIds);
  chain(mainIds.map((id) => byId.get(id)).filter(drawable), 0);
  const mainCount = stations.length;

  // Off the main chain: runs of nodes where each one feeds the next, in execution order.
  // A node inside a block that is drawn as one card belongs to that card, on or off the main chain.
  const cardOf = new Map<string, number>();
  for (const st of stations) if (st.collapsed) cardOf.set(st.collapsed.id, st.index);
  const rest = g.nodes.filter((n) => {
    if (mainSet.has(n.id) || !drawable(n)) return false;
    const col = collapseOf(n);
    const card = col ? cardOf.get(col.id) : undefined;
    if (card !== undefined) {
      stations[card].nodes.push(n);
      stationOf.set(n.id, card);
      return false;
    }
    return true;
  }).sort((a, b) => nodeNum(a.id) - nodeNum(b.id));
  const runs: GraphNode[][] = [];
  for (const n of rest) {
    const run = runs.find((r) => (preds.get(n.id) ?? []).includes(r[r.length - 1].id) && r[r.length - 1].lane === n.lane);
    if (run && n.kind !== "input") run.push(n);
    else runs.push([n]);
  }
  for (const r of runs) chain(r, Math.max(1, r[0].lane || 1));

  // Labels, paths, inputs.
  for (const st of stations) {
    const parts: string[] = [];
    const block = (gid: string | null) => (gid ? groups.get(gid)?.module : undefined);
    if (st.collapsed) parts.push(fullName({ ...st.nodes[0], kind: "module", module: st.collapsed.module }, block(st.collapsed.parent)));
    for (const n of st.nodes) {
      if (st.collapsed && collapseOf(n)?.id === st.collapsed.id) continue;
      if (!isShape(n.shape) || (mode === "flat" && RESHAPE.has(n.name) && n !== st.nodes[0])) continue;
      const name = parts.length ? shortName(n) : fullName(n, block(n.group));
      if (parts[parts.length - 1] !== name) parts.push(name);
    }
    if (!parts.length) parts.push(fullName(st.nodes[0], block(st.nodes[0].group)));
    st.label = parts.length > 3 ? `${parts.slice(0, 2).join(" + ")} + ${parts.length - 2} more` : parts.join(" + ");
    if (st.isInput) st.path = null;
    else if (st.collapsed) st.path = st.collapsed.module;
    else {
      const m = st.nodes.find((n) => n.kind === "module" && n.module);
      st.path = m?.module ?? (st.nodes[0].line != null ? `line:${st.nodes[0].line}` : st.key);
    }
    const ins = new Set<number>();
    for (const n of st.nodes) {
      for (const p of preds.get(n.id) ?? []) {
        let src: string | undefined = p;
        // walk back through nodes that have no station (a parameter, a constant)
        for (let k = 0; src && !stationOf.has(src) && k < 8; k++) src = (preds.get(src) ?? [])[0];
        const si = src !== undefined ? stationOf.get(src) : undefined;
        if (si !== undefined && si !== st.index) ins.add(si);
      }
    }
    st.inputs = [...ins].sort((a, b) => a - b);
  }
  if (mainCount) stations[mainCount - 1].isOutput = !stations[mainCount - 1].isInput;
  for (const st of stations) {
    const src = st.inputs.length ? stations[st.inputs[0]] : null;
    st.flatten = mode === "cnn" && st.kind === "vector" && st.shape.length === 1 && src?.kind === "maps";
    if (mode === "cnn" && src && st.kind === "maps" && src.kind === "maps") st.conv = convGeometry(st, src, desc);
  }

  // Skip arcs between stations.
  const skips: SkipArc[] = [];
  const seen = new Set<string>();
  for (const e of g.edges ?? []) {
    if (e.kind !== "skip") continue;
    const from = stationOf.get(e.src);
    const to = stationOf.get(e.dst);
    if (from === undefined || to === undefined || from === to) continue;
    const k = `${from}>${to}`;
    if (!seen.has(k)) {
      seen.add(k);
      skips.push({ from, to });
    }
  }

  // Group spans (blocks), outermost first; a collapsed group is a card, not a span.
  const spans: GroupSpan[] = [];
  for (const gr of g.groups ?? []) {
    const inside = stations.filter((st) => st.nodes.some((n) => ancestors(n.group).includes(gr.id)) &&
      st.collapsed?.id !== gr.id).map((st) => st.index);
    const collapsedHere = stations.some((st) => st.collapsed?.id === gr.id);
    if (!inside.length || collapsedHere) continue;
    spans.push({ id: gr.id, module: gr.module, type: gr.type, repeat: gr.repeat ?? 1, members: gr.members ?? [gr.id],
      depth: ancestors(gr.parent).length, stations: inside });
  }
  spans.sort((a, b) => a.depth - b.depth);

  const first = (g.inputs ?? desc?.inputs ?? [])[0];
  let tokens: number | null = null;
  if (mode === "flat") {
    if (first && first.shape?.length === 1 && !/float|double|half/.test(first.dtype)) tokens = first.shape[0];
    else tokens = stations.find((s) => s.kind === "rows")?.shape[0] ?? null;
  }
  const message = g.error?.message ?? (g.capped ? g.capped.note : null);
  return { mode, stations, skips, groups: spans, message, tokens };
}

// --------------------------------------------------------------------------- conv geometry

/** An int from a layer argument's code: "3", "(3, 3)", "[2,2]" -> 3 / 3 / 2; a variable -> null. */
export function parseIntArg(code: string | undefined | null): number | null {
  if (code == null) return null;
  const m = String(code).trim().match(/^[([]?\s*(\d+)\s*(?:,\s*\d+\s*)*[)\]]?$/);
  return m ? Number(m[1]) : null;
}

/** Stride and padding that turn `hin` into `hout` with a `k` window (known values win). */
export function inferStridePad(hin: number, hout: number, k: number, stride?: number | null, pad?: number | null) {
  const strides = stride ? [stride] : [Math.max(1, Math.round(hin / Math.max(1, hout))), 1, 2, 3, 4, 5, 6, 7, 8];
  const pads = pad != null ? [pad] : [Math.floor(k / 2), 0, ...Array.from({ length: k + 1 }, (_, i) => i)];
  for (const s of strides) for (const p of pads) if (Math.floor((hin + 2 * p - k) / s) + 1 === hout) return { s, p };
  return { s: strides[0], p: pads[0] };
}

/** Kernel size from a conv's parameter count: O*I*k*k (+O bias), or depthwise O*k*k. */
export function kernelFromParams(params: number | null | undefined, o: number, i: number): number | null {
  if (!params || !o) return null;
  for (const ci of [i, 1]) for (const p of [params, params - o]) {
    const k2 = p / (o * ci);
    const k = Math.round(Math.sqrt(k2));
    if (k >= 1 && k * k === k2) return k;
  }
  return null;
}

export function convGeometry(st: Station, src: Station, desc: Describe | null | undefined): ConvGeom | null {
  const [, hin, win] = src.shape;
  const [cout, hout, wout] = st.shape;
  if (!hin || !hout) return null;
  const op = st.nodes.find((n) => /^Conv(Transpose)?\d?d$/.test(n.type ?? "") || /Pool\dd$/.test(n.type ?? "") || POOL_FUNCS.test(n.name));
  const args = new Map<string, string>();
  const layer = op?.module ? desc?.layers?.find((l) => l.path === op.module) : undefined;
  for (const a of layer?.args ?? []) args.set(a.name, a.code);
  if (op && /^Conv\dd$/.test(op.type ?? "")) {
    const k = parseIntArg(args.get("kernel_size")) ?? kernelFromParams(op.params, cout, src.shape[0]) ?? 3;
    const ry = inferStridePad(hin, hout, k, parseIntArg(args.get("stride")), parseIntArg(args.get("padding")));
    const rx = inferStridePad(win, wout, k, parseIntArg(args.get("stride")), parseIntArg(args.get("padding")));
    return { kh: k, kw: k, sh: ry.s, sw: rx.s, ph: ry.p, pw: rx.p, op: "conv" };
  }
  if (op || hout < hin) {
    // pooling (or any downsampling op): a window as wide as the size ratio
    const k = parseIntArg(args.get("kernel_size")) ?? Math.max(1, Math.round(hin / hout));
    const kw = parseIntArg(args.get("kernel_size")) ?? Math.max(1, Math.round(win / wout));
    const ry = inferStridePad(hin, hout, k, parseIntArg(args.get("stride")) ?? k, null);
    const rx = inferStridePad(win, wout, kw, parseIntArg(args.get("stride")) ?? kw, null);
    return { kh: k, kw, sh: ry.s, sw: rx.s, ph: ry.p, pw: rx.p, op: "pool" };
  }
  return null;
}

/** The input rows/cols [y0, y1) x [x0, x1) that output cell (y, x) sees, clipped to the map. */
export function receptiveField(c: ConvGeom, y: number, x: number, hin: number, win: number) {
  const y0 = y * c.sh - c.ph;
  const x0 = x * c.sw - c.pw;
  return {
    y0: Math.max(0, y0), y1: Math.min(hin, y0 + c.kh),
    x0: Math.max(0, x0), x1: Math.min(win, x0 + c.kw),
  };
}

// --------------------------------------------------------------------------- placement

export interface Place {
  /** left edge (x grows along the network) */
  x: number;
  /** centre */
  y: number;
  z: number;
  /** extent along x (CNN: channels), y (height), z (CNN: width) */
  w: number;
  h: number;
  d: number;
  /** room taken to the right for class bars */
  bars: number;
}

export interface Placement {
  places: Place[];
  /** the voxel cell size (CNN) */
  cell: number;
  length: number;
}

export const CNN_GAP = 1.5;
export const FLAT_GAP = 1.1;
export const BAR_ROOM = 4.8;

export function chanDepth(c: number): number {
  return c <= 1 ? 0.14 : Math.max(0.5, 0.34 * Math.sqrt(c));
}

/** True when the output station gets class bars (a short vector of scores). */
export function hasBars(st: Station): boolean {
  return st.isOutput && st.kind === "vector" && st.shape.length === 1 && st.shape[0] >= 2 && st.shape[0] <= 32;
}

function placeLanes(stations: Station[], places: Place[], gap: number, offset: (lane: number) => Partial<Place>) {
  const main = stations.filter((s) => s.lane === 0);
  const used = new Map<string, number>();
  for (const st of stations) {
    if (st.lane === 0) continue;
    const p = places[st.index];
    // beside the main-row station that runs at the same depth in the graph
    let anchor = main[0];
    for (const m of main) if (m.rank <= st.rank) anchor = m;
    const fed = st.inputs.map((i) => stations[i]).find((s) => s.lane === 0);
    if (fed && st.isInput) anchor = main[0];
    const ap = anchor ? places[anchor.index] : { x: 0 };
    const key = `${st.lane}:${anchor?.index}`;
    const k = used.get(key) ?? 0;
    used.set(key, k + p.w + gap * 0.5);
    p.x = ap.x + k;
    Object.assign(p, offset(st.lane));
  }
}

export function placeCnn(stations: Station[]): Placement {
  let maxHW = 1;
  for (const s of stations) if (s.kind === "maps") maxHW = Math.max(maxHW, s.shape[1], s.shape[2]);
  const cell = Math.min(0.17, 6 / maxHW);
  const places: Place[] = [];
  let x = 0;
  let prevH = 3;
  for (const st of stations) {
    const p: Place = { x: 0, y: 0, z: 0, w: 0.3, h: 0.3, d: 0.3, bars: 0 };
    const [c, h, w] = st.shape;
    if (st.kind === "maps") {
      p.h = h * cell;
      p.d = w * cell;
      p.w = st.isInput && c <= 4 ? 0.12 + 0.3 * (c - 1) : chanDepth(c);
    } else if (st.kind === "rows") {
      p.w = 0.14;
      p.h = Math.min(6, Math.max(0.6, c * cell));
      p.d = Math.min(6, Math.max(0.6, h * cell));
    } else if (st.kind === "vector") {
      const n = st.shape[0];
      p.w = 0.16;
      p.d = 0.9;
      p.h = hasBars(st) ? Math.max(2.4, n * 0.32) : Math.min(6, Math.max(2.2, prevH * 1.25));
      if (hasBars(st)) p.bars = BAR_ROOM;
    }
    if (st.lane === 0) {
      p.x = x;
      x += p.w + p.bars + CNN_GAP;
      prevH = p.h;
    }
    places.push(p);
  }
  // side branches (a shortcut conv, a parallel branch) ride above the main row
  const maxH = Math.max(1, ...stations.filter((s) => s.lane === 0).map((s) => places[s.index].h));
  placeLanes(stations, places, CNN_GAP, (lane) => ({ y: lane * (maxH / 2 + 2.2) }));
  for (const st of stations) if (st.lane > 0) places[st.index].y += places[st.index].h / 2;
  return { places, cell, length: Math.max(0, x - CNN_GAP) };
}

export function flatCell(n: number, room: number): number {
  return Math.min(0.12, room / Math.max(1, n));
}

export function placeFlat(stations: Station[], tokens: number | null): Placement {
  const places: Place[] = [];
  let x = 0;
  let maxH = 1;
  for (const st of stations) {
    const p: Place = { x: 0, y: 0, z: 0, w: 0.4, h: 0.4, d: 0.02, bars: 0 };
    const s = st.shape;
    if (st.kind === "rows") {
      p.w = s[1] * flatCell(s[1], 3.6);
      p.h = s[0] * flatCell(s[0], 2.4);
    } else if (st.kind === "maps") {
      const deck = Math.min(s[0], 8);
      p.w = s[2] * flatCell(s[2], 3.0) + (deck - 1) * 0.12;
      p.h = s[1] * flatCell(s[1], 2.4) + (deck - 1) * 0.12;
    } else if (st.kind === "vector") {
      const n = s[0];
      if (hasBars(st)) {
        p.w = 0.22;
        p.h = Math.max(1.6, n * 0.3);
        p.bars = BAR_ROOM;
      } else if (tokens !== null && n === tokens) {
        p.w = 0.22;
        p.h = n * flatCell(n, 2.4);
      } else {
        p.w = Math.min(n * 0.12, 3.6);
        p.h = 0.22;
      }
    }
    p.w = Math.max(p.w, 0.12);
    p.h = Math.max(p.h, 0.12);
    if (st.lane === 0) {
      p.x = x;
      x += p.w + p.bars + FLAT_GAP;
      maxH = Math.max(maxH, p.h);
    }
    places.push(p);
  }
  placeLanes(stations, places, FLAT_GAP, (lane) => ({ y: -lane * (maxH + 1.6) }));
  return { places, cell: 0.12, length: Math.max(0, x - FLAT_GAP) };
}

export function place(layout: Layout): Placement {
  return layout.mode === "cnn" ? placeCnn(layout.stations) : placeFlat(layout.stations, layout.tokens);
}

// --------------------------------------------------------------------------- selection

/**
 * The stations a layer path stands for: a layer ("conv1", "block1.conv2"), a block
 * ("block1", every station inside it), "line:N" (an op on forward() line N), or a member of a
 * collapsed repeat ("encoder.layers.3" is drawn as its first, "encoder.layers.0").
 */
export function stationsForPath(layout: Layout, path: string | null | undefined): number[] {
  if (!path) return [];
  const found = new Set<number>();
  const line = /^line:(\d+)$/.exec(path);
  for (const st of layout.stations) {
    if (line) {
      if (!st.isInput && st.nodes.some((n) => n.line === Number(line[1]))) found.add(st.index);
      continue;
    }
    if (st.path === path || st.collapsed?.module === path || st.collapsed?.members?.includes(path) ||
        st.nodes.some((n) => n.module === path || (n.module ?? "").startsWith(path + "."))) found.add(st.index);
  }
  for (const span of layout.groups) {
    if (span.module === path || span.members.includes(path)) span.stations.forEach((i) => found.add(i));
  }
  if (!found.size && !line) {
    // a layer inside a collapsed repeat: "encoder.layers.3.linear1" is drawn as "encoder.layers.0.linear1"
    for (const span of layout.groups) {
      const m = span.members.find((id) => path.startsWith(id + "."));
      if (m && m !== span.module) return stationsForPath(layout, span.module + path.slice(m.length));
    }
    for (const st of layout.stations) {
      if (st.collapsed?.members.some((id) => path.startsWith(id + "."))) found.add(st.index);
    }
  }
  return [...found].sort((a, b) => a - b);
}
