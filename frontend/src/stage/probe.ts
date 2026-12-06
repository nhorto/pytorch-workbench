// Decoding the probe's packed tensors (probe.py quantize/decode, in TypeScript). Pure.
import type { Probe, ProbeTensor, Quantized } from "./types";

const bytesCache = new WeakMap<Quantized, Uint8Array>();

/** Base64 to bytes (atob exists in browsers and in Node 16+). */
export function b64ToBytes(b64: string): Uint8Array {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

/** The raw uint8 values of a quantized block (cached per block). */
export function quantizedBytes(q: Quantized): Uint8Array {
  let b = bytesCache.get(q);
  if (!b) {
    b = b64ToBytes(q.b64);
    bytesCache.set(q, b);
  }
  return b;
}

function numel(shape: number[]): number {
  return shape.reduce((a, b) => a * b, 1);
}

/**
 * The float values back: value = min + q / 255 * (max - min), one min/max per entry of the
 * first dim (a "group"; the whole vector for 1-D data). Same as probe.decode().
 */
export function decodeQuantized(q: Quantized): Float32Array {
  const bytes = quantizedBytes(q);
  const groups = q.min.length || 1;
  const per = Math.floor(bytes.length / groups);
  const out = new Float32Array(bytes.length);
  for (let g = 0; g < groups; g++) {
    const lo = q.min[g] ?? 0;
    const hi = q.max[g] ?? 0;
    const span = hi - lo;
    for (let i = g * per, end = i + per; i < end; i++) out[i] = lo + (bytes[i] / 255) * span;
  }
  if (out.length !== numel(q.shape)) throw new Error(`probe data has ${out.length} values for shape [${q.shape}]`);
  return out;
}

/** A tensor's stored values, or null when it has none (stats only, or dropped by the size budget). */
export function decodeTensor(t: ProbeTensor | null | undefined): Float32Array | null {
  return t?.data ? decodeQuantized(t.data) : null;
}

export function hasValues(t: ProbeTensor | null | undefined): boolean {
  return !!t?.data;
}

/** Values scaled to [0, 1] over the whole array (NaN-safe; a flat array gives all 0). */
export function normalize(values: ArrayLike<number>): Float32Array {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (Number.isFinite(v)) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  const out = new Float32Array(values.length);
  const span = hi - lo;
  if (!(span > 0)) return out;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    out[i] = Number.isFinite(v) ? (v - lo) / span : 0;
  }
  return out;
}

export function softmax(logits: ArrayLike<number>): number[] {
  let m = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > m) m = logits[i];
  const e = Array.from(logits, (v) => (Number.isFinite(v) ? Math.exp(v - m) : 0));
  const s = e.reduce((a, b) => a + b, 0) || 1;
  return e.map((v) => v / s);
}

/**
 * The uint8 level a value must reach to be among the brightest `frac` of `bytes[start,
 * start+n)`, the v1 mockup's "top 7% of each map". Never below 1: the map's minimum (often
 * ReLU's zeros) is never lit, so a map that is mostly zero shows only its non-zero cells.
 * Returns 256 (nothing lit) when the top level alone covers far more than `frac` of the map.
 */
export function topThreshold(bytes: ArrayLike<number>, start: number, n: number, frac: number): number {
  const hist = new Uint32Array(256);
  for (let i = start; i < start + n; i++) hist[bytes[i]]++;
  const want = Math.max(1, Math.floor(n * frac));
  let seen = 0;
  for (let v = 255; v >= 1; v--) {
    const before = seen;
    seen += hist[v];
    if (seen >= want) {
      // a big tie at this level (a flat background that happens to be the top value) would light
      // far more than `frac`: stop just above it, or light nothing when it is the top level
      if (seen > 2 * want) return before > 0 ? v + 1 : 256;
      return v;
    }
  }
  return 1;
}

/** Tensor ids in a step value (a tensor id, or nested lists of them). */
export function flatIds(v: unknown): string[] {
  if (typeof v === "string") return [v];
  if (Array.isArray(v)) return v.flatMap(flatIds);
  return [];
}

/** Lookups over a probe: module path -> its first output, forward line -> assigned values. */
export interface ProbeIndex {
  probe: Probe;
  moduleOut: Map<string, string>;
  lineValues: Map<number, string[]>;
  inputByName: Map<string, string>;
  output: string | null;
}

export function indexProbe(probe: Probe): ProbeIndex {
  const moduleOut = new Map<string, string>();
  const lineValues = new Map<number, string[]>();
  const inputByName = new Map<string, string>();
  for (const s of probe.steps ?? []) {
    if (s.kind === "module") {
      if (s.outputs?.length && !moduleOut.has(s.path)) moduleOut.set(s.path, s.outputs[0]);
    } else if (s.kind === "line") {
      if (!lineValues.has(s.line)) lineValues.set(s.line, Object.values(s.values ?? {}).flatMap(flatIds));
    } else if (s.kind === "input") {
      for (const [k, v] of Object.entries(s.values ?? {})) if (typeof v === "string") inputByName.set(k, v);
    }
  }
  for (const i of probe.inputs ?? []) if (i.tensor && !inputByName.has(i.name)) inputByName.set(i.name, i.tensor);
  const out = typeof probe.output === "string" ? probe.output : flatIds(probe.output)[0] ?? null;
  return { probe, moduleOut, lineValues, inputByName, output: out };
}
