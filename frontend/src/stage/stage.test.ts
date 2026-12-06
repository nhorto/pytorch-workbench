// Pure parts of the stage, on real engine output (fixtures from scripts/stage-fixtures.mjs).
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { bindInfo, bindProbe, heatField, mapsField, waferField } from "./binding";
import { capLabel, capParts, HIDDEN, shapeText, stationNote, stationTitle, summary } from "./labels";
import {
  buildLayout, convGeometry, detectMode, inferStridePad, kernelFromParams, parseIntArg, place, receptiveField, stationsForPath,
} from "./layout";
import { b64ToBytes, decodeQuantized, decodeTensor, normalize, softmax, topThreshold } from "./probe";
import type { Describe, Probe, ProbeTensor, Quantized } from "./types";

const dir = join(__dirname, "fixtures");
const read = <T>(name: string): T => JSON.parse(readFileSync(join(dir, `${name}.json`), "utf8")) as T;
const model = (name: string) => read<Describe>(`${name}.describe`);
const probeOf = (name: string) => read<Probe>(`${name}.probe`);

function quantize(rows: number[][]): Quantized {
  // probe.py quantize(), for building test data
  const min = rows.map((r) => Math.min(...r));
  const max = rows.map((r) => Math.max(...r));
  const bytes = rows.flatMap((r, g) => r.map((v) => (max[g] > min[g] ? Math.round(((v - min[g]) * 255) / (max[g] - min[g])) : 0)));
  const b64 = btoa(String.fromCharCode(...bytes));
  return { dtype: "uint8", shape: [rows.length, rows[0].length], min, max, b64 };
}

describe("probe decoding", () => {
  it("decodes base64 to bytes", () => {
    expect([...b64ToBytes("AAH/")]).toEqual([0, 1, 255]);
  });

  it("recovers values within (max - min) / 510, one min/max per group", () => {
    const rows = [[0, 0.5, 1, -1], [10, 20, 30, 40]];
    const out = decodeQuantized(quantize(rows));
    rows.flat().forEach((v, i) => {
      const span = i < 4 ? 2 : 30;
      expect(Math.abs(out[i] - v)).toBeLessThanOrEqual(span / 510 + 1e-6);
    });
  });

  it("matches the engine's own stats for a real tensor", () => {
    const p = probeOf("model");
    const t = p.tensors.t2; // relu(conv1): [16, 28, 28], all channels kept
    const v = decodeTensor(t)!;
    expect(v.length).toBe(16 * 28 * 28);
    const max = v.reduce((a, b) => Math.max(a, b), -Infinity);
    const mean = v.reduce((a, b) => a + b, 0) / v.length;
    expect(max).toBeCloseTo(t.stats!.max!, 4);
    expect(mean).toBeCloseTo(t.stats!.mean!, 2);
  });

  it("has no values for a budget-dropped tensor", () => {
    const p = probeOf("deep60");
    const dropped = Object.values(p.tensors).find((t) => t.dropped)!;
    expect(dropped).toBeTruthy();
    expect(decodeTensor(dropped)).toBeNull();
  });

  it("softmax, normalize, top threshold", () => {
    const s = softmax([1, 2, 3]);
    expect(s.reduce((a, b) => a + b)).toBeCloseTo(1, 6);
    expect(s[2]).toBeGreaterThan(s[1]);
    expect([...normalize([2, 4, 6])]).toEqual([0, 0.5, 1]);
    expect([...normalize([3, 3])]).toEqual([0, 0]);
    const bytes = Uint8Array.from({ length: 100 }, (_, i) => i);
    expect(topThreshold(bytes, 0, 100, 0.07)).toBe(93);   // the brightest 7 of 100
    expect(topThreshold(new Uint8Array(50), 0, 50, 0.07)).toBe(1); // all zero: nothing lit
  });
});

describe("layout from the graph", () => {
  it("draws the example CNN as the v1 mockup's stations", () => {
    const L = buildLayout(model("model"));
    expect(L.mode).toBe("cnn");
    expect(L.stations.map((s) => s.label)).toEqual([
      "x", "conv1 + relu", "maxpool", "conv2 + relu", "maxpool", "flatten + dropout", "fc1",
    ]);
    expect(L.stations.map((s) => s.kind)).toEqual(["maps", "maps", "maps", "maps", "maps", "vector", "vector"]);
    expect(L.stations.map((s) => s.path)).toEqual([null, "conv1", "line:16", "conv2", "line:18", "dropout", "fc1"]);
    expect(L.stations[5].flatten).toBe(true);
    expect(L.stations[6].isOutput).toBe(true);
    expect(L.stations[1].conv).toMatchObject({ kh: 3, sh: 1, ph: 1, op: "conv" });
    expect(L.stations[3].conv).toMatchObject({ kh: 3, sh: 1, ph: 0, op: "conv" });
    expect(L.stations[2].conv).toMatchObject({ kh: 2, sh: 2, ph: 0, op: "pool" });
  });

  it("shrinks stage by stage, then leaves room for the class bars", () => {
    const L = buildLayout(model("model"));
    const { places } = place(L);
    const h = places.map((p) => p.h);
    expect(h[1]).toBeGreaterThan(h[2]);
    expect(h[2]).toBeGreaterThan(h[3]);
    expect(h[3]).toBeGreaterThan(h[4]);
    for (let i = 1; i < places.length; i++) expect(places[i].x).toBeGreaterThan(places[i - 1].x + places[i - 1].w);
    expect(places[6].bars).toBeGreaterThan(0);
  });

  it("finds skip connections and the shortcut branch in resnet_tiny", () => {
    const L = buildLayout(model("resnet_tiny"));
    expect(L.mode).toBe("cnn");
    const label = (i: number) => L.stations[i].label;
    expect(L.skips.map((s) => [label(s.from), label(s.to)])).toEqual([
      ["stem + bn + relu", "conv2 + bn2 + 2 more"],
      ["shortcut", "conv2 + bn2 + 2 more"],
    ]);
    const shortcut = L.stations.find((s) => s.path === "block2.shortcut")!;
    expect(shortcut.lane).toBe(1);
    expect(shortcut.conv).toMatchObject({ kh: 1, sh: 2, ph: 0 });
    expect(L.stations.find((s) => s.path === "block2.conv1")!.conv).toMatchObject({ kh: 3, sh: 2, ph: 1 });
    expect(L.groups.map((g) => [g.module, g.stations.length])).toEqual([["block1", 2], ["block2", 3]]);
    const pl = place(L).places;
    expect(pl[shortcut.index].y).toBeGreaterThan(pl[0].h / 2); // above the main row
  });

  it("draws transformers flat, with the repeat collapsed per the graph's groups", () => {
    const L = buildLayout(model("tiny_transformer"));
    expect(L.mode).toBe("flat");
    expect(L.tokens).toBe(16);
    const g = L.groups.find((x) => x.module === "encoder.layers.0")!;
    expect(g.repeat).toBe(6);
    expect(g.members).toHaveLength(6);
    expect(L.stations.map((s) => s.kind)).toEqual(["vector", "rows", "rows", "rows", "rows", "rows"]);
    expect(L.skips).toHaveLength(2);
    // a layer of a hidden copy selects its drawn twin
    expect(stationsForPath(L, "encoder.layers.4.linear1")).toEqual(stationsForPath(L, "encoder.layers.0.linear1"));
    expect(stationsForPath(L, "encoder.layers.0.linear1")).toHaveLength(1);
  });

  it("folds hand-written attention into one card", () => {
    const L = buildLayout(model("tiny_gpt"));
    const attn = L.stations.find((s) => s.collapsed)!;
    expect(attn.path).toBe("blocks.0.attn");
    expect(attn.shape).toEqual([16, 32]);
    expect(L.groups.map((g) => g.module)).toEqual(["blocks.0", "blocks.0.mlp"]);
    expect(L.groups[0].repeat).toBe(3);
  });

  it("puts a second input on its own lane", () => {
    const L = buildLayout(model("masked_tokens"));
    expect(L.mode).toBe("flat");
    const ins = L.stations.filter((s) => s.isInput);
    expect(ins.map((s) => [s.inputName, s.lane, s.dtype])).toEqual([["x", 0, "int64"], ["mask", 1, "bool"]]);
    const out = L.stations.find((s) => s.isOutput)!;
    expect(out.shape).toEqual([4]);
    const pl = place(L).places;
    expect(pl[ins[1].index].y).toBeLessThan(0);
  });

  it("survives a missing or failed graph", () => {
    expect(buildLayout(null).stations).toEqual([]);
    expect(buildLayout({ graph: { nodes: [], edges: [], groups: [], main: [], error: { line: 3, message: "boom" } } }).message).toBe("boom");
    expect(detectMode({ inputs: [{ name: "x", shape: [16], dtype: "int64" }] })).toBe("flat");
  });

  it("selects layers, blocks and forward lines", () => {
    const L = buildLayout(model("resnet_tiny"));
    expect(stationsForPath(L, "block1")).toHaveLength(2);
    expect(stationsForPath(L, "block2.bn1").map((i) => L.stations[i].path)).toEqual(["block2.conv1"]);
    expect(stationsForPath(L, "line:40").length).toBeGreaterThan(0);
    expect(stationsForPath(L, null)).toEqual([]);
    expect(stationsForPath(L, "nope")).toEqual([]);
  });
});

describe("conv geometry", () => {
  it("parses layer arguments", () => {
    expect(parseIntArg("3")).toBe(3);
    expect(parseIntArg("(5, 5)")).toBe(5);
    expect(parseIntArg("k")).toBeNull();
  });
  it("infers stride and padding from shapes", () => {
    expect(inferStridePad(28, 28, 3)).toEqual({ s: 1, p: 1 });
    expect(inferStridePad(14, 12, 3)).toEqual({ s: 1, p: 0 });
    expect(inferStridePad(32, 16, 3)).toEqual({ s: 2, p: 1 });
    expect(kernelFromParams(160, 16, 1)).toBe(3);       // 16*1*9 + 16 bias
    expect(kernelFromParams(512, 32, 16)).toBe(1);      // 1x1, no bias
  });
  it("gives the receptive field of an output cell, clipped to the map", () => {
    const L = buildLayout(model("model"));
    const c = convGeometry(L.stations[1], L.stations[0], model("model"))!;
    expect(receptiveField(c, 0, 0, 28, 28)).toEqual({ y0: 0, y1: 2, x0: 0, x1: 2 });
    expect(receptiveField(c, 10, 5, 28, 28)).toEqual({ y0: 9, y1: 12, x0: 4, x1: 7 });
  });
});

describe("probe binding and labels", () => {
  it("binds every station of the example to real data", () => {
    const desc = model("model");
    const L = buildLayout(desc);
    const d = bindProbe(L, probeOf("model"), bindInfo(desc));
    expect(d.map((x) => x?.tensorId)).toEqual(["t0", "t2", "t3", "t5", "t6", "t7", "t8"]);
    const f = mapsField(d[1]!.tensor);
    expect(f.k).toBe(16);
    const lit = f.on.reduce((a, b) => a + b, 0) / f.on.length;
    expect(lit).toBeGreaterThan(0.01);
    expect(lit).toBeLessThan(0.12); // ties at the threshold may light a few more
    expect(waferField(d[6]!.tensor, 10)).toHaveLength(10);
  });

  it("uses a block's output for the op that ends it", () => {
    const desc = model("resnet_tiny");
    const L = buildLayout(desc);
    const d = bindProbe(L, probeOf("resnet_tiny"), bindInfo(desc));
    const i = L.stations.findIndex((s) => s.path === "block1.conv2");
    expect(d[i]!.tensorId).toBe("t9"); // the block1 module's output (after the residual relu)
    expect(d.every((x) => x)).toBe(true);
  });

  it("falls back to the layer's own output when the budget dropped the line value, else hides", () => {
    const desc = model("deep60");
    const L = buildLayout(desc);
    const p = probeOf("deep60");
    const d = bindProbe(L, p, bindInfo(desc));
    const hidden = d.filter((x) => x?.dropped);
    const shown = d.filter((x) => x && !x.dropped);
    expect(hidden.length).toBeGreaterThan(30);
    expect(shown.length).toBeGreaterThan(10);
    expect(stationNote(hidden[0]!)).toBe(HIDDEN);
    expect(summary(L, d, p)).toContain(HIDDEN);
  });

  it("says what the caps left out", () => {
    const p = probeOf("model");
    expect(capLabel(p.tensors.t4)).toBe("showing 16 of 32 channels");
    expect(capLabel(p.tensors.t2)).toBe("");
    const pooled: ProbeTensor = { ...p.tensors.t2, data: { ...p.tensors.t2.data!, shape: [16, 14, 14] } };
    expect(capParts(pooled)).toEqual(["maps pooled to 14×14"]);
    expect(capLabel({ ...p.tensors.t2, data: undefined, dropped: true })).toBe(HIDDEN);
    const r = probeOf("resnet_tiny"); // budgeted to 8 channels
    expect(capLabel(r.tensors.t1)).toBe("showing 8 of 16 channels");
  });

  it("titles and the footer", () => {
    const L = buildLayout(model("model"));
    expect(stationTitle(L.stations[1])).toBe("conv1 + relu  16×28×28");
    expect(stationTitle(L.stations[5])).toBe("flatten + dropout  1,152");
    expect(shapeText([])).toBe("scalar");
    const desc = model("model");
    const d = bindProbe(L, probeOf("model"), bindInfo(desc));
    expect(summary(L, d, probeOf("model"))).toBe("showing 64 of 96 channels · top 7% of each map");
    expect(summary(L, L.stations.map(() => null), null)).toBe("shapes only · no probe yet");
    const T = buildLayout(model("masked_tokens"));
    expect(stationTitle(T.stations.find((s) => s.inputName === "x")!)).toBe("x  16 long");
  });

  it("heat maps are normalized over the whole tensor", () => {
    const p = probeOf("tiny_transformer");
    const f = heatField(p.tensors.t2);
    expect([f.rows, f.cols, f.images.length]).toEqual([16, 32, 1]);
    expect(Math.max(...f.images[0])).toBe(255);
    expect(Math.min(...f.images[0])).toBe(0);
  });
});

describe("every engine fixture", () => {
  const names = readdirSync(dir).filter((f) => f.endsWith(".describe.json")).map((f) => f.replace(".describe.json", ""));
  it.each(names)("%s lays out and binds its probe", (name) => {
    const desc = model(name);
    const L = buildLayout(desc);
    expect(L.stations.length).toBeGreaterThan(1);
    const pl = place(L);
    for (const p of pl.places) for (const v of [p.x, p.y, p.z, p.w, p.h, p.d]) expect(Number.isFinite(v)).toBe(true);
    let p: Probe | null = null;
    try { p = probeOf(name); } catch { p = null; }
    const d = bindProbe(L, p, bindInfo(desc));
    if (p) expect(d.filter(Boolean).length).toBeGreaterThan(L.stations.length / 3);
    expect(typeof summary(L, d, p)).toBe("string");
  });
  it("training snapshots keep the same shapes, so they swap in place", () => {
    const desc = model("model");
    const L = buildLayout(desc);
    const steps = readdirSync(dir).filter((f) => f.startsWith("train.step-")).sort();
    expect(steps.length).toBeGreaterThanOrEqual(2);
    const sigs = steps.map((f) => bindProbe(L, JSON.parse(readFileSync(join(dir, f), "utf8")), bindInfo(desc)).map((x) => x?.signature).join("|"));
    expect(new Set(sigs).size).toBe(1);
  });
});
