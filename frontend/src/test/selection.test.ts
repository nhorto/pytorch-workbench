import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Deps } from "../api/actions";
import { WbClient } from "../api/client";
import { ProbeScheduler } from "../api/probeScheduler";
import { resolveSelection, selectionAtLine } from "../api/selection";
import { createStore, initialState, reducer } from "../api/store";
import type { ModelDescription } from "../api/types";
import { parseSample } from "../shell/ProbeControl";
import cnn from "../stage/fixtures/model.describe.json";
import resnet from "../stage/fixtures/resnet_tiny.describe.json";
import transformer from "../stage/fixtures/tiny_transformer.describe.json";
import { modelResponse } from "./fixtures";

const CNN = cnn as unknown as ModelDescription;
const RESNET = resnet as unknown as ModelDescription;
const TRANSFORMER = transformer as unknown as ModelDescription;

describe("resolveSelection", () => {
  it("maps a layer to its __init__ and forward() lines", () => {
    expect(resolveSelection(CNN, "conv2")).toEqual({ layer: "conv2", line: null, lines: [10, 17] });
  });

  it("maps line:N to that forward() line", () => {
    expect(resolveSelection(CNN, "line:16")).toEqual({ layer: null, line: 16, lines: [16] });
    expect(resolveSelection(CNN, "line:3")).toBeNull();
  });

  it("maps a block and things inside layers to the nearest layer", () => {
    expect(resolveSelection(RESNET, "block1")?.layer).toBe("block1");
    expect(resolveSelection(RESNET, "block1.conv1")?.layer).toBe("block1");
    expect(resolveSelection(TRANSFORMER, "encoder.layers.3.linear1")?.layer).toBe("encoder");
    expect(resolveSelection(CNN, "nope")).toBeNull();
  });
});

describe("selectionAtLine", () => {
  it("selects the layer defined or called on a line, or the op", () => {
    expect(selectionAtLine(CNN, 10)).toBe("conv2"); // self.conv2 = ...
    expect(selectionAtLine(CNN, 17)).toBe("conv2"); // x = F.relu(self.conv2(x))
    expect(selectionAtLine(CNN, 16)).toBe("line:16"); // x = F.max_pool2d(x, 2)
    expect(selectionAtLine(CNN, 22)).toBeNull(); // return x
    expect(selectionAtLine(CNN, 1)).toBeNull();
    expect(selectionAtLine(RESNET, 38)).toBe("block1");
  });
});

describe("selection in the store", () => {
  it("remembers who selected, and keeps line:N and block picks across model updates", () => {
    let s = reducer(initialState, { type: "loaded", model: { ...modelResponse(), ...CNN, code: "", version: "v1" } });
    s = reducer(s, { type: "select", path: "line:16", by: "stage" });
    expect(s).toMatchObject({ selection: "line:16", selectedBy: "stage" });
    s = reducer(s, { type: "loaded", model: { ...modelResponse(), ...CNN, code: "x", version: "v2" } });
    expect(s.selection).toBe("line:16");
    s = reducer(s, { type: "select", path: "encoder.layers.3", by: "editor" });
    s = reducer(s, { type: "loaded", model: { ...modelResponse(), ...TRANSFORMER, code: "y", version: "v3" } });
    expect(s).toMatchObject({ selection: "encoder.layers.3", selectedBy: "editor" });
    s = reducer(s, { type: "loaded", model: { ...modelResponse(), ...CNN, code: "z", version: "v4" } });
    expect(s.selection).toBeNull();
  });
});

describe("parseSample", () => {
  it("reads the server's NAME[:SPLIT]:INDEX syntax", () => {
    expect(parseSample("mnist:123")).toEqual({ dataset: "mnist", split: "test", index: 123 });
    expect(parseSample("fake:val:2")).toEqual({ dataset: "fake", split: "val", index: 2 });
    expect(parseSample("mnist")).toBeNull();
    expect(parseSample("mnist:x")).toBeNull();
  });
});

describe("ProbeScheduler", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  function setup() {
    const requests: Array<{ url: string; signal: AbortSignal; resolve: (body: unknown) => void }> = [];
    const fetch = ((input: RequestInfo | URL, init?: RequestInit) => new Promise<Response>((resolve, reject) => {
      const signal = init!.signal!;
      signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
      requests.push({ url: String(input), signal, resolve: (body) => resolve(new Response(JSON.stringify(body))) });
    })) as typeof globalThis.fetch;
    const store = createStore();
    const deps: Deps = { client: new WbClient({ fetch }), getState: store.getState, dispatch: store.dispatch };
    return { requests, store, scheduler: new ProbeScheduler(deps, 400) };
  }

  it("debounces, cancels the stale probe and keeps only the newest answer", async () => {
    const { requests, store, scheduler } = setup();
    scheduler.request();
    vi.advanceTimersByTime(200);
    scheduler.request(); // a second change within the delay: still one probe
    vi.advanceTimersByTime(400);
    expect(requests).toHaveLength(1);
    expect(requests[0]!.url).toBe("/api/probe?digit=7");
    expect(store.getState().probe.loading).toBe(true);

    store.dispatch({ type: "probe", probe: { query: { sample: "fake:val:2" } } });
    scheduler.request();
    vi.advanceTimersByTime(400);
    expect(requests).toHaveLength(2);
    expect(requests[0]!.signal.aborted).toBe(true);
    expect(requests[1]!.url).toBe("/api/probe?sample=fake%3Aval%3A2");
    requests[1]!.resolve({ tensors: { t0: {} }, error: null });
    await vi.runAllTimersAsync();
    expect(store.getState().probe).toMatchObject({ loading: false, error: null, report: { tensors: { t0: {} } } });
  });

  it("falls back to shapes only with a quiet error when the probe fails", async () => {
    const { requests, store, scheduler } = setup();
    void scheduler.run();
    requests[0]!.resolve({ tensors: {}, error: { line: 12, message: "mat1 and mat2 shapes cannot be multiplied" } });
    await vi.runAllTimersAsync();
    expect(store.getState().probe).toMatchObject({ report: null, loading: false, error: "mat1 and mat2 shapes cannot be multiplied" });
    scheduler.dispose();
  });
});
