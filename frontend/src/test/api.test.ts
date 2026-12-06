import { describe, expect, it } from "vitest";
import { applyEdit, moveHistory, previewEdit, saveText, type Deps } from "../api/actions";
import { ApiError, WbClient, readToken } from "../api/client";
import { createStore, reducer, initialState, undoState } from "../api/store";
import type { EditResult } from "../api/types";
import { MODEL, SET_CONV2_64, V1, V2, V3, entry, fakeFetch, modelResponse } from "./fixtures";

const SET = { op: "set" as const, path: "conv2", param: "out_channels", value: "64" };

function editResult(code: string, version: string, written: boolean, notes = ["edit:conv2.out_channels: 32 → 64", "ripple:fc1.in_features: 32 * 6 * 6 → 64 * 6 * 6"]): EditResult {
  return {
    changed: true, code, changed_lines: [10, 12, 17, 18, 19],
    notes: notes.map((n) => ({ kind: n.split(":")[0] as "edit", text: n.slice(n.indexOf(":") + 1), line: 10 })),
    trace: {} as EditResult["trace"], version, written,
  };
}

function setup(handlers: Parameters<typeof fakeFetch>[0]) {
  const { fetch, calls } = fakeFetch(handlers);
  const client = new WbClient({ token: "tok", fetch });
  const store = createStore();
  store.dispatch({ type: "loaded", model: modelResponse() });
  const deps: Deps = { client, getState: store.getState, dispatch: store.dispatch };
  return { deps, store, calls };
}

describe("client", () => {
  it("reads the token from index.html, ignoring the placeholder", () => {
    const doc = (content: string | null) => ({
      querySelector: () => (content === null ? null : { content }),
    }) as unknown as Document;
    expect(readToken(doc("abc"))).toBe("abc");
    expect(readToken(doc("__WB_TOKEN__"))).toBeNull();
    expect(readToken(doc(""))).toBeNull();
    expect(readToken(doc(null))).toBeNull();
  });

  it("sends the token on writes and in live URLs", async () => {
    const { fetch, calls } = fakeFetch([() => ({ json: { version: V2, written: true } })]);
    const client = new WbClient({ token: "t/k", fetch });
    await client.saveCode("x", V1);
    expect(calls[0]).toMatchObject({ method: "POST", url: "/api/code", body: { code: "x", base_version: V1 } });
    expect(calls[0]!.headers["X-WB-Token"]).toBe("t/k");
    expect(client.liveUrl("http://127.0.0.1:8765/")).toBe("ws://127.0.0.1:8765/api/live?token=t%2Fk");
    expect(client.eventsUrl("https://h/")).toBe("https://h/api/events?token=t%2Fk");
    expect(client.url("probe", { digit: 7, sample: "", weights: undefined })).toBe("/api/probe?digit=7");
  });

  it("turns error bodies into ApiErrors", async () => {
    const { fetch } = fakeFetch([
      () => ({ status: 409, json: { error: "the model changed on disk", version: V2 } }),
      () => ({ status: 422, json: { detail: [{ loc: ["body", "remove", "path"], msg: "Field required", type: "missing" }] } }),
    ]);
    const client = new WbClient({ fetch });
    const conflict = await client.edit({ op: "remove", path: "dropout", base_version: V1 }).catch((e) => e);
    expect(conflict).toBeInstanceOf(ApiError);
    expect(conflict.isConflict).toBe(true);
    expect(conflict.version).toBe(V2);
    const invalid = await client.edit({ op: "remove", path: "" }).catch((e) => e);
    expect(invalid.status).toBe(422);
    expect(invalid.message).toBe("remove.path: Field required");
  });
});

describe("store", () => {
  it("loads, applies model messages and keeps the selection while the layer exists", () => {
    let s = reducer(initialState, { type: "loaded", model: modelResponse() });
    s = reducer(s, { type: "select", path: "conv2" });
    expect(s.code).toBe(MODEL);
    expect(s.change.seq).toBe(1);
    const renamed = { ...modelResponse(SET_CONV2_64, V2) };
    const { code: _c, version: _v, ...desc } = renamed;
    s = reducer(s, { type: "model", message: { type: "model", version: V2, model: desc, code: SET_CONV2_64, changed_lines: [10], source: "gui" } });
    expect(s).toMatchObject({ code: SET_CONV2_64, version: V2, selection: "conv2", change: { seq: 2, source: "gui", changedLines: [10] } });
    s = reducer(s, { type: "model", message: { type: "model", version: V3, model: { ...desc, layers: desc.layers.slice(2) }, code: "x", changed_lines: [], source: "external" } });
    expect(s.selection).toBeNull();
  });

  it("ignores a model message older than this client's own answered write", () => {
    let s = reducer(initialState, { type: "loaded", model: modelResponse() });
    s = reducer(s, { type: "synced", code: SET_CONV2_64, version: V2 });
    expect(s.superseded).toEqual([V1]);
    const { code: _c, version: _v, ...desc } = modelResponse();
    const stale = { type: "model" as const, version: V1, model: desc, code: MODEL, changed_lines: [], source: "gui" };
    expect(reducer(s, { type: "model", message: stale })).toBe(s);
    // ...but someone else moving the file on from our version back to V1 is news.
    s = reducer(s, { type: "historyEntry", entry: entry("e", "restore", "Undo", V2, V1) });
    expect(reducer(s, { type: "model", message: stale }).code).toBe(MODEL);
  });

  it("caps metrics per run", () => {
    let s = reducer(initialState, { type: "metrics", run: "calm-otter", rows: [{ step: 1 }] });
    s = reducer(s, { type: "metrics", run: "calm-otter", rows: Array.from({ length: 6000 }, (_, i) => ({ step: i + 2 })) });
    expect(s.metrics["calm-otter"]!.length).toBe(5000);
    expect(s.metrics["calm-otter"]!.at(-1)!.step).toBe(6001);
  });

  it("replays undo/redo availability from history like the server", () => {
    const e1 = entry("1", "gui", "conv2.out_channels: 32 → 64", "A", "B");
    const e2 = entry("2", "code", "Saved model code", "B", "C");
    expect(undoState([])).toMatchObject({ canUndo: false, canRedo: false });
    expect(undoState([e1, e2])).toMatchObject({ canUndo: true, canRedo: false, undo: "Saved model code" });
    const undo = entry("3", "restore", "Undo", "C", "B");
    expect(undoState([e1, e2, undo])).toMatchObject({ canUndo: true, canRedo: true, redo: "Saved model code" });
    const redo = entry("4", "restore", "Redo", "B", "C");
    expect(undoState([e1, e2, undo, redo])).toMatchObject({ canUndo: true, canRedo: false });
    const outside = entry("5", "external", "Edited outside wb", "C", "D");
    expect(undoState([e1, e2, undo, outside])).toMatchObject({ canUndo: false, canRedo: false });
  });
});

describe("edits", () => {
  it("previews at the current version, applies, and syncs the store", async () => {
    const { deps, store, calls } = setup([
      () => ({ json: editResult(SET_CONV2_64, V1, false) }),
      () => ({ json: editResult(SET_CONV2_64, V2, true) }),
    ]);
    const preview = await previewEdit(deps, SET);
    expect(calls[0]!.body).toEqual({ ...SET, base_version: V1, dry_run: true });
    expect(preview.baseCode).toBe(MODEL);
    const outcome = await applyEdit(deps, preview);
    expect(calls[1]!.body).toEqual({ ...SET, base_version: V1, dry_run: false });
    expect(outcome.status).toBe("applied");
    expect(store.getState()).toMatchObject({ code: SET_CONV2_64, version: V2 });
  });

  it("rebases an edit when the file changed and the edit still does the same", async () => {
    const changed = MODEL.replace("import torch\n", "import torch  # touched\n");
    const { deps, calls } = setup([
      () => ({ json: editResult(SET_CONV2_64, V1, false) }),
      () => ({ status: 409, json: { error: "the model changed on disk", version: V3 } }),
      () => ({ json: modelResponse(changed, V3) }),
      () => ({ json: editResult(SET_CONV2_64, V3, false) }),
      () => ({ json: editResult(SET_CONV2_64, V2, true) }),
    ]);
    const outcome = await applyEdit(deps, await previewEdit(deps, SET));
    expect(outcome.status).toBe("applied");
    expect(calls.map((c) => `${c.method} ${c.url} ${c.body?.base_version ?? ""}`)).toEqual([
      `POST /api/edit ${V1}`, `POST /api/edit ${V1}`, "GET /api/model ", `POST /api/edit ${V3}`, `POST /api/edit ${V3}`,
    ]);
  });

  it("shows a new preview when the edit means something else on the new file", async () => {
    const { deps } = setup([
      () => ({ json: editResult(SET_CONV2_64, V1, false) }),
      () => ({ status: 409, json: { error: "the model changed on disk", version: V3 } }),
      () => ({ json: modelResponse(MODEL, V3) }),
      () => ({ json: editResult(SET_CONV2_64, V3, false, ["edit:conv2.out_channels: 48 → 64", "ripple:fc1.in_features: 48 * 6 * 6 → 64 * 6 * 6"]) }),
    ]);
    const outcome = await applyEdit(deps, await previewEdit(deps, SET));
    expect(outcome.status).toBe("changed");
    if (outcome.status === "changed") expect(outcome.preview.baseVersion).toBe(V3);
  });
});

describe("saving editor text", () => {
  it("saves at the base version", async () => {
    const mine = MODEL + "# note\n";
    const { deps, store, calls } = setup([() => ({ json: { version: V2, written: true } })]);
    const outcome = await saveText(deps, MODEL, V1, mine);
    expect(outcome).toEqual({ status: "saved", version: V2, text: mine, merged: false });
    expect(calls[0]!.body).toEqual({ code: mine, base_version: V1 });
    expect(store.getState()).toMatchObject({ code: mine, version: V2 });
  });

  it("merges with a change made meanwhile and saves again", async () => {
    const mine = MODEL.replace("x = self.dropout(x)\n", "x = self.dropout(x)  # why?\n");
    const merged = SET_CONV2_64.replace("x = self.dropout(x)\n", "x = self.dropout(x)  # why?\n");
    const { deps, calls } = setup([
      () => ({ status: 409, json: { error: "the model changed on disk", version: V2 } }),
      () => ({ json: modelResponse(SET_CONV2_64, V2) }),
      () => ({ json: { version: V3, written: true } }),
    ]);
    const outcome = await saveText(deps, MODEL, V1, mine);
    expect(outcome).toEqual({ status: "saved", version: V3, text: merged, merged: true });
    expect(calls[2]!.body).toEqual({ code: merged, base_version: V2 });
  });

  it("reports overlapping changes and writes nothing", async () => {
    const mine = MODEL.replace("nn.Linear(32 * 6 * 6, 10)", "nn.Linear(32 * 6 * 6, 12)");
    const { deps, calls } = setup([
      () => ({ status: 409, json: { error: "the model changed on disk", version: V2 } }),
      () => ({ json: modelResponse(SET_CONV2_64, V2) }),
    ]);
    const outcome = await saveText(deps, MODEL, V1, mine);
    expect(outcome.status).toBe("conflict");
    if (outcome.status === "conflict") {
      expect(outcome.fresh.version).toBe(V2);
      expect(outcome.merge.conflicts[0]!.mine).toEqual(["        self.fc1 = nn.Linear(32 * 6 * 6, 12)"]);
    }
    expect(calls.filter((c) => c.url === "/api/code")).toHaveLength(1);
  });
});

describe("undo and redo", () => {
  it("refetches the model after an undo", async () => {
    const { deps, store, calls } = setup([
      () => ({ json: { version: V2, entry: entry("u", "restore", "Undo", V1, V2) } }),
      () => ({ json: modelResponse(SET_CONV2_64, V2) }),
    ]);
    expect(await moveHistory(deps, "undo")).toBe(true);
    expect(calls[0]).toMatchObject({ url: "/api/undo", body: { base_version: V1 } });
    expect(store.getState().code).toBe(SET_CONV2_64);
  });

  it("says so when there is nothing to undo", async () => {
    const { deps, store } = setup([
      () => ({ status: 409, json: { error: "nothing to undo since the last external edit", version: V1 } }),
    ]);
    expect(await moveHistory(deps, "undo")).toBe(false);
    expect(store.getState().notice).toMatchObject({ kind: "info", text: "nothing to undo since the last external edit" });
  });

  it("refreshes instead of undoing someone else's change", async () => {
    const { deps, store } = setup([
      () => ({ status: 409, json: { error: "the model changed on disk", version: V3 } }),
      () => ({ json: modelResponse(SET_CONV2_64, V3) }),
    ]);
    expect(await moveHistory(deps, "redo")).toBe(false);
    expect(store.getState()).toMatchObject({ version: V3, notice: { kind: "error" } });
  });
});
