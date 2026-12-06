/**
 * The workflows that combine the client and the store: previewing and applying typed edits,
 * saving editor text, undo/redo/revert, and the 409 handling for each. Plain async functions
 * over explicit dependencies, so tests can drive them with a fake fetch.
 */
import { ApiError, type WbClient } from "./client";
import { merge3, type MergeResult } from "./diff";
import type { Action, WbState } from "./store";
import type { EditRequest, EditResult, ModelResponse, ProbeQuery, Version } from "./types";

export interface Deps {
  client: WbClient;
  getState: () => WbState;
  dispatch: (action: Action) => void;
}

/** Distributes Omit over the edit union, so `op` and its own fields stay linked. */
type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;

/** An edit without the version bookkeeping, as the UI describes it. */
export type EditIntent = DistributiveOmit<EditRequest, "base_version" | "dry_run" | "code">;

export interface Preview {
  edit: EditIntent;
  /** The code the edit was previewed on, and its version. */
  baseCode: string;
  baseVersion: Version;
  result: EditResult;
}

/** Refetch the model after a conflict and put it in the store. */
export async function resync({ client, dispatch }: Deps): Promise<ModelResponse> {
  const fresh = await client.model();
  dispatch({ type: "loaded", model: fresh });
  return fresh;
}

/** A dry run of `edit` on the file as it is now. Refetches once if our version is stale. */
export async function previewEdit(deps: Deps, edit: EditIntent): Promise<Preview> {
  let { code, version } = deps.getState();
  if (code === null || version === null) ({ code, version } = await resync(deps));
  try {
    const result = await deps.client.edit({ ...edit, base_version: version, dry_run: true } as EditRequest);
    return { edit, baseCode: code!, baseVersion: version!, result };
  } catch (error) {
    if (!(error instanceof ApiError && error.isConflict)) throw error;
    const fresh = await resync(deps);
    const result = await deps.client.edit({ ...edit, base_version: fresh.version, dry_run: true } as EditRequest);
    return { edit, baseCode: fresh.code, baseVersion: fresh.version, result };
  }
}

export type ApplyOutcome =
  | { status: "applied"; result: EditResult }
  /** The file changed under the preview and the edit now does something else: show this one. */
  | { status: "changed"; preview: Preview };

function sameEffect(a: EditResult, b: EditResult): boolean {
  const notes = (r: EditResult) => r.notes.filter((n) => n.kind !== "shape").map((n) => `${n.kind}:${n.text}`).join("\n");
  return notes(a) === notes(b);
}

/**
 * Applies a previewed edit at the preview's version. If the file changed meanwhile (409), the
 * edit is previewed again on the new file and applied there when it has the same effect (the
 * same edit and ripple notes); otherwise the caller gets the new preview to show the user.
 */
export async function applyEdit(deps: Deps, preview: Preview): Promise<ApplyOutcome> {
  const write = async (version: Version) => {
    const result = await deps.client.edit({ ...preview.edit, base_version: version, dry_run: false } as EditRequest);
    deps.dispatch({ type: "synced", code: result.code, version: result.version, changedLines: result.changed_lines });
    return result;
  };
  try {
    return { status: "applied", result: await write(preview.baseVersion) };
  } catch (error) {
    if (!(error instanceof ApiError && error.isConflict)) throw error;
  }
  await resync(deps);
  const again = await previewEdit(deps, preview.edit);
  if (!sameEffect(again.result, preview.result)) return { status: "changed", preview: again };
  return { status: "applied", result: await write(again.baseVersion) };
}

export type SaveOutcome =
  | { status: "saved"; version: Version; text: string; merged: boolean }
  /** The file changed and our text overlaps that change: nothing was written. */
  | { status: "conflict"; fresh: ModelResponse; merge: Extract<MergeResult, { ok: false }> };

/**
 * Saves editor text written on top of `base` (the file's code at `baseVersion`). On a 409 the
 * edits are rebased onto the new file with a three-way merge and saved again; overlapping
 * changes are reported instead, and the user's text is never thrown away.
 */
export async function saveText(deps: Deps, base: string, baseVersion: Version, text: string, retries = 3):
  Promise<SaveOutcome> {
  let merged = false;
  for (let attempt = 0; ; attempt++) {
    try {
      const saved = await deps.client.saveCode(text, baseVersion);
      deps.dispatch({ type: "synced", code: text, version: saved.version });
      return { status: "saved", version: saved.version, text, merged };
    } catch (error) {
      if (!(error instanceof ApiError && error.isConflict) || attempt >= retries) throw error;
    }
    const fresh = await resync(deps);
    const result = merge3(base, text, fresh.code);
    if (!result.ok) return { status: "conflict", fresh, merge: result };
    merged = merged || result.text !== text;
    base = fresh.code;
    baseVersion = fresh.version;
    text = result.text;
    if (text === fresh.code) return { status: "saved", version: fresh.version, text, merged };
  }
}

export type HistoryMoveKind = "undo" | "redo";

/**
 * Undo, redo or revert at the version on screen. A 409 whose version is ours means there is
 * nothing to do ("nothing to undo since the last external edit"); any other 409 means the file
 * changed first, so the store is refreshed and the user decides again.
 */
export async function moveHistory(deps: Deps, kind: HistoryMoveKind | { revert: string }): Promise<boolean> {
  const { version } = deps.getState();
  const label = typeof kind === "string" ? kind : "revert";
  try {
    if (kind === "undo") await deps.client.undo(version);
    else if (kind === "redo") await deps.client.redo(version);
    else await deps.client.revert(kind.revert, version);
  } catch (error) {
    if (error instanceof ApiError && error.isConflict) {
      if (error.version && error.version !== version) {
        await resync(deps);
        deps.dispatch({ type: "notice", kind: "error", text: `The file changed before the ${label}; check it and try again.` });
      } else {
        deps.dispatch({ type: "notice", kind: "info", text: error.message });
      }
      return false;
    }
    throw error;
  }
  // The answer carries only the version: fetch the code (the server caches its description).
  await resync(deps);
  return true;
}

export async function refreshHistory({ client, dispatch }: Deps): Promise<void> {
  dispatch({ type: "history", entries: await client.history() });
}

export async function refreshRuns({ client, dispatch }: Deps): Promise<void> {
  dispatch({ type: "runs", runs: (await client.runs()).runs });
}

/** Probes the model as it is now (GET /api/probe) and keeps the report in the store. */
export async function loadProbe({ client, dispatch, getState }: Deps, query: ProbeQuery = getState().probe.query,
  signal?: AbortSignal): Promise<void> {
  const version = getState().version;
  dispatch({ type: "probe", probe: { loading: true, error: null } });
  try {
    const report = await client.probe(query, signal);
    if (signal?.aborted) return;
    // A model that fails part-way still has the tensors up to the failure; one that fails to
    // build has none, and the stage falls back to shapes only.
    const usable = report.tensors && Object.keys(report.tensors).length ? report : null;
    dispatch({ type: "probe", probe: { report: usable, version, loading: false, error: report.error?.message ?? null } });
  } catch (error) {
    if (signal?.aborted) return; // replaced by a newer probe, which owns the loading state
    dispatch({ type: "probe", probe: { report: null, version, loading: false, error: (error as Error).message } });
  }
}
