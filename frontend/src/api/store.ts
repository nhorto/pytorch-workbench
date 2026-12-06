/**
 * The front end's state: one pure reducer and a tiny subscribable store around it. React reads
 * it through StoreProvider/useWb (react.tsx); everything here also runs without React (tests).
 */
import type { ConnectionInfo } from "./live";
import type {
  HistoryEntry, MetricRow, ModelDescription, ModelMessage, ModelResponse, ProbeQuery, ProbeReport,
  RunRow, RunStatus, Version,
} from "./types";
import { selectionSurvives } from "./selection";

/** Who made the current selection, so each view can skip echoing its own pick back. */
export type SelectionSource = "stage" | "list" | "editor" | "other";

/** At most this many metric rows are kept per run (the oldest are dropped). */
export const METRIC_ROWS_KEPT = 5000;

export interface CodeChange {
  /** Increments on every change of `code`, so effects can tell two equal texts apart. */
  seq: number;
  /** "gui", "code", "external", "restore", or "local" for this client's own write. */
  source: string;
  /** 1-based lines that changed, when known. */
  changedLines: number[];
}

export interface Notice {
  seq: number;
  kind: "info" | "error";
  text: string;
}

export interface ProbeState {
  /** What to feed the model: a synthetic digit, or a dataset sample ("mnist:123", "fake:val:2"). */
  query: ProbeQuery;
  report: ProbeReport | null;
  /** The file version the report was made from. */
  version: Version | null;
  loading: boolean;
  error: string | null;
}

export interface WbState {
  connection: ConnectionInfo;
  /** The model file's description, for `modelVersion` (it lags `version` briefly after a write). */
  model: ModelDescription | null;
  modelVersion: Version | null;
  /** The file's code and version as last seen from the server. */
  code: string | null;
  version: Version | null;
  file: string | null;
  change: CodeChange;
  /**
   * Versions this client wrote over. A `model` message for one of them was sent before our
   * write's answer arrived and is stale: its code is ignored until a fresh state comes in.
   */
  superseded: Version[];
  history: HistoryEntry[];
  runs: Record<string, Partial<RunRow> & { name: string; status: RunStatus }>;
  metrics: Record<string, MetricRow[]>;
  /** A layer path, a block path, or "line:N" (see selection.ts). */
  selection: string | null;
  selectedBy: SelectionSource;
  probe: ProbeState;
  notice: Notice | null;
}

export type Action =
  | { type: "connection"; info: ConnectionInfo }
  /** A whole model response: the live `hello`, or a refetch after a conflict. */
  | { type: "loaded"; model: ModelResponse }
  | { type: "model"; message: ModelMessage }
  /** This client wrote the file (save, edit, undo): the code and version it now has. */
  | { type: "synced"; code: string; version: Version; changedLines?: number[] }
  | { type: "history"; entries: HistoryEntry[] }
  | { type: "historyEntry"; entry: HistoryEntry }
  | { type: "runs"; runs: RunRow[] }
  | { type: "runStatus"; run: string; status: RunStatus }
  | { type: "metrics"; run: string; rows: MetricRow[]; replace?: boolean }
  | { type: "select"; path: string | null; by?: SelectionSource }
  | { type: "probe"; probe: Partial<ProbeState> }
  | { type: "notice"; kind: Notice["kind"]; text: string }
  | { type: "clearNotice" };

export const initialState: WbState = {
  connection: { state: "offline", transport: null, attempt: 0, retryIn: null },
  model: null,
  modelVersion: null,
  code: null,
  version: null,
  file: null,
  change: { seq: 0, source: "none", changedLines: [] },
  superseded: [],
  history: [],
  runs: {},
  metrics: {},
  selection: null,
  selectedBy: "other",
  probe: { query: { digit: 7 }, report: null, version: null, loading: false, error: null },
  notice: null,
};

function withCode(state: WbState, code: string, version: Version, source: string, changedLines: number[]): WbState {
  if (state.code === code && state.version === version) return state;
  const changed = state.code !== code;
  return {
    ...state,
    code,
    version,
    change: changed ? { seq: state.change.seq + 1, source, changedLines } : state.change,
  };
}

function keepSelection(selection: string | null, model: ModelDescription): string | null {
  return selectionSurvives(model, selection);
}

export function reducer(state: WbState, action: Action): WbState {
  switch (action.type) {
    case "connection":
      return { ...state, connection: action.info };
    case "loaded": {
      const { code, version, ...model } = action.model;
      const next = withCode(state, code, version, "load", []);
      return {
        ...next,
        model,
        modelVersion: version,
        file: model.file ?? state.file,
        superseded: [],
        selection: keepSelection(state.selection, model),
      };
    }
    case "model": {
      const { message } = action;
      if (message.version !== state.version && state.superseded.includes(message.version)) {
        return state; // older than a write of ours that has already been answered
      }
      const next = withCode(state, message.code, message.version, message.source, message.changed_lines);
      return {
        ...next,
        superseded: [],
        model: message.model,
        modelVersion: message.version,
        file: message.model.file ?? state.file,
        selection: keepSelection(state.selection, message.model),
      };
    }
    case "synced": {
      const next = withCode(state, action.code, action.version, "local", action.changedLines ?? []);
      if (next === state || !state.version || state.version === action.version) return next;
      return { ...next, superseded: [...state.superseded.slice(-49), state.version] };
    }
    case "history":
      return { ...state, history: [...action.entries] };
    case "historyEntry":
      if (state.history.some((entry) => entry.id === action.entry.id)) return state;
      return {
        ...state,
        history: [...state.history, action.entry],
        // The file moved on from the version we have: whatever model message follows is news,
        // even if it returns to a version we once wrote over (an undo elsewhere).
        superseded: action.entry.before === state.version ? [] : state.superseded,
      };
    case "runs": {
      const runs: WbState["runs"] = {};
      for (const row of action.runs) runs[row.name] = row;
      return { ...state, runs };
    }
    case "runStatus": {
      const previous = state.runs[action.run];
      return { ...state, runs: { ...state.runs, [action.run]: { ...previous, name: action.run, status: action.status } } };
    }
    case "metrics": {
      const old = action.replace ? [] : state.metrics[action.run] ?? [];
      const rows = [...old, ...action.rows];
      return {
        ...state,
        metrics: { ...state.metrics, [action.run]: rows.length > METRIC_ROWS_KEPT ? rows.slice(-METRIC_ROWS_KEPT) : rows },
      };
    }
    case "select":
      return state.selection === action.path
        ? state
        : { ...state, selection: action.path, selectedBy: action.by ?? "other" };
    case "probe":
      return { ...state, probe: { ...state.probe, ...action.probe } };
    case "notice":
      return { ...state, notice: { seq: (state.notice?.seq ?? 0) + 1, kind: action.kind, text: action.text } };
    case "clearNotice":
      return state.notice ? { ...state, notice: null } : state;
    default:
      return state;
  }
}

/** Applies a live message to the state (the `edit_result`/`error` replies are handled by their sender). */
export function messageAction(message: import("./types").LiveMessage): Action | null {
  switch (message.type) {
    case "hello":
      return { type: "loaded", model: message.model };
    case "model":
      return { type: "model", message };
    case "history":
      return { type: "historyEntry", entry: message.entry };
    case "metrics":
      return { type: "metrics", run: message.run, rows: message.rows };
    case "run":
      return { type: "runStatus", run: message.run, status: message.status };
    default:
      return null;
  }
}

/**
 * Whether the server can undo or redo now, replayed from the history the way
 * src/wb/history.py replays its journal: an external edit clears both stacks.
 */
export function undoState(history: HistoryEntry[]): { canUndo: boolean; canRedo: boolean; undo: string | null; redo: string | null } {
  const undo: HistoryEntry[] = [];
  const redo: HistoryEntry[] = [];
  for (const entry of history) {
    if (entry.source === "external") {
      undo.length = 0;
      redo.length = 0;
    } else if (entry.source === "restore" && entry.summary === "Undo") {
      const undone = undo.pop();
      if (undone) redo.push(undone);
    } else if (entry.source === "restore" && entry.summary === "Redo") {
      const redone = redo.pop();
      if (redone) undo.push(redone);
    } else if (entry.before !== entry.after) {
      undo.push(entry);
      redo.length = 0;
    }
  }
  return {
    canUndo: undo.length > 0,
    canRedo: redo.length > 0,
    undo: undo.at(-1)?.summary ?? null,
    redo: redo.at(-1)?.summary ?? null,
  };
}

export interface Store {
  getState(): WbState;
  dispatch(action: Action): void;
  subscribe(listener: () => void): () => void;
}

export function createStore(init: WbState = initialState): Store {
  let state = init;
  const listeners = new Set<() => void>();
  return {
    getState: () => state,
    dispatch(action) {
      const next = reducer(state, action);
      if (next === state) return;
      state = next;
      for (const listener of [...listeners]) listener();
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}
