/**
 * The model's code in CodeMirror 6.
 *
 * Saving is explicit (Ctrl/Cmd+S, or :w in Vim mode), not a debounce. Every write lands in the
 * real model.py that Neovim, the trainer and other clients watch, and adds an undo entry: an
 * autosave would push half-typed, unparsable code to all of them and bury the history in
 * "Saved model code" rows. While typing, shape hints still follow the buffer: it is described
 * with POST /api/describe, which never touches the file.
 *
 * Changes from outside (a GUI edit, Neovim, another client) arrive through the store and are
 * applied as a minimal diff, so the cursor, selection and scroll stay where they are. With
 * unsaved edits, the outside change is merged in (three-way, by lines); if the two overlap,
 * the user's text is kept and a banner offers to keep it (overwrite) or take the file's.
 */
import { defaultKeymap, history, historyKeymap, indentWithTab } from "@codemirror/commands";
import { python } from "@codemirror/lang-python";
import { bracketMatching, indentOnInput, indentUnit } from "@codemirror/language";
import { Annotation, Compartment, EditorSelection, EditorState, Transaction } from "@codemirror/state";
import {
  EditorView, drawSelection, highlightActiveLine, highlightActiveLineGutter, keymap, lineNumbers,
} from "@codemirror/view";
import { Vim, vim } from "@replit/codemirror-vim";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { saveText } from "../api/actions";
import { changedLines, merge3, textChanges } from "../api/diff";
import { useDeps, useWb } from "../api/react";
import { resolveSelection, selectionAtLine } from "../api/selection";
import type { ModelDescription, Version } from "../api/types";
import { annotations, annotationsFor, clearFlash, flashLines, setAnnotations } from "./annotations";
import { wbHighlight, wbTheme } from "./theme";

const VIM_KEY = "wb.editor.vim";
const DESCRIBE_DELAY = 500;
const FLASH_MS = 1700;
const CURSOR_SELECT_DELAY = 250;

/** Marks transactions that apply the file's text (not the user's typing). */
const fromFile = Annotation.define<boolean>();

export function readVimPreference(): boolean {
  try {
    return localStorage.getItem(VIM_KEY) === "1";
  } catch {
    return false;
  }
}

function writeVimPreference(on: boolean): void {
  try {
    localStorage.setItem(VIM_KEY, on ? "1" : "0");
  } catch {
    /* private mode: the toggle still works for this page */
  }
}

// `:w` in Vim mode saves through the same path as Ctrl+S.
const saveHandlers = new WeakMap<EditorView, () => void>();
let vimCommandsDefined = false;
function defineVimCommands() {
  if (vimCommandsDefined) return;
  vimCommandsDefined = true;
  Vim.defineEx("write", "w", (cm: { cm6?: EditorView }) => {
    if (cm.cm6) saveHandlers.get(cm.cm6)?.();
  });
}

interface Synced {
  code: string;
  version: Version;
}

interface Conflict {
  code: string;
  version: Version;
  lines: number;
}

export interface CodeEditorProps {
  className?: string;
}

export function CodeEditor({ className }: CodeEditorProps) {
  const deps = useDeps();
  const code = useWb((s) => s.code);
  const change = useWb((s) => s.change);
  const model = useWb((s) => s.model);
  const modelVersion = useWb((s) => s.modelVersion);
  const selection = useWb((s) => s.selection);
  const selectedBy = useWb((s) => s.selectedBy);
  const file = useWb((s) => s.file);

  const host = useRef<HTMLDivElement>(null);
  const viewRef = useRef<EditorView | null>(null);
  const synced = useRef<Synced | null>(null);
  const saving = useRef(false);
  const remotePending = useRef(false);
  const describeTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const flashTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const cursorTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const vimCompartment = useMemo(() => new Compartment(), []);

  const [dirty, setDirty] = useState(false);
  const [vimOn, setVimOn] = useState(readVimPreference);
  const [conflict, setConflict] = useState<Conflict | null>(null);
  const [status, setStatus] = useState<{ kind: "info" | "error"; text: string } | null>(null);
  const [bufferDesc, setBufferDesc] = useState<{ text: string; desc: ModelDescription } | null>(null);
  const [cursor, setCursor] = useState({ line: 1, col: 1 });

  /** Replace the buffer with `next` as a minimal diff; flash the lines that changed. */
  const applyText = useCallback((next: string) => {
    const view = viewRef.current;
    if (!view) return;
    const current = view.state.doc.toString();
    if (current === next) return;
    const lines = changedLines(current, next);
    view.dispatch({
      changes: textChanges(current, next),
      annotations: [fromFile.of(true), Transaction.addToHistory.of(false)],
      effects: flashLines.of(lines),
    });
    if (flashTimer.current) clearTimeout(flashTimer.current);
    flashTimer.current = setTimeout(() => viewRef.current?.dispatch({ effects: clearFlash.of(null) }), FLASH_MS);
  }, []);

  const isDirty = useCallback(() => {
    const view = viewRef.current;
    return !!view && !!synced.current && view.state.doc.toString() !== synced.current.code;
  }, []);

  /** Bring the file's current code (from the store) into the buffer. */
  const reconcile = useCallback(() => {
    const view = viewRef.current;
    const { code: incoming, version, change: last } = deps.getState();
    if (!view || incoming === null || version === null) return;
    const base = synced.current;
    if (!base) {
      view.dispatch({
        changes: { from: 0, to: view.state.doc.length, insert: incoming },
        annotations: [fromFile.of(true), Transaction.addToHistory.of(false)],
      });
      synced.current = { code: incoming, version };
      setDirty(false);
      return;
    }
    if (incoming === base.code) {
      synced.current = { code: incoming, version };
      return;
    }
    const doc = view.state.doc.toString();
    if (doc === base.code) {
      applyText(incoming);
      synced.current = { code: incoming, version };
      setDirty(false);
      setConflict(null);
      return;
    }
    const merged = merge3(base.code, doc, incoming);
    if (merged.ok) {
      applyText(merged.text);
      synced.current = { code: incoming, version };
      setDirty(merged.text !== incoming);
      setConflict(null);
      setStatus({ kind: "info", text: `Merged a change from ${last.source === "gui" ? "the GUI" : last.source} into your unsaved edits.` });
    } else {
      // Keep the user's text and the old base: a save now would be refused (409) and merged again.
      setConflict({ code: incoming, version, lines: merged.conflicts.length });
    }
  }, [applyText, deps]);

  const save = useCallback(async () => {
    const view = viewRef.current;
    const base = synced.current;
    if (!view || !base || saving.current) return;
    const sent = view.state.doc.toString();
    if (sent === base.code && !conflict) {
      setStatus({ kind: "info", text: "No changes to save." });
      return;
    }
    // After a conflict the user chose to keep their text: write it over the file's version.
    const from = conflict ? { code: conflict.code, version: conflict.version } : base;
    saving.current = true;
    setStatus({ kind: "info", text: "Saving…" });
    try {
      const outcome = await saveText(deps, from.code, from.version, sent);
      if (outcome.status === "saved") {
        synced.current = { code: outcome.text, version: outcome.version };
        const now = view.state.doc.toString();
        if (now === sent) applyText(outcome.text);
        else {
          // Typed while saving: keep those keystrokes on top of what was saved.
          const merged = merge3(sent, now, outcome.text);
          if (merged.ok) applyText(merged.text);
        }
        setConflict(null);
        setDirty(isDirty());
        setStatus({ kind: "info", text: outcome.merged ? "Saved, merged with a change made meanwhile." : "Saved." });
      } else {
        setConflict({ code: outcome.fresh.code, version: outcome.fresh.version, lines: outcome.merge.conflicts.length });
        setStatus({ kind: "error", text: "Not saved: the file changed in the same lines." });
      }
    } catch (error) {
      setStatus({ kind: "error", text: `Not saved: ${(error as Error).message}` });
    } finally {
      saving.current = false;
      if (remotePending.current) {
        remotePending.current = false;
        reconcile();
      }
    }
  }, [applyText, conflict, deps, isDirty, reconcile]);

  const saveRef = useRef(save);
  saveRef.current = save;

  const takeFile = useCallback(() => {
    const { code: current, version } = deps.getState();
    if (current === null || version === null) return;
    applyText(current);
    synced.current = { code: current, version };
    setConflict(null);
    setDirty(false);
    setStatus({ kind: "info", text: "Your unsaved edits were replaced by the file." });
  }, [applyText, deps]);

  /** Describe the unsaved buffer (POST /api/describe never writes) for live shape hints. */
  const scheduleDescribe = useCallback(() => {
    if (describeTimer.current) clearTimeout(describeTimer.current);
    describeTimer.current = setTimeout(async () => {
      const view = viewRef.current;
      if (!view || !isDirty()) return;
      const text = view.state.doc.toString();
      try {
        const desc = await deps.client.describe(text);
        if (viewRef.current?.state.doc.toString() === text) setBufferDesc({ text, desc });
      } catch (error) {
        if (viewRef.current?.state.doc.toString() === text) {
          setBufferDesc(null);
          setStatus({ kind: "error", text: (error as Error).message });
        }
      }
    }, DESCRIBE_DELAY);
  }, [deps, isDirty]);

  const bufferDescRef = useRef(bufferDesc);
  bufferDescRef.current = bufferDesc;

  /**
   * The cursor came to rest on a line: select the layer defined or called there, or "line:N"
   * for an op in forward(). Debounced, so arrowing through the file does not drive the stage
   * on every keystroke; it only dispatches to the store, so the editor keeps focus.
   */
  const scheduleCursorSelect = useCallback((line: number) => {
    if (cursorTimer.current) clearTimeout(cursorTimer.current);
    cursorTimer.current = setTimeout(() => {
      cursorTimer.current = null;
      const view = viewRef.current;
      if (!view) return;
      // Line numbers must match the text: the file's description, or the buffer's own.
      const buffer = bufferDescRef.current;
      const desc = !isDirty() ? deps.getState().model
        : buffer && buffer.text === view.state.doc.toString() ? buffer.desc : null;
      const path = selectionAtLine(desc, line);
      if (path && path !== deps.getState().selection) deps.dispatch({ type: "select", path, by: "editor" });
    }, CURSOR_SELECT_DELAY);
  }, [deps, isDirty]);

  // Create the view once.
  useEffect(() => {
    if (!host.current) return undefined;
    defineVimCommands();
    const view = new EditorView({
      parent: host.current,
      state: EditorState.create({
        doc: "",
        extensions: [
          vimCompartment.of(readVimPreference() ? vim() : []),
          lineNumbers(),
          highlightActiveLineGutter(),
          highlightActiveLine(),
          drawSelection(),
          history(),
          indentOnInput(),
          bracketMatching(),
          indentUnit.of("    "),
          EditorState.tabSize.of(4),
          keymap.of([
            { key: "Mod-s", preventDefault: true, run: () => (void saveRef.current(), true) },
            indentWithTab,
            ...defaultKeymap,
            ...historyKeymap,
          ]),
          python(),
          wbTheme,
          wbHighlight,
          annotations(),
          EditorView.contentAttributes.of({ "aria-label": "Model code" }),
          EditorView.updateListener.of((update) => {
            const user = update.transactions.some((tr) => !tr.annotation(fromFile));
            if (update.docChanged && user) {
              const dirtyNow = !!synced.current && update.state.doc.toString() !== synced.current.code;
              setDirty(dirtyNow);
              if (dirtyNow) scheduleDescribe();
              else setBufferDesc(null);
            }
            if (update.selectionSet) {
              const line = update.state.doc.lineAt(update.state.selection.main.head);
              setCursor({ line: line.number, col: update.state.selection.main.head - line.from + 1 });
              if (update.transactions.some((tr) => tr.isUserEvent("select") || tr.isUserEvent("input"))) {
                scheduleCursorSelect(line.number);
              }
            }
          }),
        ],
      }),
    });
    viewRef.current = view;
    saveHandlers.set(view, () => void saveRef.current());
    if (deps.getState().code !== null) reconcile();
    return () => {
      if (describeTimer.current) clearTimeout(describeTimer.current);
      if (flashTimer.current) clearTimeout(flashTimer.current);
      if (cursorTimer.current) clearTimeout(cursorTimer.current);
      saveHandlers.delete(view);
      view.destroy();
      viewRef.current = null;
      synced.current = null;
    };
    // eslint-style note: created once; the callbacks read refs and the store.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // The file changed (or first arrived).
  useEffect(() => {
    if (code === null) return;
    if (saving.current) {
      remotePending.current = true;
      return;
    }
    reconcile();
  }, [code, change.seq, reconcile]);

  // Decorations: the file's description when the buffer is the file, else the buffer's own.
  useEffect(() => {
    const view = viewRef.current;
    if (!view || !synced.current) return;
    const doc = view.state.doc.toString();
    let desc: ModelDescription | null = null;
    if (!dirty && doc === synced.current.code && modelVersion === synced.current.version) desc = model;
    else if (bufferDesc && bufferDesc.text === doc) desc = bufferDesc.desc;
    if (!desc) return; // keep the current decorations (they follow edits) until one arrives
    view.dispatch({ effects: setAnnotations.of(annotationsFor(desc, view.state.doc, selection)) });
  }, [model, modelVersion, bufferDesc, selection, dirty, code]);

  // Selected in the stage or the list: bring its __init__ and forward() lines into view (as
  // much as fits, the definition first). Only on a new selection, never on a model change, and
  // without moving the cursor or taking focus.
  useEffect(() => {
    const view = viewRef.current;
    if (!view || selectedBy === "editor") return;
    const lines = (resolveSelection(deps.getState().model, selection)?.lines ?? []).filter((n) => n <= view.state.doc.lines);
    if (!lines.length) return;
    const from = view.state.doc.line(Math.min(...lines)).from;
    const to = view.state.doc.line(Math.max(...lines)).to;
    view.dispatch({ effects: EditorView.scrollIntoView(EditorSelection.range(to, from), { y: "nearest", yMargin: 48 }) });
  }, [selection, selectedBy, deps]);

  useEffect(() => {
    viewRef.current?.dispatch({ effects: vimCompartment.reconfigure(vimOn ? vim() : []) });
    writeVimPreference(vimOn);
  }, [vimOn, vimCompartment]);

  const name = file ? file.split(/[\\/]/).pop() : "model.py";
  return (
    <div className={`code-editor ${className ?? ""}`}>
      <div className="code-editor__bar">
        <span className="code-editor__file" title={file ?? undefined}>
          {name}
          {dirty ? <span className="code-editor__dirty" title="Unsaved changes"> ●</span> : null}
        </span>
        <span className="code-editor__spacer" />
        <button type="button" className="btn btn--small" onClick={() => void save()} disabled={!dirty && !conflict}
          title="Save to the model file (Ctrl+S, or :w in Vim mode)">
          Save
        </button>
        <label className="toggle" title="Vim keys (remembered in this browser)">
          <input type="checkbox" checked={vimOn} onChange={(e) => setVimOn(e.target.checked)} />
          Vim
        </label>
      </div>
      {conflict ? (
        <div className="code-editor__conflict" role="alert">
          <span>
            The file changed outside, in lines you also edited ({conflict.lines} {conflict.lines === 1 ? "place" : "places"}).
            Your text is kept.
          </span>
          <button type="button" className="btn btn--small" onClick={() => void save()}>Keep mine and save</button>
          <button type="button" className="btn btn--small btn--ghost" onClick={takeFile}>Take the file's version</button>
        </div>
      ) : null}
      <div className="code-editor__host" ref={host} />
      <div className="code-editor__status">
        <span className={status?.kind === "error" ? "is-error" : undefined}>
          {status?.text ?? (dirty ? "Unsaved. Ctrl+S saves to the file." : "In sync with the file.")}
        </span>
        <span className="code-editor__spacer" />
        <span className="mono">Ln {cursor.line}, Col {cursor.col}</span>
      </div>
    </div>
  );
}
