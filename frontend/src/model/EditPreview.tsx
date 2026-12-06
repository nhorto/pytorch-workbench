/** The dry run of a typed edit: what it does, the ripple, and the diff. Apply or cancel. */
import { useEffect, useMemo, useRef } from "react";
import { diffRows } from "../api/diff";
import type { EditNote } from "../api/types";
import { describeIntent, type EditFlow } from "./useEditFlow";

const NOTE_LABEL: Record<string, string> = { edit: "Edit", ripple: "Ripple", shape: "Shape", warning: "Warning" };

export function EditPreview({ flow }: { flow: EditFlow }) {
  const { preview, intent, busy, error, note } = flow;
  const applyButton = useRef<HTMLButtonElement>(null);
  const rows = useMemo(() => (preview ? diffRows(preview.baseCode, preview.result.code, 2) : []), [preview]);

  useEffect(() => {
    if (preview && !busy) applyButton.current?.focus();
  }, [preview, busy]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") flow.cancel();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [flow]);

  if (!intent) return null;
  const notes: EditNote[] = preview?.result.notes ?? [];
  const unchanged = preview && !preview.result.changed;

  return (
    <div className="preview-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget) flow.cancel(); }}>
      <section className="preview" role="dialog" aria-modal="true" aria-label="Edit preview">
        <header className="preview__head">
          <span className="preview__title">{describeIntent(intent)}</span>
          <span className="muted small">{busy ? "Working…" : "Dry run: nothing is written until you apply."}</span>
        </header>
        {note ? <p className="preview__note">{note}</p> : null}
        {error ? <p className="preview__error" role="alert">{error}</p> : null}
        {notes.length ? (
          <ul className="notes">
            {notes.map((n, i) => (
              <li key={i} className={`note note--${n.kind}`}>
                <span className="note__kind">{NOTE_LABEL[n.kind] ?? n.kind}</span>
                <span className="note__text mono">{n.text}</span>
                {n.line ? <span className="note__line muted mono">line {n.line}</span> : null}
              </li>
            ))}
          </ul>
        ) : null}
        {preview && preview.result.changed ? (
          <div className="diff mono" aria-label="Diff">
            {rows.map((row, i) => row.kind === "gap" ? (
              <div key={i} className="diff__gap">⋯ {row.lines} unchanged {row.lines === 1 ? "line" : "lines"}</div>
            ) : (
              <div key={i} className={`diff__row diff__row--${row.kind}`}>
                <span className="diff__num">{row.oldLine ?? ""}</span>
                <span className="diff__num">{row.newLine ?? ""}</span>
                <span className="diff__sign">{row.kind === "add" ? "+" : row.kind === "del" ? "-" : " "}</span>
                <span className="diff__text">{row.text || " "}</span>
              </div>
            ))}
          </div>
        ) : null}
        {unchanged ? <p className="muted">This edit changes nothing.</p> : null}
        <footer className="preview__foot">
          <button type="button" className="btn btn--ghost" onClick={flow.cancel}>Cancel</button>
          <button type="button" ref={applyButton} className="btn btn--primary"
            disabled={busy || !preview || !preview.result.changed}
            onClick={() => void flow.apply()}>
            Apply to {preview ? "model.py" : "file"}
          </button>
        </footer>
      </section>
    </div>
  );
}
