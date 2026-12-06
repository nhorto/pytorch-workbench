/** The server's edit history, newest first, with revert. Undo/redo live in the header. */
import { useState } from "react";
import { moveHistory } from "../api/actions";
import { useDeps, useWb } from "../api/react";

const SOURCE_LABEL: Record<string, string> = {
  gui: "GUI",
  code: "Editor",
  external: "Outside",
  restore: "Restore",
};

function time(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function HistoryPanel({ limit = 50 }: { limit?: number }) {
  const deps = useDeps();
  const history = useWb((s) => s.history);
  const version = useWb((s) => s.version);
  const [busy, setBusy] = useState(false);
  const rows = history.slice(-limit).reverse();

  const revert = async (id: string) => {
    setBusy(true);
    try {
      await moveHistory(deps, { revert: id });
    } catch (error) {
      deps.dispatch({ type: "notice", kind: "error", text: (error as Error).message });
    } finally {
      setBusy(false);
    }
  };

  if (!rows.length) return <p className="muted pad small">No edits yet.</p>;
  return (
    <ol className="history" reversed>
      {rows.map((entry) => (
        <li key={entry.id} className={entry.after === version ? "is-current" : undefined}>
          <span className={`history__source history__source--${entry.source}`}>{SOURCE_LABEL[entry.source] ?? entry.source}</span>
          <span className="history__summary" title={entry.summary}>{entry.summary}</span>
          <span className="history__time muted mono">{time(entry.time)}</span>
          <button type="button" className="btn btn--tiny btn--ghost" disabled={busy || entry.after === version}
            title="Put the file back to how it was after this edit" onClick={() => void revert(entry.id)}>
            Revert
          </button>
        </li>
      ))}
    </ol>
  );
}
