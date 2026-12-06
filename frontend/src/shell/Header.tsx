/** File name, connection state, undo/redo. */
import { useEffect, useState } from "react";
import { moveHistory, type HistoryMoveKind } from "../api/actions";
import { useDeps, useLive, useWb } from "../api/react";
import { undoState } from "../api/store";

const CONNECTION_LABEL = {
  connecting: "Connecting",
  live: "Live",
  sse: "Live (events)",
  reconnecting: "Reconnecting",
  offline: "Offline",
} as const;

export function Header() {
  const deps = useDeps();
  const live = useLive();
  const file = useWb((s) => s.file);
  const connection = useWb((s) => s.connection);
  const history = useWb((s) => s.history);
  const notice = useWb((s) => s.notice);
  const [busy, setBusy] = useState(false);
  const { canUndo, canRedo, undo, redo } = undoState(history);

  const move = async (kind: HistoryMoveKind) => {
    setBusy(true);
    try {
      await moveHistory(deps, kind);
    } catch (error) {
      deps.dispatch({ type: "notice", kind: "error", text: (error as Error).message });
    } finally {
      setBusy(false);
    }
  };

  // Ctrl/Cmd+Z and Shift+Ctrl/Cmd+Z outside the code editor (it has its own text undo).
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target?.closest(".cm-editor, input, textarea, select")) return;
      if (!(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== "z") return;
      event.preventDefault();
      void move(event.shiftKey ? "redo" : "undo");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  useEffect(() => {
    if (!notice) return undefined;
    const timer = setTimeout(() => deps.dispatch({ type: "clearNotice" }), notice.kind === "error" ? 8000 : 4000);
    return () => clearTimeout(timer);
  }, [notice, deps]);

  const name = file ? file.split(/[\\/]/).pop() : "model.py";
  const retry = connection.state === "reconnecting" && connection.retryIn
    ? ` in ${Math.ceil(connection.retryIn / 1000)}s` : "";
  return (
    <header className="app-header">
      <div className="app-header__brand">wb</div>
      <div className="app-header__file" title={file ?? undefined}>
        <span>{name}</span>
        <span className="muted mono small">{file}</span>
      </div>
      <div className="app-header__spacer" />
      {notice ? (
        <div className={`app-header__notice${notice.kind === "error" ? " is-error" : ""}`} role="status">{notice.text}</div>
      ) : null}
      <div className="app-header__history">
        <button type="button" className="btn btn--small" disabled={busy || !canUndo} onClick={() => void move("undo")}
          title={undo ? `Undo: ${undo}` : "Nothing to undo"}>
          Undo
        </button>
        <button type="button" className="btn btn--small" disabled={busy || !canRedo} onClick={() => void move("redo")}
          title={redo ? `Redo: ${redo}` : "Nothing to redo"}>
          Redo
        </button>
      </div>
      <button type="button" className={`connection connection--${connection.state}`}
        onClick={() => live.reconnectNow()} title={connection.transport ? `via ${connection.transport === "ws" ? "WebSocket" : "Server-Sent Events"}` : "Click to retry now"}>
        <span className="connection__dot" />
        {CONNECTION_LABEL[connection.state]}{retry}
      </button>
    </header>
  );
}
