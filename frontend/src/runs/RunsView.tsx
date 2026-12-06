/**
 * The Runs tab: every run in runs/ (GET /api/runs) with its status, best validation accuracy
 * and what changed in the code since the run before it. Open one for its dashboard, snapshot
 * scrubber and restore; tick two to compare them.
 */
import { useEffect, useMemo, useState } from "react";
import { refreshRuns } from "../api/actions";
import { useDeps, useWb } from "../api/react";
import type { RunRow } from "../api/types";
import { RunDashboard, StatusPill } from "../train/RunDashboard";
import { formatDuration, formatMetric } from "../train/runData";
import "../train/train.css";
import { CompareRuns } from "./CompareRuns";
import type { LayerChange } from "./compare";
import { RestorePanel } from "./RestorePanel";

export function RunsView() {
  const deps = useDeps();
  const runs = useWb((s) => s.runs);
  const [open, setOpen] = useState<string | null>(null);
  const [ticked, setTicked] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);

  const statuses = Object.values(runs).map((r) => `${r.name}:${r.status}`).join(",");
  useEffect(() => {
    refreshRuns(deps).then(() => setError(null)).catch((e: Error) => setError(e.message));
  }, [deps, statuses]);

  const rows = useMemo(() => Object.values(runs)
    .sort((a, b) => String(b.started_at ?? "").localeCompare(String(a.started_at ?? ""))) as (Partial<RunRow> & { name: string })[],
  [runs]);
  const shown = open && runs[open] ? open : rows[0]?.name ?? null;
  const tick = (name: string) => setTicked((t) => (t.includes(name) ? t.filter((n) => n !== name) : [...t.slice(-1), name]));
  const pair = ticked.length === 2 && ticked.every((n) => runs[n]) ? ticked : null;

  return (
    <div className="runs-view">
      <section className="runs-view__list" aria-label="Runs">
        <div className="runs-view__head">
          <span className="section-title">Runs</span>
          <span className="muted small">{pair ? `comparing ${pair[0]} and ${pair[1]}` : "tick two runs to compare them"}</span>
        </div>
        {error ? <p className="small is-error pad">{error}</p> : null}
        {!rows.length ? <p className="muted small pad">No runs yet: start one in the Train tab, or with <code>wb train</code>.</p> : (
          <table className="runs-table">
            <thead>
              <tr>
                <th aria-label="Compare" />
                <th>run</th>
                <th>status</th>
                <th className="num">step</th>
                <th className="num">best val acc</th>
                <th className="num">time</th>
                <th>code vs the run before</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.name} className={r.name === shown && !pair ? "is-open" : ""} onClick={() => { setOpen(r.name); setTicked((t) => (t.length === 2 ? [] : t)); }}>
                  <td onClick={(e) => e.stopPropagation()}>
                    <input type="checkbox" aria-label={`Compare ${r.name}`} checked={ticked.includes(r.name)} onChange={() => tick(r.name)} />
                  </td>
                  <td className="mono">{r.name}{parentName(r.parent) ? <span className="muted small" title="resumed from"> ← {parentName(r.parent)}</span> : null}</td>
                  <td><StatusPill status={r.status ?? null} /></td>
                  <td className="num mono">{r.step ?? "–"}</td>
                  <td className="num mono">
                    {formatMetric(r.best_val_acc ?? null, "val/acc")}
                    {r.best_val_acc_step !== null && r.best_val_acc_step !== undefined ? <span className="muted small"> @{r.best_val_acc_step}</span> : null}
                  </td>
                  <td className="num mono">{formatDuration(r.duration_s ?? null)}</td>
                  <td className="runs-table__changes small">
                    <Changes summary={r.changes} layers={r.layer_changes as LayerChange[] | undefined} against={r.compared_to ?? null} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
      <section className="runs-view__detail" aria-label={pair ? "Comparison" : "Run"}>
        {pair ? <CompareRuns a={pair[0]} b={pair[1]} /> : shown ? (
          <>
            <RunDashboard key={shown} name={shown} />
            <RestorePanel key={`restore-${shown}`} name={shown} />
          </>
        ) : null}
      </section>
    </div>
  );
}

/** run.json's `parent` is {run, step} (a resumed run); the type says string. */
function parentName(parent: unknown): string | null {
  if (typeof parent === "string") return parent;
  if (parent && typeof parent === "object" && "run" in parent) {
    const p = parent as { run: unknown; step?: unknown };
    return `${String(p.run)}${p.step !== undefined && p.step !== null ? `@${String(p.step)}` : ""}`;
  }
  return null;
}

function Changes({ summary, layers, against }: { summary?: string; layers?: LayerChange[]; against: string | null }) {
  if (!summary) return <span className="muted">–</span>;
  return (
    <span title={against ? `compared with ${against}` : undefined}>
      {layers?.length ? layers.map((l) => (
        <span key={l.text} className={`change change--${l.kind}`}>{l.text}</span>
      )) : <span className={summary === "same code" || summary === "first run" ? "muted" : ""}>{summary}</span>}
    </span>
  );
}
