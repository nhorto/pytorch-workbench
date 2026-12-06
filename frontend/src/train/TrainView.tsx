/**
 * The Train tab: settings and Start/Stop on the left, the live dashboard of the run being
 * trained (or the latest one) on the right.
 */
import { useEffect, useMemo, useState } from "react";
import { refreshRuns } from "../api/actions";
import { useDeps, useWb } from "../api/react";
import { RunDashboard } from "./RunDashboard";
import { TrainPanel } from "./TrainPanel";
import { liveRuns } from "./runData";
import "./train.css";

export function TrainView() {
  const deps = useDeps();
  const runs = useWb((s) => s.runs);
  const live = useMemo(() => liveRuns(runs), [runs]);
  const names = useMemo(() => Object.values(runs)
    .sort((a, b) => String(b.started_at ?? "").localeCompare(String(a.started_at ?? "")))
    .map((r) => r.name), [runs]);
  const [picked, setPicked] = useState<string | null>(null);

  useEffect(() => {
    refreshRuns(deps).catch(() => undefined);
  }, [deps]);

  // A run that ends changes its summary (best accuracy, duration): refresh the list.
  const statuses = Object.values(runs).map((r) => `${r.name}:${r.status}`).join(",");
  useEffect(() => {
    const timer = setTimeout(() => refreshRuns(deps).catch(() => undefined), 300);
    return () => clearTimeout(timer);
  }, [statuses, deps]);

  const shown = picked && runs[picked] ? picked : live[0] ?? names[0] ?? picked;

  return (
    <div className="train-view">
      <aside className="train-view__side">
        <TrainPanel live={live} onStarted={setPicked} />
      </aside>
      <section className="train-view__main" aria-label="Run dashboard">
        <div className="train-view__picker">
          <label className="small muted">
            Run{" "}
            <select value={shown ?? ""} onChange={(e) => setPicked(e.target.value || null)} disabled={!names.length}>
              {!names.length ? <option value="">no runs yet</option> : null}
              {names.map((n) => <option key={n} value={n}>{n}{runs[n]?.status === "running" ? " (training)" : ""}</option>)}
            </select>
          </label>
        </div>
        {shown ? <RunDashboard key={shown} name={shown} /> : (
          <div className="empty-state">
            <p>No runs yet.</p>
            <p className="muted small">Pick a dataset and start training: loss and accuracy update here live, and every checkpoint saves a feature-map snapshot you can scrub.</p>
          </div>
        )}
      </section>
    </div>
  );
}
