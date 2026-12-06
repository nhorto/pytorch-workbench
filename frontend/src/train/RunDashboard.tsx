/**
 * One run's dashboard: status, step/total with ETA, health read from the metrics, loss and
 * accuracy charts (stored history plus live `metrics` rows), and the snapshot scrubber.
 * Read-only: nothing here edits code or settings.
 */
import { useMemo, useState } from "react";
import { SnapshotScrubber } from "../runs/SnapshotScrubber";
import { useRun } from "../runs/api";
import { Chart, type ChartSeries } from "./Chart";
import { formatDuration, formatMetric, healthOf, lastOf, progressOf, seriesOf } from "./runData";

const TRAIN = "#65c8d0";
const VAL = "#b5de2b";
const LOSS: ChartSeries[] = [
  { label: "train/loss", color: TRAIN },
  { label: "val/loss", color: VAL, dash: true, points: true },
];
const ACC: ChartSeries[] = [
  { label: "train/acc", color: TRAIN },
  { label: "val/acc", color: VAL, dash: true, points: true },
];

export function StatusPill({ status }: { status: string | null }) {
  return <span className={`run-pill run-pill--${status ?? "unknown"}`}>{status ?? "…"}</span>;
}

export function RunDashboard({ name, scrubber = true }: { name: string; scrubber?: boolean }) {
  const run = useRun(name);
  const [marker, setMarker] = useState<number | null>(null);
  const meta = run.details?.run ?? null;
  const status = run.status;
  const progress = progressOf(meta, run.rows, status ?? "");
  const health = healthOf(run.rows, meta, status ?? "");
  const loss = useMemo(() => seriesOf(run.rows, ["train/loss", "val/loss"]), [run.rows]);
  const acc = useMemo(() => seriesOf(run.rows, ["train/acc", "val/acc"]), [run.rows]);
  const config = (meta?.config ?? {}) as Record<string, unknown>;
  const valAcc = lastOf(run.rows, "val/acc");
  const trainLoss = lastOf(run.rows, "train/loss");

  return (
    <div className="dashboard">
      <div className="dashboard__head">
        <span className="dashboard__name mono">{name}</span>
        <StatusPill status={status} />
        <span className="muted small mono">
          {[config.dataset, config.optimizer, config.lr !== undefined ? `lr ${config.lr}` : null,
            config.batch_size !== undefined ? `batch ${config.batch_size}` : null].filter(Boolean).join(" · ")}
        </span>
      </div>
      <div className="dashboard__progress">
        <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={progress.total ?? undefined}
          aria-valuenow={progress.step}>
          <div className={`progress__bar progress__bar--${status ?? "unknown"}`} style={{ width: `${(progress.fraction ?? 0) * 100}%` }} />
        </div>
        <div className="dashboard__numbers mono small">
          <span>step <b>{progress.step}</b>{progress.total !== null ? ` / ${progress.total}` : ""}</span>
          {status === "running" ? <span>ETA <b>{formatDuration(progress.eta)}</b></span> : null}
          <span>{status === "running" ? "elapsed" : "took"} {formatDuration(progress.elapsed)}</span>
          {progress.rate ? <span>{progress.rate.toFixed(1)} steps/s</span> : null}
          <span>loss <b>{formatMetric(trainLoss?.value, "train/loss")}</b></span>
          <span>val acc <b>{formatMetric(valAcc?.value, "val/acc")}</b></span>
        </div>
      </div>
      <ul className="health" aria-label="Health">
        {health.map((h) => <li key={h.text} className={`health__item health__item--${h.level}`}>{h.text}</li>)}
        {run.error ? <li className="health__item health__item--error">{run.error}</li> : null}
      </ul>
      <div className="dashboard__charts">
        <Chart title="Loss" series={LOSS} data={loss} log marker={marker} />
        <Chart title="Accuracy" series={ACC} data={acc} percent marker={marker} />
      </div>
      {scrubber ? <SnapshotScrubber run={name} live={status === "running"} onStep={setMarker} /> : null}
    </div>
  );
}
