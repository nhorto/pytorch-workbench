/**
 * Two runs side by side (GET /api/runs/{a}/compare/{b}, as `wb compare --json`): the settings
 * that differ, the layer-level code changes and the line diff, final and best metrics, and
 * their loss and accuracy curves on one chart each.
 */
import { useEffect, useMemo, useState } from "react";
import { useDeps } from "../api/react";
import { Chart, type ChartSeries } from "../train/Chart";
import { formatMetric } from "../train/runData";
import { compareRuns, useRun } from "./api";
import { diffLines, overlay, showValue, type CompareData } from "./compare";

const A = "#65c8d0";
const B = "#eb8423";

export function CompareRuns({ a, b }: { a: string; b: string }) {
  const { client } = useDeps();
  const [data, setData] = useState<CompareData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const runA = useRun(a);
  const runB = useRun(b);

  useEffect(() => {
    let stale = false;
    setData(null);
    compareRuns(client, a, b)
      .then((d) => { if (!stale) { setData(d); setError(null); } })
      .catch((e: Error) => { if (!stale) setError(e.message); });
    return () => { stale = true; };
  }, [client, a, b, runA.status, runB.status]);

  const series = (key: string): ChartSeries[] => [
    { label: `${a} ${key}`, color: A, points: key.startsWith("val") },
    { label: `${b} ${key}`, color: B, dash: true, points: key.startsWith("val") },
  ];
  const acc = useMemo(() => overlay(runA.rows, runB.rows, "val/acc"), [runA.rows, runB.rows]);
  const loss = useMemo(() => overlay(runA.rows, runB.rows, "train/loss"), [runA.rows, runB.rows]);
  const metricKeys = data ? Object.keys(data.metrics) : [];

  return (
    <div className="compare">
      <div className="compare__head">
        <span className="section-title">Compare</span>
        <span className="mono"><span style={{ color: A }}>{a}</span> <span className="muted">vs</span> <span style={{ color: B }}>{b}</span></span>
      </div>
      {error ? <p className="small is-error">{error}</p> : null}
      <div className="dashboard__charts">
        <Chart title="Validation accuracy" series={series("val/acc")} data={acc} percent />
        <Chart title="Train loss" series={series("train/loss")} data={loss} log />
      </div>
      {!data ? (error ? null : <p className="muted small">Comparing…</p>) : (
        <div className="compare__grid">
          <section>
            <h3 className="compare__title">Settings</h3>
            {data.config.length ? (
              <table className="compare-table">
                <thead><tr><th>setting</th><th style={{ color: A }}>{a}</th><th style={{ color: B }}>{b}</th></tr></thead>
                <tbody>
                  {data.config.map((c) => (
                    <tr key={c.key}><td className="mono">{c.key}</td><td className="mono">{showValue(c.a)}</td><td className="mono">{showValue(c.b)}</td></tr>
                  ))}
                </tbody>
              </table>
            ) : <p className="muted small">Same settings.</p>}
            <h3 className="compare__title">Metrics</h3>
            <table className="compare-table">
              <thead><tr><th>metric</th><th style={{ color: A }}>{a} final</th><th style={{ color: B }}>{b} final</th><th>best a / b</th></tr></thead>
              <tbody>
                {metricKeys.map((k) => {
                  const m = data.metrics[k];
                  return (
                    <tr key={k}>
                      <td className="mono">{k}</td>
                      <td className="mono">{formatMetric(m.a_final, k)}</td>
                      <td className="mono">{formatMetric(m.b_final, k)}</td>
                      <td className="mono muted">{formatMetric(m.a_best, k)} / {formatMetric(m.b_best, k)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </section>
          <section>
            <h3 className="compare__title">Code <span className="muted small">{data.code.summary}</span></h3>
            {data.code.layers.length ? (
              <ul className="compare__layers">
                {data.code.layers.map((l) => <li key={l.text} className={`change change--${l.kind}`}>{l.text}</li>)}
              </ul>
            ) : null}
            {data.code.diff ? (
              <pre className="code-diff">
                {diffLines(data.code.diff).map((l, i) => <div key={i} className={`code-diff__${l.kind}`}>{l.text || " "}</div>)}
              </pre>
            ) : data.code.same ? <p className="muted small">The code is the same.</p> : null}
          </section>
        </div>
      )}
    </div>
  );
}
