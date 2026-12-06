/**
 * What the stage's feature maps are computed from: a synthetic hand-drawn digit 0-9, or a real
 * dataset sample (GET /api/probe?sample=mnist:123 or fake:val:2). Shows "probing…", the
 * prediction, or a quiet error (the stage keeps its shapes-only view then).
 */
import { useEffect, useState, type FormEvent } from "react";
import { useDeps, useWb } from "../api/react";
import type { ProbeQuery } from "../api/types";

const DATASETS = ["mnist", "fashion-mnist", "fake"] as const;
const SPLITS = ["test", "val", "train"] as const;

/** Parses "NAME[:SPLIT]:INDEX" (the server's --sample syntax). */
export function parseSample(sample: string): { dataset: string; split: string; index: number } | null {
  const parts = sample.split(":");
  if (parts.length < 2 || parts.length > 3) return null;
  const index = Number(parts.at(-1));
  if (!Number.isInteger(index) || index < 0) return null;
  return { dataset: parts[0]!, split: parts.length === 3 ? parts[1]! : "test", index };
}

function topPrediction(report: unknown): string | null {
  const top = (report as { prediction?: { top?: Array<{ class: number; prob: number }> } } | null)?.prediction?.top?.[0];
  return top ? `predicts ${top.class} (${Math.round(top.prob * 100)}%)` : null;
}

/** What else to say about the input when there is no label or prediction (a token model). */
function inputNote(report: unknown): string | null {
  const input = (report as { input?: { source?: string; notes?: string[] } } | null)?.input;
  if (!input) return null;
  const note = input.notes?.[0];
  if (input.source === "tokens") return `tokens: ${note ?? "synthetic"} (digit and sample are for image inputs)`;
  return note ?? "probed";
}

function inputLabel(report: unknown): string | null {
  const input = (report as { input?: { label?: number; class_name?: string } } | null)?.input;
  if (input?.label === undefined || input.label === null) return null;
  return `label ${input.class_name ?? input.label}`;
}

export function ProbeControl() {
  const deps = useDeps();
  const query = useWb((s) => s.probe.query);
  const loading = useWb((s) => s.probe.loading);
  const error = useWb((s) => s.probe.error);
  const report = useWb((s) => s.probe.report);
  const sample = query.sample ? parseSample(query.sample) : null;
  const [mode, setMode] = useState<"digit" | "sample">(query.sample ? "sample" : "digit");
  const [dataset, setDataset] = useState(sample?.dataset ?? "mnist");
  const [split, setSplit] = useState(sample?.split ?? "test");
  const [index, setIndex] = useState(String(sample?.index ?? 0));

  useEffect(() => setMode(query.sample ? "sample" : "digit"), [query.sample]);

  const setQuery = (next: ProbeQuery) => deps.dispatch({ type: "probe", probe: { query: next } });
  const digit = query.sample ? null : query.digit ?? 7;
  const submitSample = (event?: FormEvent) => {
    event?.preventDefault();
    const n = Number(index);
    if (Number.isInteger(n) && n >= 0) setQuery({ sample: `${dataset}:${split}:${n}` });
  };

  const status = loading
    ? <span className="probe-control__status is-busy">probing…</span>
    : error
      ? <span className="probe-control__status is-error" title={error}>probe failed: {error}</span>
      : report
        ? <span className="probe-control__status" title={inputNote(report) ?? undefined}>
          {[inputLabel(report), topPrediction(report)].filter(Boolean).join(" · ") || inputNote(report)}
        </span>
        : <span className="probe-control__status">shapes only</span>;

  return (
    <div className="probe-control" aria-label="Probe input">
      <div className="probe-control__row">
        <span className="probe-control__title">Input</span>
        <div className="segmented" role="radiogroup" aria-label="Probe input kind">
          <button type="button" role="radio" aria-checked={mode === "digit"} onClick={() => {
            setMode("digit");
            if (query.sample) setQuery({ digit: 7 });
          }}>Digit</button>
          <button type="button" role="radio" aria-checked={mode === "sample"} onClick={() => setMode("sample")}>Sample</button>
        </div>
      </div>
      {mode === "digit" ? (
        <div className="probe-control__digits" role="radiogroup" aria-label="Synthetic digit">
          {Array.from({ length: 10 }, (_, d) => (
            <button key={d} type="button" role="radio" aria-checked={digit === d} title={`Hand-drawn digit ${d}`}
              onClick={() => setQuery({ digit: d })}>{d}</button>
          ))}
        </div>
      ) : (
        <form className="probe-control__sample" onSubmit={submitSample}>
          <select aria-label="Dataset" value={dataset} onChange={(e) => setDataset(e.target.value)}>
            {DATASETS.map((d) => <option key={d} value={d}>{d}</option>)}
          </select>
          <select aria-label="Split" value={split} onChange={(e) => setSplit(e.target.value)}>
            {SPLITS.map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
          <input aria-label="Sample index" className="mono" inputMode="numeric" value={index}
            onChange={(e) => setIndex(e.target.value.replace(/\D/g, ""))} />
          <button type="submit" className="btn btn--tiny">Probe</button>
        </form>
      )}
      <div className="probe-control__row">{status}</div>
    </div>
  );
}
