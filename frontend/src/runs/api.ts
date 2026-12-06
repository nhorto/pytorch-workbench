/**
 * Run data for the train and runs views: the endpoints the shared client does not wrap yet
 * (saved snapshots), and hooks that combine stored history with the store's live rows.
 */
import { useEffect, useMemo, useState } from "react";
import type { WbClient } from "../api/client";
import { useDeps, useWb } from "../api/react";
import type { MetricRow, ProbeReport, RunDetails, RunStatus } from "../api/types";
import type { CompareData } from "./compare";
import { mergeMetrics } from "../train/runData";

/** GET /api/runs/{name}/probes: the steps with a saved feature-map snapshot. */
export async function snapshotSteps(client: WbClient, name: string): Promise<number[]> {
  const body = await client.request<{ run: string; steps: number[] }>("GET", `runs/${encodeURIComponent(name)}/probes`);
  return body.steps;
}

/** GET /api/runs/{name}/probes/{step}: one snapshot (wb.probe/1 plus `step`). */
export function snapshot(client: WbClient, name: string, step: number): Promise<ProbeReport & { step: number }> {
  return client.request("GET", `runs/${encodeURIComponent(name)}/probes/${step}`);
}

export function compareRuns(client: WbClient, a: string, b: string): Promise<CompareData> {
  return client.compare(a, b) as unknown as Promise<CompareData>;
}

export interface RunView {
  details: RunDetails | null;
  rows: MetricRow[];
  status: RunStatus | null;
  error: string | null;
  reload: () => void;
}

/**
 * A run's run.json and metrics: fetched once (and again when its status changes, to pick up
 * final metrics and checkpoints), with live `metrics` rows from the store merged in.
 */
export function useRun(name: string | null): RunView {
  const { client } = useDeps();
  const live = useWb((s) => (name ? s.metrics[name] : undefined));
  const liveStatus = useWb((s) => (name ? s.runs[name]?.status ?? null : null));
  const [details, setDetails] = useState<RunDetails | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (!name) {
      setDetails(null);
      return undefined;
    }
    let stale = false;
    client.run(name)
      .then((d) => { if (!stale) { setDetails(d); setError(null); } })
      .catch((e: Error) => { if (!stale) setError(e.message); });
    return () => { stale = true; };
  }, [client, name, liveStatus, tick]);

  const current = details && details.run.name === name ? details : null;
  const rows = useMemo(() => mergeMetrics(current?.metrics, live), [current, live]);
  return {
    details: current,
    rows,
    status: liveStatus ?? current?.run.status ?? null,
    error,
    reload: () => setTick((t) => t + 1),
  };
}
