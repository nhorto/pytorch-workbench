/**
 * Pure helpers for the runs view: the shape of GET /api/runs/{a}/compare/{b}, a metric overlay
 * of two runs on one step axis, and checkpoint choices for restore.
 */
import type { MetricRow } from "../api/types";
import { num } from "../train/runData";

export interface LayerChange {
  kind: string;
  text: string;
  path?: string;
}

/** `wb compare --json` (src/wb/runs_cli.py compare_data). */
export interface CompareData {
  a: { name: string; status: string };
  b: { name: string; status: string };
  config: { key: string; a: unknown; b: unknown }[];
  code: { same: boolean | null; layers: LayerChange[]; summary: string; diff?: string; lines?: { added: number; removed: number } | null };
  metrics: Record<string, { a_final: number | null; b_final: number | null; a_best: number | null; b_best: number | null }>;
  evals: { step: number; a: Record<string, number> | null; b: Record<string, number> | null }[];
}

/** One step axis for both runs and `key` from each (null where a run has no value there). */
export function overlay(a: MetricRow[], b: MetricRow[], key: string): [number[], (number | null)[], (number | null)[]] {
  const va = new Map<number, number>();
  const vb = new Map<number, number>();
  for (const r of a) { const v = num(r[key]); if (v !== null) va.set(r.step, v); }
  for (const r of b) { const v = num(r[key]); if (v !== null) vb.set(r.step, v); }
  const steps = [...new Set([...va.keys(), ...vb.keys()])].sort((x, y) => x - y);
  return [steps, steps.map((s) => va.get(s) ?? null), steps.map((s) => vb.get(s) ?? null)];
}

/** A config value as the CLI shows it. */
export function showValue(v: unknown): string {
  if (v === null || v === undefined) return "–";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

/** Which unified-diff lines are additions, removals or context. */
export function diffLines(diff: string | undefined): { kind: "add" | "del" | "hunk" | "ctx" | "head"; text: string }[] {
  if (!diff) return [];
  return diff.split("\n").filter((l, i, all) => l || i < all.length - 1).map((text) => {
    if (text.startsWith("+++") || text.startsWith("---")) return { kind: "head", text };
    if (text.startsWith("@@")) return { kind: "hunk", text };
    if (text.startsWith("+")) return { kind: "add", text };
    if (text.startsWith("-")) return { kind: "del", text };
    return { kind: "ctx", text };
  });
}

export interface Checkpoint {
  step: number;
  epoch?: number;
  metrics?: Record<string, number>;
}

/** The checkpoints a run can be restored to, newest first. */
export function checkpointsOf(meta: Record<string, unknown> | null | undefined): Checkpoint[] {
  const list = Array.isArray(meta?.checkpoints) ? (meta!.checkpoints as Checkpoint[]) : [];
  return list.filter((c) => typeof c?.step === "number").slice().sort((x, y) => y.step - x.step);
}
