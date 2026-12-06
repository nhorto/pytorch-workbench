/**
 * Pure helpers for the training views: the trainer's settings form, merging stored and live
 * metric rows, chart series, progress and ETA, and health checks read from the metrics.
 */
import type { MetricRow, RunStatus } from "../api/types";

// ---------------------------------------------------------------- settings (TrainConfig)

export const DATASETS = ["mnist", "fashion-mnist", "fake"] as const;
export const OPTIMIZERS = ["sgd", "adam", "adamw"] as const;

/** The form, as strings from inputs. Names follow src/wb/train.py TrainConfig. */
export interface TrainForm {
  dataset: string;
  /** "steps": max_steps; "epochs": epochs */
  length: "steps" | "epochs";
  max_steps: string;
  epochs: string;
  lr: string;
  optimizer: string;
  momentum: string;
  batch_size: string;
  name: string;
  checkpoint_every: string;
  eval_every: string;
  log_every: string;
  seed: string;
}

/** TrainConfig's defaults (and a short run, so trying it out is quick). */
export const DEFAULT_FORM: TrainForm = {
  dataset: "mnist", length: "steps", max_steps: "300", epochs: "1", lr: "0.01", optimizer: "sgd",
  momentum: "0.9", batch_size: "64", name: "", checkpoint_every: "200", eval_every: "200", log_every: "20",
  seed: "1",
};

const NAME = /^[A-Za-z0-9._-]+$/;

/**
 * The POST /api/train body for a form, or the problems with it (by field). Only settings that
 * differ from nothing are sent; the trainer fills in its own defaults for the rest.
 */
export function buildTrainConfig(form: TrainForm): { config: Record<string, unknown>; errors: Record<string, string> } {
  const errors: Record<string, string> = {};
  const config: Record<string, unknown> = { dataset: form.dataset };
  const int = (key: keyof TrainForm, min: number, label: string) => {
    const text = form[key].trim();
    const v = Number(text);
    if (!text || !Number.isInteger(v) || v < min) errors[key] = `${label} should be a whole number ≥ ${min}`;
    return v;
  };
  if (!(DATASETS as readonly string[]).includes(form.dataset)) errors.dataset = "pick a dataset";
  if (form.length === "steps") config.max_steps = int("max_steps", 1, "Steps");
  else config.epochs = int("epochs", 1, "Epochs");
  const lr = Number(form.lr.trim());
  if (!form.lr.trim() || !(lr > 0) || !Number.isFinite(lr)) errors.lr = "Learning rate should be a number > 0";
  config.lr = lr;
  if (!(OPTIMIZERS as readonly string[]).includes(form.optimizer)) errors.optimizer = "pick an optimizer";
  config.optimizer = form.optimizer;
  if (form.optimizer === "sgd") {
    const m = Number(form.momentum.trim());
    if (!form.momentum.trim() || !(m >= 0 && m < 1)) errors.momentum = "Momentum should be in [0, 1)";
    config.momentum = m;
  }
  config.batch_size = int("batch_size", 1, "Batch size");
  config.checkpoint_every = int("checkpoint_every", 1, "Checkpoint interval");
  config.eval_every = int("eval_every", 1, "Validation interval");
  config.log_every = int("log_every", 1, "Log interval");
  config.seed = int("seed", 0, "Seed");
  const name = form.name.trim();
  if (name) {
    if (!NAME.test(name) || name === "." || name === "..") errors.name = "Use letters, numbers, '-', '_' or '.'";
    config.name = name;
  }
  return { config, errors };
}

/** A run's stored config back into the form (to train again with the same settings). */
export function formFromConfig(config: Record<string, unknown> | null | undefined): TrainForm {
  const f = { ...DEFAULT_FORM };
  if (!config) return f;
  const s = (v: unknown, d: string) => (v === null || v === undefined ? d : String(v));
  f.dataset = s(config.dataset, f.dataset);
  f.length = config.max_steps !== null && config.max_steps !== undefined ? "steps" : "epochs";
  f.max_steps = s(config.max_steps, f.max_steps);
  f.epochs = s(config.epochs, f.epochs);
  f.lr = s(config.lr, f.lr);
  f.optimizer = s(config.optimizer, f.optimizer);
  f.momentum = s(config.momentum, f.momentum);
  f.batch_size = s(config.batch_size, f.batch_size);
  f.checkpoint_every = s(config.checkpoint_every, f.checkpoint_every);
  f.eval_every = s(config.eval_every, f.eval_every);
  f.log_every = s(config.log_every, f.log_every);
  f.seed = s(config.seed, f.seed);
  return f;
}

// ---------------------------------------------------------------- metric rows

/**
 * Stored rows (GET /api/runs/{name}) plus live ones (`metrics` messages), one row per step,
 * in step order. Rows at the same step are merged (a stop writes its evaluation separately).
 */
export function mergeMetrics(...sources: (MetricRow[] | null | undefined)[]): MetricRow[] {
  const byStep = new Map<number, MetricRow>();
  for (const rows of sources) {
    for (const row of rows ?? []) {
      if (typeof row?.step !== "number") continue;
      byStep.set(row.step, { ...byStep.get(row.step), ...row });
    }
  }
  return [...byStep.values()].sort((a, b) => a.step - b.step);
}

export function num(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

/** uPlot data: steps, then one array per key (null where a row lacks it). */
export function seriesOf(rows: MetricRow[], keys: string[]): [number[], ...(number | null)[][]] {
  const x = rows.map((r) => r.step);
  return [x, ...keys.map((k) => rows.map((r) => num(r[k])))];
}

/** The last value of `key`, with its step. */
export function lastOf(rows: MetricRow[], key: string): { step: number; value: number } | null {
  for (let i = rows.length - 1; i >= 0; i--) {
    const v = num(rows[i][key]);
    if (v !== null) return { step: rows[i].step, value: v };
  }
  return null;
}

// ---------------------------------------------------------------- progress

export interface Progress {
  step: number;
  total: number | null;
  fraction: number | null;
  /** steps per second over the logged rows */
  rate: number | null;
  /** seconds left, while running */
  eta: number | null;
  elapsed: number | null;
}

/**
 * Where a run is. `meta` is run.json (GET /api/runs/{name}): trainer.total_steps, step,
 * duration_s. Rows carry `time` (seconds since the run started).
 */
export function progressOf(meta: Record<string, unknown> | null | undefined, rows: MetricRow[], status: RunStatus): Progress {
  const trainer = (meta?.trainer ?? {}) as Record<string, unknown>;
  const config = (meta?.config ?? {}) as Record<string, unknown>;
  const last = rows.at(-1);
  const step = Math.max(last?.step ?? 0, num(meta?.step) ?? 0);
  const total = num(trainer.total_steps) ?? num(config.max_steps);
  const timed = rows.filter((r) => num(r.time) !== null);
  let rate: number | null = null;
  if (timed.length >= 2) {
    const a = timed[0], b = timed.at(-1)!;
    const dt = (b.time as number) - (a.time as number);
    if (dt > 0 && b.step > a.step) rate = (b.step - a.step) / dt;
  } // one row is not enough: its time includes loading the data and the first evaluation
  const running = status === "running";
  const eta = running && rate && total !== null ? Math.max(0, (total - step) / rate) : null;
  const elapsed = running ? num(timed.at(-1)?.time) : num(meta?.duration_s);
  return { step, total, fraction: total ? Math.min(1, step / total) : null, rate, eta, elapsed };
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "–";
  const s = Math.round(seconds);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${String(s % 60).padStart(2, "0")}s`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
}

export function formatMetric(v: number | null | undefined, key = ""): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  if (key.endsWith("acc")) return `${(v * 100).toFixed(1)}%`;
  return Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(3) : v.toPrecision(3);
}

// ---------------------------------------------------------------- health

export interface HealthItem {
  level: "ok" | "info" | "warn" | "error";
  text: string;
}

/**
 * What the metrics say about a run, worst first: non-finite loss, divergence, a stop, a loss
 * that is climbing again, accuracy stuck at chance, or train/val accuracy drifting apart.
 */
export function healthOf(rows: MetricRow[], meta: Record<string, unknown> | null | undefined, status: RunStatus): HealthItem[] {
  const out: HealthItem[] = [];
  const trainer = (meta?.trainer ?? {}) as Record<string, unknown>;
  // NaN/inf reach the browser as null (JSON has neither) or as the strings "NaN"/"Infinity"
  const bad = rows.find((r) => "train/loss" in r && num(r["train/loss"]) === null);
  if (bad) out.push({ level: "error", text: `loss became ${bad["train/loss"] === null ? "NaN or infinite" : String(bad["train/loss"])} at step ${bad.step}` });
  if (status === "diverged") out.push({ level: "error", text: `diverged: ${String(meta?.error ?? "the loss blew up")}` });
  if (status === "failed") out.push({ level: "error", text: `failed: ${String(meta?.error ?? "see stdout.log")}` });
  if (status === "stopped") out.push({ level: "info", text: `stopped (${String(meta?.stop_reason ?? "on request")})` });

  const losses = rows.map((r) => num(r["train/loss"])).filter((v): v is number => v !== null);
  if (losses.length >= 6) {
    const min = Math.min(...losses);
    const recent = losses.slice(-3).reduce((a, b) => a + b, 0) / 3;
    if (min > 0 && recent > 2 * min) out.push({ level: "warn", text: `train loss is rising: ${recent.toPrecision(3)}, its lowest was ${min.toPrecision(3)}` });
  }
  const classes = num(trainer.classes);
  const total = num(trainer.total_steps);
  const val = lastOf(rows, "val/acc");
  if (val && classes && total && val.step >= total / 4 && val.value <= 1 / classes + 0.02) {
    out.push({ level: "warn", text: `validation accuracy ${(val.value * 100).toFixed(1)}% is at chance (${classes} classes)` });
  }
  const tr = lastOf(rows, "train/acc");
  if (val && tr && tr.value - val.value > 0.15) {
    out.push({ level: "warn", text: `train accuracy is ${((tr.value - val.value) * 100).toFixed(0)} points above validation: overfitting?` });
  }
  if (!out.length && losses.length >= 2) {
    const falling = losses.at(-1)! < losses[0];
    out.push({ level: "ok", text: falling ? "loss falling, all values finite" : "all values finite" });
  }
  const order = { error: 0, warn: 1, info: 2, ok: 3 };
  return out.sort((a, b) => order[a.level] - order[b.level]);
}

/** Runs still training (the store's statuses), newest first by start time. */
export function liveRuns(runs: Record<string, { name: string; status: RunStatus; started_at?: string | null }>): string[] {
  return Object.values(runs)
    .filter((r) => r.status === "running")
    .sort((a, b) => String(b.started_at ?? "").localeCompare(String(a.started_at ?? "")))
    .map((r) => r.name);
}
