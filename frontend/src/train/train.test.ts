// The pure parts of the train and runs views.
import { describe, expect, it } from "vitest";
import type { MetricRow } from "../api/types";
import { checkpointsOf, diffLines, overlay, showValue } from "../runs/compare";
import {
  buildTrainConfig, DEFAULT_FORM, formatDuration, formatMetric, formFromConfig, healthOf, liveRuns, mergeMetrics,
  progressOf, seriesOf,
} from "./runData";

// A real metrics.jsonl (wb train --dataset fake --max-steps 40) and its run.json fields.
const ROWS: MetricRow[] = [
  { step: 20, epoch: 2.5, time: 0.352, "train/loss": 1.977, "train/acc": 0.453, lr: 0.01, "val/loss": 1.426, "val/acc": 0.969 },
  { step: 40, epoch: 5.0, time: 0.751, "train/loss": 0.527, "train/acc": 0.974, lr: 0.01, "val/loss": 0.047, "val/acc": 1.0 },
];
const META = { step: 40, duration_s: 1.2, config: { max_steps: 40 }, trainer: { total_steps: 40, classes: 10 } };

describe("training settings", () => {
  it("builds a TrainConfig body with the trainer's own names", () => {
    const { config, errors } = buildTrainConfig({ ...DEFAULT_FORM, dataset: "fake", max_steps: "60", name: "quick-run" });
    expect(errors).toEqual({});
    expect(config).toEqual({
      dataset: "fake", max_steps: 60, lr: 0.01, optimizer: "sgd", momentum: 0.9, batch_size: 64,
      checkpoint_every: 200, eval_every: 200, log_every: 20, seed: 1, name: "quick-run",
    });
  });
  it("uses epochs instead of steps, and drops momentum for adam", () => {
    const { config } = buildTrainConfig({ ...DEFAULT_FORM, length: "epochs", epochs: "2", optimizer: "adam" });
    expect(config.epochs).toBe(2);
    expect("max_steps" in config || "momentum" in config).toBe(false);
  });
  it("says what is wrong", () => {
    const { errors } = buildTrainConfig({ ...DEFAULT_FORM, max_steps: "0", lr: "-1", batch_size: "1.5", name: "a b", momentum: "1" });
    expect(Object.keys(errors).sort()).toEqual(["batch_size", "lr", "max_steps", "momentum", "name"]);
  });
  it("round-trips a run's config into the form", () => {
    const form = formFromConfig({ dataset: "fake", max_steps: 60, lr: 0.05, optimizer: "adam", batch_size: 32, epochs: 1 });
    expect([form.dataset, form.length, form.max_steps, form.lr, form.optimizer, form.batch_size]).toEqual(["fake", "steps", "60", "0.05", "adam", "32"]);
    expect(formFromConfig({ epochs: 3, max_steps: null }).length).toBe("epochs");
  });
});

describe("metric rows", () => {
  it("merges stored and live rows by step", () => {
    const live = [{ step: 40, "val/acc": 1.0 }, { step: 60, "train/loss": 0.3 }];
    const merged = mergeMetrics(ROWS, live, null);
    expect(merged.map((r) => r.step)).toEqual([20, 40, 60]);
    expect(merged[1]["train/loss"]).toBe(0.527);
    expect(seriesOf(merged, ["train/loss", "val/acc"])).toEqual([[20, 40, 60], [1.977, 0.527, 0.3], [0.969, 1.0, null]]);
  });
  it("progress, rate and ETA", () => {
    const running = progressOf({ ...META, trainer: { total_steps: 100 } }, ROWS, "running");
    expect(running.step).toBe(40);
    expect(running.fraction).toBeCloseTo(0.4);
    expect(running.rate).toBeCloseTo(20 / 0.399, 3);
    expect(running.eta).toBeCloseTo(60 / (20 / 0.399), 3);
    const done = progressOf(META, ROWS, "finished");
    expect([done.eta, done.elapsed, done.fraction]).toEqual([null, 1.2, 1]);
    expect(progressOf(null, [], "running")).toMatchObject({ step: 0, total: null, eta: null });
  });
  it("formats", () => {
    expect([formatDuration(5), formatDuration(125), formatDuration(3725), formatDuration(null)]).toEqual(["5s", "2m 05s", "1h 02m", "–"]);
    expect([formatMetric(0.9731, "val/acc"), formatMetric(0.04731, "val/loss"), formatMetric(1.977), formatMetric(null)]).toEqual(["97.3%", "0.0473", "1.977", "–"]);
  });
});

describe("health", () => {
  it("is quiet when training goes well", () => {
    expect(healthOf(ROWS, META, "finished")).toEqual([{ level: "ok", text: "loss falling, all values finite" }]);
  });
  it("reports a NaN loss and divergence first", () => {
    const rows = [...ROWS, { step: 41, "train/loss": null }];
    const h = healthOf(rows, { ...META, error: "loss became nan at step 41" }, "diverged");
    expect(h.map((x) => x.level)).toEqual(["error", "error"]);
    expect(h[0].text).toBe("loss became NaN or infinite at step 41");
    expect(h[1].text).toContain("diverged: loss became nan");
  });
  it("warns about a rising loss, chance accuracy and overfitting", () => {
    const loss = [1, 0.5, 0.3, 0.2, 0.9, 1.0, 1.1].map((v, i) => ({ step: (i + 1) * 10, "train/loss": v }));
    expect(healthOf(loss, META, "running")[0].text).toMatch(/train loss is rising/);
    const chance = [{ step: 30, "val/acc": 0.1 }];
    expect(healthOf(chance, META, "running")[0].text).toMatch(/at chance \(10 classes\)/);
    const over = [{ step: 30, "train/acc": 0.99, "val/acc": 0.7 }];
    expect(healthOf(over, META, "running")[0].text).toMatch(/29 points above validation/);
    expect(healthOf(ROWS, { ...META, stop_reason: "stop-file" }, "stopped")[0]).toEqual({ level: "info", text: "stopped (stop-file)" });
  });
  it("lists live runs, newest first", () => {
    expect(liveRuns({
      a: { name: "a", status: "running", started_at: "2026-01-01T10:00:00" },
      b: { name: "b", status: "finished", started_at: "2026-01-01T11:00:00" },
      c: { name: "c", status: "running", started_at: "2026-01-01T12:00:00" },
    })).toEqual(["c", "a"]);
  });
});

describe("runs view helpers", () => {
  it("overlays two runs on one step axis", () => {
    const b = [{ step: 10, "val/acc": 0.5 }, { step: 40, "val/acc": 0.9 }];
    expect(overlay(ROWS, b, "val/acc")).toEqual([[10, 20, 40], [null, 0.969, 1.0], [0.5, null, 0.9]]);
  });
  it("classifies diff lines", () => {
    const d = "--- a/model.py\n+++ b/model.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n y\n";
    expect(diffLines(d).map((l) => l.kind)).toEqual(["head", "head", "hunk", "del", "add", "ctx"]);
  });
  it("checkpoints newest first, values as text", () => {
    expect(checkpointsOf({ checkpoints: [{ step: 20 }, { step: 40 }] }).map((c) => c.step)).toEqual([40, 20]);
    expect(checkpointsOf(null)).toEqual([]);
    expect([showValue(null), showValue(0.05), showValue([1, 28, 28])]).toEqual(["–", "0.05", "[1,28,28]"]);
  });
});
