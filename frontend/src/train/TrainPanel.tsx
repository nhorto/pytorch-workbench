/**
 * Start and stop training. The settings are TrainConfig's (src/wb/train.py) and go to
 * POST /api/train; while a run is live they are read-only (no editing during training) and
 * the only action is Stop (POST /api/runs/{name}/stop: the run saves a checkpoint and ends).
 */
import { useState, type ReactNode } from "react";
import { refreshRuns } from "../api/actions";
import { useDeps } from "../api/react";
import { buildTrainConfig, DATASETS, DEFAULT_FORM, OPTIMIZERS, type TrainForm } from "./runData";

export interface TrainPanelProps {
  /** runs training now (from the store) */
  live: string[];
  /** a run was started from here */
  onStarted(name: string): void;
  /** settings to start from (e.g. the shown run's config) */
  initial?: TrainForm;
}

export function TrainPanel({ live, onStarted, initial }: TrainPanelProps) {
  const deps = useDeps();
  const [form, setForm] = useState<TrainForm>(initial ?? DEFAULT_FORM);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState<"start" | "stop" | null>(null);
  const [message, setMessage] = useState<{ kind: "error" | "info"; text: string } | null>(null);
  const running = live.length > 0;

  const set = <K extends keyof TrainForm>(key: K) => (value: TrainForm[K]) => setForm((f) => ({ ...f, [key]: value }));

  const start = async () => {
    const { config, errors: problems } = buildTrainConfig(form);
    setErrors(problems);
    if (Object.keys(problems).length) return;
    setBusy("start");
    setMessage(null);
    try {
      const { run } = await deps.client.train(config);
      deps.dispatch({ type: "runStatus", run, status: "running" });
      onStarted(run);
      setMessage({ kind: "info", text: `Started ${run}` });
      refreshRuns(deps).catch(() => undefined);
    } catch (error) {
      setMessage({ kind: "error", text: (error as Error).message });
    } finally {
      setBusy(null);
    }
  };

  const stop = async (name: string) => {
    setBusy("stop");
    try {
      await deps.client.stop(name);
      setMessage({ kind: "info", text: `Stopping ${name}: it saves a checkpoint, then ends` });
    } catch (error) {
      setMessage({ kind: "error", text: (error as Error).message });
    } finally {
      setBusy(null);
    }
  };

  return (
    <section className="train-panel" aria-label="Training settings">
      <div className="section-title">Train</div>
      {running ? (
        <p className="train-panel__lock small">
          <b>{live.join(", ")}</b> is training. Settings are read-only until it ends.
        </p>
      ) : null}
      <fieldset className="train-form" disabled={running || busy === "start"}>
        <Field label="Dataset" error={errors.dataset}>
          <select value={form.dataset} onChange={(e) => set("dataset")(e.target.value)}>
            {DATASETS.map((d) => <option key={d} value={d}>{d}</option>)}
          </select>
        </Field>
        <Field label="Length" error={errors.max_steps ?? errors.epochs}>
          <div className="train-form__pair">
            <input type="number" min={1} aria-label={form.length === "steps" ? "Steps" : "Epochs"}
              value={form.length === "steps" ? form.max_steps : form.epochs}
              onChange={(e) => set(form.length === "steps" ? "max_steps" : "epochs")(e.target.value)} />
            <select aria-label="Length unit" value={form.length} onChange={(e) => set("length")(e.target.value as TrainForm["length"])}>
              <option value="steps">steps</option>
              <option value="epochs">epochs</option>
            </select>
          </div>
        </Field>
        <Field label="Learning rate" error={errors.lr}>
          <input type="number" step="any" min={0} value={form.lr} onChange={(e) => set("lr")(e.target.value)} />
        </Field>
        <Field label="Optimizer" error={errors.optimizer}>
          <select value={form.optimizer} onChange={(e) => set("optimizer")(e.target.value)}>
            {OPTIMIZERS.map((o) => <option key={o} value={o}>{o}</option>)}
          </select>
        </Field>
        {form.optimizer === "sgd" ? (
          <Field label="Momentum" error={errors.momentum}>
            <input type="number" step="any" min={0} max={0.999} value={form.momentum} onChange={(e) => set("momentum")(e.target.value)} />
          </Field>
        ) : null}
        <Field label="Batch size" error={errors.batch_size}>
          <input type="number" min={1} value={form.batch_size} onChange={(e) => set("batch_size")(e.target.value)} />
        </Field>
        <Field label="Run name" error={errors.name}>
          <input type="text" placeholder="automatic" value={form.name} spellCheck={false} onChange={(e) => set("name")(e.target.value)} />
        </Field>
        <details className="train-form__more">
          <summary className="small">Checkpoints and logging</summary>
          <Field label="Checkpoint every" error={errors.checkpoint_every}>
            <input type="number" min={1} value={form.checkpoint_every} onChange={(e) => set("checkpoint_every")(e.target.value)} />
          </Field>
          <Field label="Validate every" error={errors.eval_every}>
            <input type="number" min={1} value={form.eval_every} onChange={(e) => set("eval_every")(e.target.value)} />
          </Field>
          <Field label="Log every" error={errors.log_every}>
            <input type="number" min={1} value={form.log_every} onChange={(e) => set("log_every")(e.target.value)} />
          </Field>
          <Field label="Seed" error={errors.seed}>
            <input type="number" min={0} value={form.seed} onChange={(e) => set("seed")(e.target.value)} />
          </Field>
          <p className="muted small">Each checkpoint also saves a feature-map snapshot for the scrubber.</p>
        </details>
      </fieldset>
      <div className="train-panel__actions">
        {running ? live.map((name) => (
          <button key={name} type="button" className="btn btn--danger" disabled={busy === "stop"} onClick={() => void stop(name)}>
            Stop {name}
          </button>
        )) : (
          <button type="button" className="btn btn--primary" disabled={busy !== null} onClick={() => void start()}>
            {busy === "start" ? "Starting…" : "Start training"}
          </button>
        )}
      </div>
      {message ? <p className={`train-panel__message small${message.kind === "error" ? " is-error" : ""}`} role="status">{message.text}</p> : null}
    </section>
  );
}

function Field({ label, error, children }: { label: string; error?: string; children: ReactNode }) {
  return (
    <label className={`train-field${error ? " has-error" : ""}`}>
      <span className="train-field__label">{label}</span>
      {children}
      {error ? <span className="train-field__error small">{error}</span> : null}
    </label>
  );
}
