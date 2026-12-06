/**
 * Go back to a checkpoint (POST /api/runs/{name}/restore): the run's code snapshot over
 * model.py (the current file is backed up to .wb/backups/ and the change is undoable), and/or
 * its weights beside it as model.safetensors. The code restore carries the file's version, so
 * a file that changed in the meantime gets a 409 instead of being overwritten blind.
 */
import { useEffect, useState } from "react";
import { resync } from "../api/actions";
import { ApiError } from "../api/client";
import { useDeps, useWb } from "../api/react";
import { formatMetric } from "../train/runData";
import { useRun } from "./api";
import { checkpointsOf } from "./compare";

export function RestorePanel({ name }: { name: string }) {
  const deps = useDeps();
  const version = useWb((s) => s.version);
  const run = useRun(name);
  const checkpoints = checkpointsOf(run.details?.run);
  const [step, setStep] = useState<number | null>(null);
  const [code, setCode] = useState(true);
  const [weights, setWeights] = useState(true);
  const [confirm, setConfirm] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ kind: "info" | "error"; text: string } | null>(null);

  useEffect(() => {
    if (step === null && checkpoints.length) setStep(checkpoints[0].step);
  }, [checkpoints, step]);

  const running = run.status === "running";
  const restore = async () => {
    if (step === null) return;
    setBusy(true);
    setMessage(null);
    try {
      const result = await deps.client.restore(name, { step, code, weights, base_version: code ? version : null });
      if (code) await resync(deps);
      const what = [code ? "code" : null, weights ? "weights" : null].filter(Boolean).join(" and ");
      setMessage({ kind: "info", text: `Restored ${what} from ${name}@${result.step ?? step}.${code ? " Undo puts the previous code back." : ""}` });
      deps.dispatch({ type: "notice", kind: "info", text: `Restored ${what} from ${name}@${result.step ?? step}` });
    } catch (error) {
      if (error instanceof ApiError && error.isConflict) {
        await resync(deps);
        setMessage({ kind: "error", text: "model.py changed before the restore. Check the new code, then try again." });
      } else {
        setMessage({ kind: "error", text: (error as Error).message });
      }
    } finally {
      setBusy(false);
      setConfirm(false);
    }
  };

  return (
    <section className="restore" aria-label="Restore a checkpoint">
      <div className="section-title">Go back to a checkpoint</div>
      {!checkpoints.length ? <p className="muted small">{running ? "No checkpoint saved yet." : "This run saved no checkpoints."}</p> : (
        <div className="restore__row">
          <label className="small">
            Checkpoint{" "}
            <select value={step ?? ""} onChange={(e) => { setStep(Number(e.target.value)); setConfirm(false); }}>
              {checkpoints.map((c) => (
                <option key={c.step} value={c.step}>
                  step {c.step}{c.metrics?.["val/acc"] !== undefined ? ` · val acc ${formatMetric(c.metrics["val/acc"], "val/acc")}` : ""}
                </option>
              ))}
            </select>
          </label>
          <label className="toggle"><input type="checkbox" checked={code} onChange={(e) => { setCode(e.target.checked); setConfirm(false); }} /> code</label>
          <label className="toggle"><input type="checkbox" checked={weights} onChange={(e) => { setWeights(e.target.checked); setConfirm(false); }} /> weights</label>
          {confirm ? (
            <>
              <button type="button" className="btn btn--primary btn--small" disabled={busy} onClick={() => void restore()}>
                {busy ? "Restoring…" : `Yes, restore ${name}@${step}`}
              </button>
              <button type="button" className="btn btn--small" onClick={() => setConfirm(false)}>Cancel</button>
            </>
          ) : (
            <button type="button" className="btn btn--small" disabled={busy || !(code || weights) || step === null}
              onClick={() => setConfirm(true)}>
              Restore…
            </button>
          )}
        </div>
      )}
      {confirm ? (
        <p className="muted small">
          {code ? "model.py is replaced by this run's code (the current file goes to .wb/backups/, and Undo brings it back). " : ""}
          {weights ? "The checkpoint's weights are copied next to it as model.safetensors." : ""}
        </p>
      ) : null}
      {message ? <p className={`small${message.kind === "error" ? " is-error" : ""}`} role="status">{message.text}</p> : null}
    </section>
  );
}
