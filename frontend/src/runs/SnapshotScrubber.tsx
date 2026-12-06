/**
 * Scrub a run's saved feature-map snapshots (runs/<name>/probes/step-NNNNNN.json) on the 3D
 * stage: drag the slider and the maps sharpen as training goes on. The snapshots use the
 * run's fixed validation image, and each one is swapped into the stage in place (a short
 * crossfade), so dragging is smooth. A snapshot made from a model that differs from the code
 * as it is now (another class, other layers or shapes) is refused, with the reason.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { useDeps, useWb } from "../api/react";
import type { ProbeReport } from "../api/types";
import type { Stage } from "../shell/stageContract";
import { probeMismatch } from "../stage/compat";
import type { Describe, Probe } from "../stage/types";
import { snapshot, snapshotSteps } from "./api";

export interface SnapshotScrubberProps {
  run: string;
  /** the run is still training: look for new snapshots as checkpoints are saved */
  live?: boolean;
  /** the step shown, for chart markers */
  onStep?(step: number | null): void;
  height?: number;
}

type Snap = ProbeReport & { step: number };

export function SnapshotScrubber({ run, live = false, onStep, height = 400 }: SnapshotScrubberProps) {
  const { client } = useDeps();
  const model = useWb((s) => s.model);
  const host = useRef<HTMLDivElement>(null);
  const [stage, setStage] = useState<Stage | null>(null);
  const [steps, setSteps] = useState<number[]>([]);
  const [index, setIndex] = useState(0);
  const [follow, setFollow] = useState(true);
  const [playing, setPlaying] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [shown, setShown] = useState<Snap | null>(null);
  const cache = useRef(new Map<string, Promise<Snap>>());
  const latest = useRef(0);

  // Our own stage instance, so scrubbing never fights the live probe of the model view.
  useEffect(() => {
    const el = host.current;
    if (!el) return undefined;
    let created: Stage | null = null;
    let disposed = false;
    import("../stage")
      .then((mod) => {
        if (disposed) return;
        created = mod.createStage(el);
        setStage(created);
      })
      .catch((e: Error) => setError(`the stage failed to load: ${e.message}`));
    return () => {
      disposed = true;
      created?.dispose();
      setStage(null);
    };
  }, []);

  useEffect(() => {
    if (stage && model) stage.setModel(model);
  }, [stage, model]);

  // The snapshot list; polled while the run trains.
  useEffect(() => {
    let stale = false;
    const load = () => snapshotSteps(client, run)
      .then((s) => { if (!stale) { setSteps(s); setError(null); } })
      .catch((e: Error) => { if (!stale) setError(e.message); });
    void load();
    const timer = live ? setInterval(load, 2000) : null;
    return () => {
      stale = true;
      if (timer) clearInterval(timer);
    };
  }, [client, run, live]);

  useEffect(() => {
    setIndex(0);
    setFollow(true);
    setShown(null);
  }, [run]);

  // Follow the newest snapshot until the user picks one.
  useEffect(() => {
    if (follow && steps.length) setIndex(steps.length - 1);
  }, [follow, steps]);

  const fetchSnap = useCallback((step: number) => {
    const key = `${run}@${step}`;
    let p = cache.current.get(key);
    if (!p) {
      p = snapshot(client, run, step);
      p.catch(() => cache.current.delete(key));
      cache.current.set(key, p);
    }
    return p;
  }, [client, run]);

  // Warm the cache, so dragging doesn't wait on the network.
  useEffect(() => {
    for (const s of steps) void fetchSnap(s).catch(() => undefined);
  }, [steps, fetchSnap]);

  const step = steps.length ? steps[Math.min(index, steps.length - 1)] : null;
  useEffect(() => {
    onStep?.(step);
  }, [step, onStep]);

  useEffect(() => {
    if (step === null || !stage) return;
    const ticket = ++latest.current;
    fetchSnap(step)
      .then((snap) => {
        if (ticket !== latest.current) return; // the slider moved on
        stage.setProbe(snap);
        setShown(snap);
      })
      .catch((e: Error) => setError(e.message));
  }, [step, stage, fetchSnap]);

  useEffect(() => {
    if (!playing || steps.length < 2) return undefined;
    const timer = setInterval(() => {
      setFollow(false);
      setIndex((i) => {
        if (i + 1 >= steps.length) {
          setPlaying(false);
          return i;
        }
        return i + 1;
      });
    }, 650);
    return () => clearInterval(timer);
  }, [playing, steps.length]);

  const refusal = shown ? probeMismatch(model as unknown as Describe, shown as unknown as Probe) : null;
  const input = shown?.input as { notes?: string[] } | undefined;
  const play = () => {
    if (index >= steps.length - 1) setIndex(0);
    setFollow(false);
    setPlaying(true);
  };

  return (
    <section className="scrubber" aria-label="Feature-map snapshots">
      <div className="scrubber__head">
        <span className="section-title">Feature maps during training</span>
        <span className="muted small">{input?.notes?.[0] ?? "the run's fixed validation image"}</span>
      </div>
      <div className="scrubber__stage" style={{ height }} ref={host} />
      {refusal ? <div className="scrubber__refusal small" role="alert">{refusal} Restore this run's code to see it.</div> : null}
      <div className="scrubber__controls">
        <button type="button" className="btn btn--small" disabled={steps.length < 2}
          onClick={() => (playing ? setPlaying(false) : play())}>
          {playing ? "Pause" : "Play"}
        </button>
        <input type="range" className="scrubber__slider" aria-label="Snapshot step" min={0}
          max={Math.max(0, steps.length - 1)} step={1} value={Math.min(index, Math.max(0, steps.length - 1))}
          disabled={steps.length < 2}
          onChange={(e) => {
            setPlaying(false);
            setFollow(Number(e.target.value) === steps.length - 1);
            setIndex(Number(e.target.value));
          }} />
        <span className="scrubber__step mono small">
          {step === null ? "no snapshots yet" : `step ${step}`}
          {steps.length ? <span className="muted"> · {Math.min(index, steps.length - 1) + 1} of {steps.length}</span> : null}
        </span>
      </div>
      {steps.length ? (
        <div className="scrubber__ticks" aria-hidden="true">
          {steps.map((s, i) => (
            <button key={s} type="button" tabIndex={-1} className={`scrubber__tick${i === index ? " is-on" : ""}`}
              style={{ left: `${steps.length > 1 ? (i / (steps.length - 1)) * 100 : 0}%` }}
              title={`step ${s}`} onClick={() => { setPlaying(false); setFollow(i === steps.length - 1); setIndex(i); }} />
          ))}
        </div>
      ) : null}
      {error ? <p className="small is-error">{error}</p> : null}
    </section>
  );
}
