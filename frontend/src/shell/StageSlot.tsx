/**
 * The 3D stage in the shell. It is loaded from src/stage/index.ts when that file exists at build
 * time (import.meta.glob is resolved by Vite, so the build works without it); otherwise a
 * placeholder shows the model's pipeline.
 *
 * - Model: every new description goes to setModel.
 * - Probe: GET /api/probe after every version change or new probe input, debounced, with stale
 *   requests cancelled (ProbeScheduler); the report goes to setProbe. A failed probe leaves the
 *   shapes-only view and a quiet note in the probe control.
 * - Selection: a click in the stage selects in the store (by "stage", so it is not sent back);
 *   a selection made in the list or editor reaches the stage through select().
 * - Size: a ResizeObserver calls resize(); the stage is disposed on unmount.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { ProbeScheduler } from "../api/probeScheduler";
import { useDeps, useWb } from "../api/react";
import { formatShape } from "../editor/annotations";
import { ProbeControl } from "./ProbeControl";
import type { Stage, StageModule } from "./stageContract";

const modules = import.meta.glob<StageModule>("../stage/index.ts");
const loadStage = Object.values(modules)[0] ?? null;

export function StageSlot() {
  const deps = useDeps();
  const model = useWb((s) => s.model);
  const version = useWb((s) => s.version);
  const selection = useWb((s) => s.selection);
  const selectedBy = useWb((s) => s.selectedBy);
  const query = useWb((s) => s.probe.query);
  const report = useWb((s) => s.probe.report);
  const host = useRef<HTMLDivElement>(null);
  const [stage, setStage] = useState<Stage | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const scheduler = useMemo(() => new ProbeScheduler(deps), [deps]);

  // Load and mount the stage once; dispose it on unmount.
  useEffect(() => {
    if (!loadStage || !host.current) return undefined;
    const container = host.current;
    let disposed = false;
    let created: Stage | null = null;
    let observer: ResizeObserver | null = null;
    loadStage()
      .then((mod) => {
        if (disposed) return;
        created = mod.createStage(container, {
          onSelect: (path) => deps.dispatch({ type: "select", path, by: "stage" }),
        });
        observer = new ResizeObserver(() => created?.resize());
        observer.observe(container);
        setStage(created);
      })
      .catch((error: Error) => setFailed(error.message));
    return () => {
      disposed = true;
      observer?.disconnect();
      created?.dispose();
      setStage(null);
    };
  }, [deps]);

  useEffect(() => () => scheduler.dispose(), [scheduler]);

  useEffect(() => {
    if (stage && model) stage.setModel(model);
  }, [stage, model]);

  // The stage already shows its own pick; anything else is sent to it (and framed).
  useEffect(() => {
    if (stage && selectedBy !== "stage") stage.select(selection);
  }, [stage, selection, selectedBy]);

  // Probe whenever the file settles on a new version or the input changes.
  const queryKey = JSON.stringify(query);
  useEffect(() => {
    if (stage && version) scheduler.request();
  }, [stage, version, queryKey, scheduler]);

  useEffect(() => {
    stage?.setProbe(report);
  }, [stage, report]);

  return (
    <div className="stage-slot">
      <div className="stage-slot__host" ref={host} />
      {!loadStage || failed ? <StagePlaceholder failed={failed} /> : null}
      {stage ? <ProbeControl /> : null}
    </div>
  );
}

function StagePlaceholder({ failed }: { failed: string | null }) {
  const deps = useDeps();
  const model = useWb((s) => s.model);
  const selection = useWb((s) => s.selection);
  return (
    <div className="stage-placeholder">
      <div className="stage-placeholder__title">3D stage</div>
      <p className="muted small">
        {failed ? `The stage failed to load: ${failed}` : "Not built yet: it plugs in at frontend/src/stage/index.ts."}
      </p>
      {model ? (
        <div className="pipeline" aria-label="Model pipeline">
          <span className="pipeline__io mono">{formatShape(model.input_shape) || "input"}</span>
          {model.layers.filter((l) => !l.container).map((layer) => (
            <button type="button" key={layer.path}
              className={`pipeline__layer${layer.path === selection ? " is-selected" : ""}`}
              onClick={() => deps.dispatch({ type: "select", path: layer.path === selection ? null : layer.path, by: "stage" })}>
              <span>{layer.path}</span>
              <span className="mono muted">{formatShape(layer.out)}</span>
            </button>
          ))}
          <span className="pipeline__io mono">{formatShape(model.output_shape) || "output"}</span>
        </div>
      ) : null}
    </div>
  );
}
