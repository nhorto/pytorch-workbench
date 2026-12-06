/**
 * Where the 3D stage goes. It is loaded from src/stage/index.ts when that file exists at build
 * time (import.meta.glob is resolved by Vite, so the build works with or without it); otherwise
 * a placeholder shows the model's pipeline. The stage gets the description and the probe, and
 * selection runs both ways between it and the layer list.
 */
import { useEffect, useRef, useState } from "react";
import { loadProbe } from "../api/actions";
import { useDeps, useWb } from "../api/react";
import { formatShape } from "../editor/annotations";
import type { Stage, StageModule } from "./stageContract";

const modules = import.meta.glob<StageModule>("../stage/index.ts");
const loadStage = Object.values(modules)[0] ?? null;

/** Wait this long after the last change before probing again (a real CPU forward pass). */
const PROBE_DELAY = 400;

export function StageSlot() {
  const deps = useDeps();
  const model = useWb((s) => s.model);
  const version = useWb((s) => s.version);
  const selection = useWb((s) => s.selection);
  const probe = useWb((s) => s.probe);
  const host = useRef<HTMLDivElement>(null);
  const [stage, setStage] = useState<Stage | null>(null);
  const [failed, setFailed] = useState<string | null>(null);

  // Load and mount the stage once.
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
          onSelect: (path) => deps.dispatch({ type: "select", path }),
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

  useEffect(() => {
    if (stage && model) stage.setModel(model);
  }, [stage, model]);

  useEffect(() => {
    stage?.select(selection);
  }, [stage, selection]);

  // Probe the model whenever the file settles on a new version (only when a stage shows it).
  useEffect(() => {
    if (!stage || !version) return undefined;
    const timer = setTimeout(() => void loadProbe(deps, { digit: 7 }), PROBE_DELAY);
    return () => clearTimeout(timer);
  }, [stage, version, deps]);

  useEffect(() => {
    stage?.setProbe(probe.report);
  }, [stage, probe.report]);

  return (
    <div className="stage-slot">
      <div className="stage-slot__host" ref={host} />
      {!loadStage || failed ? <StagePlaceholder failed={failed} /> : null}
      {stage && probe.loading ? <div className="stage-slot__badge">Probing…</div> : null}
      {stage && probe.error ? <div className="stage-slot__badge is-error">{probe.error}</div> : null}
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
              onClick={() => deps.dispatch({ type: "select", path: layer.path === selection ? null : layer.path })}>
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
