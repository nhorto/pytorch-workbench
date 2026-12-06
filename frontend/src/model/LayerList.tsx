/** The model's layers in definition order: type, output shape, parameters; click to select. */
import { useCallback, useEffect, useRef, type KeyboardEvent } from "react";
import { useDeps, useWb } from "../api/react";
import { resolveSelection } from "../api/selection";
import type { Layer } from "../api/types";
import { formatShape } from "../editor/annotations";

export function formatCount(n: number | null | undefined): string {
  if (n === null || n === undefined) return "";
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)}M`;
  if (n >= 1e4) return `${(n / 1e3).toFixed(n >= 1e5 ? 0 : 1)}k`;
  return n.toLocaleString("en-US");
}

export function LayerList() {
  const deps = useDeps();
  const model = useWb((s) => s.model);
  const rawSelection = useWb((s) => s.selection);
  // A pick inside a layer (a block member, "encoder.layers.3") highlights that layer here.
  const selection = useWb((s) => resolveSelection(s.model, s.selection)?.layer ?? null);
  const selectedBy = useWb((s) => s.selectedBy);
  const list = useRef<HTMLUListElement>(null);
  const select = useCallback((path: string | null) => deps.dispatch({ type: "select", path, by: "list" }), [deps]);

  // Picked in the stage or the editor: bring the row into view (without taking focus).
  useEffect(() => {
    if (!selection || selectedBy === "list") return;
    list.current?.querySelector(`[data-path="${CSS.escape(selection)}"]`)?.scrollIntoView({ block: "nearest" });
  }, [selection, selectedBy]);

  if (!model) return <p className="muted pad">Waiting for the model…</p>;
  const layers = model.layers;
  const bad = new Set(model.mismatches.map((m) => m.path));

  const onKey = (event: KeyboardEvent<HTMLUListElement>) => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    const i = layers.findIndex((l) => l.path === selection);
    const next = event.key === "ArrowDown" ? Math.min(layers.length - 1, i + 1) : Math.max(0, i - 1);
    if (layers[next]) select(layers[next].path);
  };

  return (
    <div className="layer-list">
      <div className="layer-list__head">
        <span>{model.class ?? "Model"}</span>
        <span className="muted mono">{formatShape(model.input_shape)} → {formatShape(model.output_shape)}</span>
        <span className="muted mono">{formatCount(model.total_params)} params</span>
      </div>
      {model.error ? <p className="layer-list__error">{model.error.message}</p> : null}
      <ul ref={list} role="listbox" aria-label="Layers" tabIndex={0} onKeyDown={onKey}>
        {layers.map((layer: Layer) => (
          <li
            key={layer.path}
            data-path={layer.path}
            role="option"
            aria-selected={layer.path === selection}
            className={[
              "layer-row",
              layer.path === selection ? "is-selected" : "",
              bad.has(layer.path) ? "is-mismatch" : "",
              layer.path.includes(".") ? "is-nested" : "",
            ].join(" ")}
            onClick={() => select(layer.path === rawSelection ? null : layer.path)}
            title={layer.code}
          >
            <span className="layer-row__name">{layer.path}</span>
            <span className="layer-row__type">{layer.type}</span>
            <span className="layer-row__shape mono">{formatShape(layer.out)}</span>
            <span className="layer-row__params mono">{formatCount(layer.params)}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
