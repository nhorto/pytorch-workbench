/**
 * The selected layer: its arguments (edit one and press Enter), and rename, move, remove and
 * add-after. Every action proposes a typed edit; nothing is written before the preview.
 */
import { useEffect, useMemo, useState, type FormEvent } from "react";
import type { EditIntent } from "../api/actions";
import { useWb } from "../api/react";
import { resolveSelection } from "../api/selection";
import type { Layer, ModelDescription } from "../api/types";
import { formatShape } from "../editor/annotations";
import { LAYER_CATALOG } from "./catalog";
import { formatCount } from "./LayerList";

const HIDDEN_PARAMS = new Set(["device", "dtype"]);

export interface InspectorProps {
  onPropose(intent: EditIntent): void;
  busy?: boolean;
}

export function Inspector({ onPropose, busy }: InspectorProps) {
  const model = useWb((s) => s.model);
  const selection = useWb((s) => s.selection);
  if (!model) return null;
  const target = resolveSelection(model, selection);
  const layer = target?.layer ? model.layers.find((l) => l.path === target.layer) : undefined;
  if (target?.line) {
    const row = model.forward.find((f) => f.line === target.line);
    return (
      <div className="inspector">
        <header className="inspector__head">
          <div><span className="inspector__name">line {target.line}</span><span className="inspector__type">forward()</span></div>
          <code className="mono small">{row?.code}</code>
          <div className="muted mono small">output {formatShape(row?.shape) || "?"}</div>
        </header>
        <p className="muted small">An operation in forward(), not a layer: edit it in the code.</p>
      </div>
    );
  }
  if (!layer) {
    return <p className="muted pad">Select a layer to edit its arguments, rename, move or remove it, or add one after it.</p>;
  }
  return <LayerInspector key={layer.path} layer={layer} model={model} onPropose={onPropose} busy={busy} />;
}

function LayerInspector({ layer, model, onPropose, busy }: { layer: Layer; model: ModelDescription } & InspectorProps) {
  const mismatch = model.mismatches.find((m) => m.path === layer.path);
  return (
    <div className="inspector">
      <header className="inspector__head">
        <div>
          <span className="inspector__name">{layer.path}</span>
          <span className="inspector__type">{layer.qualname ?? layer.type}</span>
        </div>
        <div className="muted mono small">
          line {layer.line} · {formatShape(layer.in) || "?"} → {formatShape(layer.out) || "?"} · {formatCount(layer.params)} params
        </div>
        {mismatch ? <div className="inspector__warn">{mismatch.message}</div> : null}
      </header>
      {layer.container ? (
        <p className="muted small">A container: select one of its items to edit it.</p>
      ) : (
        <ArgumentTable layer={layer} onPropose={onPropose} busy={busy} />
      )}
      <LayerActions layer={layer} model={model} onPropose={onPropose} busy={busy} />
    </div>
  );
}

function ArgumentTable({ layer, onPropose, busy }: { layer: Layer } & InspectorProps) {
  const written = useMemo(() => new Map(layer.args.map((a) => [a.name, a.code])), [layer.args]);
  const rows = layer.signature.length
    ? layer.signature.filter((p) => !HIDDEN_PARAMS.has(p.name) || written.has(p.name))
    : layer.args.map((a) => ({ name: a.name, default: null }));
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  useEffect(() => setDrafts({}), [layer.code]);

  const submit = (name: string) => (event: FormEvent) => {
    event.preventDefault();
    const value = drafts[name]?.trim();
    if (value === undefined || value === "" || value === written.get(name)) return;
    onPropose({ op: "set", path: layer.path, param: name, value });
  };

  if (!rows.length) return <p className="muted small">No arguments.</p>;
  return (
    <div className="args">
      <div className="section-title">Arguments</div>
      {rows.map((param) => {
        const current = written.get(param.name);
        const draft = drafts[param.name];
        const changed = draft !== undefined && draft.trim() !== "" && draft.trim() !== current;
        return (
          <form key={param.name} className={`arg-row${current === undefined ? " is-default" : ""}`} onSubmit={submit(param.name)}>
            <label htmlFor={`arg-${layer.path}-${param.name}`}>{param.name}</label>
            <input
              id={`arg-${layer.path}-${param.name}`}
              className="mono"
              value={draft ?? current ?? ""}
              placeholder={param.default ?? "required"}
              spellCheck={false}
              onChange={(e) => setDrafts((d) => ({ ...d, [param.name]: e.target.value }))}
              onKeyDown={(e) => {
                if (e.key === "Escape") setDrafts((d) => { const { [param.name]: _, ...rest } = d; return rest; });
              }}
              aria-label={`${layer.path}.${param.name}`}
            />
            <button type="submit" className="btn btn--small" disabled={!changed || busy} title="Preview this change">
              Preview
            </button>
          </form>
        );
      })}
    </div>
  );
}

function LayerActions({ layer, model, onPropose, busy }: { layer: Layer; model: ModelDescription } & InspectorProps) {
  const leaf = layer.path.split(".").pop()!;
  const [newName, setNewName] = useState(leaf);
  const others = model.layers.filter((l) => l.path !== layer.path && !l.container);
  const [after, setAfter] = useState(others[0]?.path ?? "");
  const isItem = layer.path.includes(".");

  return (
    <div className="actions">
      <div className="section-title">Layer</div>
      {!isItem ? (
        <form className="action-row" onSubmit={(e) => {
          e.preventDefault();
          if (newName.trim() && newName.trim() !== layer.path) onPropose({ op: "rename", path: layer.path, new_name: newName.trim() });
        }}>
          <label htmlFor="rename">Rename</label>
          <input id="rename" className="mono" value={newName} onChange={(e) => setNewName(e.target.value)} spellCheck={false} />
          <button className="btn btn--small" disabled={busy || !newName.trim() || newName.trim() === layer.path}>Preview</button>
        </form>
      ) : null}
      <form className="action-row" onSubmit={(e) => {
        e.preventDefault();
        if (after) onPropose({ op: "move", path: layer.path, after });
      }}>
        <label htmlFor="move-after">Move after</label>
        <select id="move-after" value={after} onChange={(e) => setAfter(e.target.value)}>
          {others.map((l) => <option key={l.path} value={l.path}>{l.path}</option>)}
        </select>
        <button className="btn btn--small" disabled={busy || !after}>Preview</button>
      </form>
      <div className="action-row">
        <span />
        <span />
        <button type="button" className="btn btn--small btn--danger" disabled={busy}
          onClick={() => onPropose({ op: "remove", path: layer.path })}>
          Remove {layer.path}…
        </button>
      </div>
      <AddLayer after={layer} model={model} onPropose={onPropose} busy={busy} />
    </div>
  );
}

function AddLayer({ after, model, onPropose, busy }: { after: Layer; model: ModelDescription } & InspectorProps) {
  const [type, setType] = useState("BatchNorm2d");
  const [name, setName] = useState("");
  const [args, setArgs] = useState<Record<string, string>>({});
  const known = model.layers.find((l) => l.type === type && l.signature.length);
  const catalog = LAYER_CATALOG.find((e) => e.type === type);
  // Fields: the catalogue's useful arguments, or the full signature of a layer of that type in the model.
  const fields = catalog?.params
    ?? known?.signature.filter((p) => !HIDDEN_PARAMS.has(p.name)).map((p) => p.name)
    ?? [];
  const defaults = new Map(known?.signature.map((p) => [p.name, p.default]) ?? []);
  const types = [...new Set([...LAYER_CATALOG.map((e) => e.type), ...model.layers.filter((l) => l.known).map((l) => l.type)])];

  return (
    <form className="add-layer" onSubmit={(e) => {
      e.preventDefault();
      const filled = Object.fromEntries(Object.entries(args).filter(([k, v]) => v.trim() && fields.includes(k)).map(([k, v]) => [k, v.trim()]));
      onPropose({ op: "add", after: after.path, type_name: type.trim(), args: filled, name: name.trim() || null });
    }}>
      <div className="section-title">Add a layer after {after.path}</div>
      <div className="action-row">
        <label htmlFor="add-type">Type</label>
        <input id="add-type" className="mono" list="layer-types" value={type} spellCheck={false}
          onChange={(e) => { setType(e.target.value); setArgs({}); }} />
        <datalist id="layer-types">
          {types.map((t) => <option key={t} value={t} />)}
        </datalist>
        <span />
      </div>
      {after.path.includes(".") ? null : (
        <div className="action-row">
          <label htmlFor="add-name">Name</label>
          <input id="add-name" className="mono" value={name} placeholder="automatic" spellCheck={false}
            onChange={(e) => setName(e.target.value)} />
          <span />
        </div>
      )}
      {fields.map((field) => (
        <div className="action-row" key={field}>
          <label htmlFor={`add-${field}`}>{field}</label>
          <input id={`add-${field}`} className="mono" value={args[field] ?? ""} spellCheck={false}
            placeholder={defaults.get(field) ?? "auto"}
            onChange={(e) => setArgs((a) => ({ ...a, [field]: e.target.value }))} />
          <span />
        </div>
      ))}
      <p className="muted small">Input sizes are filled in from {after.path}'s output.</p>
      <div className="action-row">
        <span />
        <span />
        <button className="btn btn--small" disabled={busy || !type.trim()}>Preview</button>
      </div>
    </form>
  );
}
