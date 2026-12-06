// Words on the stage: shapes, caps ("showing 8 of 32 channels"), the budget note. Pure.
import type { StationData } from "./binding";
import { TOP_FRACTION } from "./binding";
import type { Layout, Station } from "./layout";
import type { Probe, ProbeTensor } from "./types";

export const HIDDEN = "values hidden to save space";

export function fmtInt(n: number): string {
  return n.toLocaleString("en-US");
}

/** "16×28×28", "1,152", "16×32"; a scalar is "scalar". */
export function shapeText(shape: number[]): string {
  if (!shape.length) return "scalar";
  if (shape.length === 1) return fmtInt(shape[0]);
  return shape.join("×");
}

/** The station's label line: "conv1 + relu  16×28×28", inputs with their name and dtype. */
export function stationTitle(st: Station): string {
  if (st.isInput) {
    const dt = st.dtype && !/float/.test(st.dtype) ? ` ${st.dtype.replace("int64", "long")}` : "";
    return `${st.inputName ?? "input"}  ${shapeText(st.shape)}${dt}`;
  }
  const rep = st.collapsed && st.collapsed.repeat > 1 ? ` ×${st.collapsed.repeat}` : "";
  return `${st.label}${rep}  ${shapeText(st.shape)}`;
}

/**
 * What a tensor's caps left out, in words: "showing 8 of 32 channels", "maps pooled to 16×16",
 * "values hidden to save space". Empty when everything is shown.
 */
export function capParts(t: ProbeTensor | null | undefined): string[] {
  if (!t) return [];
  if (t.dropped || (!t.data && t.kind !== "scalar")) return t.dropped ? [HIDDEN] : [];
  const parts: string[] = [];
  const shown = t.channels_shown?.length;
  const total = t.channels_total;
  if (shown !== undefined && total !== undefined && shown < total) {
    const what = t.kind === "rows" ? "rows" : "channels";
    parts.push(`showing ${shown} of ${total} ${what}`);
  }
  const ds = t.data?.shape;
  if (ds && t.kind === "maps" && (ds[1] !== t.shape[1] || ds[2] !== t.shape[2])) {
    parts.push(`maps pooled to ${ds[1]}×${ds[2]}`);
  } else if (ds && t.kind === "rows" && ds[1] !== t.shape[1]) {
    parts.push(`rows pooled to ${ds[1]} values`);
  } else if (ds && t.kind === "vector" && ds[0] !== t.shape[0]) {
    parts.push(`pooled to ${fmtInt(ds[0])} of ${fmtInt(t.shape[0])} values`);
  }
  return parts;
}

export function capLabel(t: ProbeTensor | null | undefined): string {
  return capParts(t).join(" · ");
}

/** The station's second line: caps, "values hidden ...", or nothing. */
export function stationNote(d: StationData | null): string {
  if (!d) return "";
  return d.dropped ? HIDDEN : capLabel(d.tensor);
}

/** The footer line: channels shown overall, the voxel rule, and what the size budget hid. */
export function summary(layout: Layout, data: (StationData | null)[], probe: Probe | null | undefined): string {
  if (!layout.stations.length) return layout.message ?? "";
  if (!probe) return "shapes only · no probe yet";
  const parts: string[] = [];
  if (layout.mode === "cnn") {
    let shown = 0;
    let total = 0;
    layout.stations.forEach((st, i) => {
      const d = data[i];
      if (st.isInput || st.kind !== "maps" || !d || d.dropped) return;
      shown += d.tensor.channels_shown?.length ?? 0;
      total += d.tensor.channels_total ?? st.shape[0];
    });
    if (total) parts.push(`showing ${fmtInt(shown)} of ${fmtInt(total)} channels · top ${Math.round(TOP_FRACTION * 100)}% of each map`);
  }
  const hidden = data.filter((d) => d?.dropped).length;
  if (hidden) {
    const kb = probe.budget ? ` (size budget ${Math.round(probe.budget.max_bytes / 1000)} KB)` : "";
    parts.push(`${hidden} of ${layout.stations.length} layers: ${HIDDEN}${kb}`);
  }
  const missing = data.filter((d) => !d).length;
  if (missing === layout.stations.length) parts.push("the probe doesn't match this model: shapes only");
  if (probe.error) parts.push(`probe stopped: ${probe.error.message}`);
  if (layout.message) parts.push(layout.message);
  return parts.join(" · ");
}
