// The 3D feature-map view ("the stage"), on plain three.js.
//
// CNNs (a float [C, H, W] input) are drawn like the approved v1 mockup: each layer's output
// is a slab of feature maps (one sheet of sparse viridis voxels per kept channel) inside a
// warm-grey wireframe, shrinking stage by stage into the flatten column and the class bars.
// Everything else (transformers, token models, several inputs) is a flat row of cards:
// token x hidden heat maps on planes, blocks framed, residuals as blue arcs.
//
// Data comes from the engine: describe()'s graph for structure and shapes, a wb.probe/1
// report for values. A new probe of the same shapes is swapped in place with a short
// crossfade, so scrubbing training snapshots shows the maps sharpening.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { bindInfo, bindProbe, heatField, mapsField, waferField, waferSlots, type BindInfo, type StationData } from "./binding";
import {
  buildLayout, emptyLayout, hasBars, place, receptiveField, stationsForPath,
  type Layout, type Place, type Placement, type Station,
} from "./layout";
import { probeMismatch } from "./compat";
import { stationNote, stationTitle, summary } from "./labels";
import { COLORS, FONT, disposeObject, makeCells, makeHeat, textSprite, voxelMaterial, type Cells, type Heat, type MixUniform } from "./materials";
import { decodeTensor, softmax } from "./probe";
import type { Describe, Probe } from "./types";

export interface StageOptions {
  /** A click on a layer (its module path, or "line:N" for an op such as F.max_pool2d), or null. */
  onSelect?(path: string | null): void;
}

export interface Stage {
  setModel(desc: any): void;
  setProbe(probe: any | null): void;
  select(path: string | null): void;
  resize(): void;
  dispose(): void;
}

type Preset = "front" | "three" | "top";

interface Bars {
  meshes: THREE.Mesh[];
  materials: THREE.MeshBasicMaterial[];
  from: number[];
  to: number[];
  x0: number;
  slot: number;
  labels: THREE.Group | null;
  values: THREE.Sprite[];
}

interface View {
  st: Station;
  p: Place;
  group: THREE.Group;
  wire: THREE.LineSegments;
  dashed: THREE.LineSegments;
  baseColor: number;
  pick: THREE.Mesh | null;
  label: THREE.Sprite;
  note: THREE.Sprite | null;
  noteText: string;
  data: THREE.Group | null;
  sig: string;
  cells?: Cells;
  heats?: Heat[];
  bars?: Bars;
  dropped: boolean;
}

const VIEW = 14;           // world units visible vertically at zoom 1
const FADE_MS = 380;
const SWEEP_PER_S = 9;     // kernel positions per second
const DIRS: Record<Preset, THREE.Vector3> = {
  front: new THREE.Vector3(0, 0, 1),
  three: new THREE.Vector3(-9, 8.5, 14).normalize(),
  top: new THREE.Vector3(0, 1, 0.02).normalize(),
};

export function createStage(container: HTMLElement, opts: StageOptions = {}): Stage {
  if (getComputedStyle(container).position === "static") container.style.position = "relative";
  const hud = makeHud(container);

  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true });
  } catch {
    hud.setSummary("The 3D view needs WebGL, which this browser does not offer.");
    return { setModel() {}, setProbe() {}, select() {}, resize() {}, dispose() { hud.root.remove(); } };
  }
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.setClearColor(0x000000, 1);
  const canvas = renderer.domElement;
  canvas.style.display = "block";
  canvas.style.width = "100%";
  canvas.style.height = "100%";
  canvas.style.outline = "none";
  container.prepend(canvas);

  const scene = new THREE.Scene();
  const cam = new THREE.OrthographicCamera(-VIEW / 2, VIEW / 2, VIEW / 2, -VIEW / 2, -2000, 2000);
  cam.position.set(-9, 8.5, 14);
  const controls = new OrbitControls(cam, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.screenSpacePanning = true;
  controls.zoomToCursor = true;

  const mix: MixUniform = { value: 1 };
  let fadeStart = 0;
  let desc: Describe | null = null;
  let probe: Probe | null = null;
  let layout: Layout = emptyLayout(null);
  let info: BindInfo = bindInfo(null);
  let placement: Placement = { places: [], cell: 0.17, length: 0 };
  let views: View[] = [];
  let data: (StationData | null)[] = [];
  let root = new THREE.Group();
  scene.add(root);
  let selected: number[] = [];
  let selectedPath: string | null = null;
  let preset: Preset = "three";
  let structure = "";
  let camGoal: { target: THREE.Vector3; pos: THREE.Vector3; zoom: number } | null = null;
  let dirty = true;
  let disposed = false;
  let kernel: ReturnType<typeof makeKernel> | null = null;
  let sweep = 0;
  let labelFloor = 0;
  let autoFit = true;
  let refusal: string | null = null;
  let lastSweepCell = -1;

  controls.addEventListener("change", () => { dirty = true; });
  controls.addEventListener("start", () => { camGoal = null; autoFit = false; });

  // ------------------------------------------------------------------ build

  function build() {
    disposeObject(root);
    root = new THREE.Group();
    scene.add(root);
    views = [];
    layout = desc ? buildLayout(desc) : emptyLayout(null);
    info = bindInfo(desc);
    placement = place(layout);
    const cnn = layout.mode === "cnn";
    for (const st of layout.stations) views.push(makeView(st, placement.places[st.index], cnn));
    const p = currentProbe();
    const first = bindProbe(layout, p, info);
    const sig = layout.mode + "|" + layout.stations.map((s) => `${s.key}:${s.shape.join("x")}`).join(",");
    if (sig !== structure) preset = cnn ? "three" : "front";
    placeLabels(views.map((v) => noteFor(v, first[v.st.index], p)), DIRS[preset]);
    decorate(cnn);
    kernel = cnn ? makeKernel() : null;
    if (kernel) root.add(kernel.group);
    data = layout.stations.map(() => null);
    applyProbe(false);
    selected = stationsForPath(layout, selectedPath);
    paintSelection();
    if (sig !== structure) {
      structure = sig;
      autoFit = true;
      hud.setPreset(preset);
      frame(fitTarget(allPoints(DIRS[preset]), DIRS[preset], 1.08), true);
    }
    dirty = true;
  }

  function makeView(st: Station, p: Place, cnn: boolean): View {
    const group = new THREE.Group();
    group.position.set(p.x, p.y, p.z);
    root.add(group);
    const shape = cnn ? new THREE.BoxGeometry(p.w, p.h, p.d) : new THREE.PlaneGeometry(p.w, p.h);
    const edges = new THREE.EdgesGeometry(shape);
    shape.dispose();
    const baseColor = st.flatten ? COLORS.flatten : COLORS.wire;
    const wire = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: baseColor, transparent: true, opacity: cnn ? 1 : 0.8 }));
    const dashed = new THREE.LineSegments(edges, new THREE.LineDashedMaterial({ color: COLORS.hidden, dashSize: 0.14, gapSize: 0.1 }));
    dashed.computeLineDistances();
    dashed.visible = false;
    for (const l of [wire, dashed]) {
      l.position.set(p.w / 2, 0, 0);
      group.add(l);
    }
    let pick: THREE.Mesh | null = null;
    if (!st.isInput) {
      const pg = cnn ? new THREE.BoxGeometry(Math.max(p.w, 0.5), p.h, Math.max(p.d, 0.4)) : new THREE.BoxGeometry(Math.max(p.w, 0.4), Math.max(p.h, 0.4), 0.2);
      pick = new THREE.Mesh(pg, new THREE.MeshBasicMaterial({ visible: false }));
      pick.position.set(p.w / 2, 0, 0);
      pick.userData.station = st.index;
      group.add(pick);
    }
    const label = textSprite(stationTitle(st), COLORS.text, cnn ? 0.3 : 0.34);
    group.add(label);
    return { st, p, group, wire, dashed, baseColor, pick, label, note: null, noteText: "", data: null, sig: "", dropped: false };
  }

  /**
   * The probe to draw: none when it belongs to another model (another class, or layers and
   * shapes that changed since a saved snapshot was made). `refusal` says why.
   */
  function currentProbe(): Probe | null {
    refusal = probeMismatch(desc, probe);
    return refusal ? null : probe;
  }

  function noteFor(v: View, d: StationData | null, p: Probe | null): string {
    if (d) return stationNote(d).replace(/(^|· )showing /g, "$1");
    return p && !v.st.isInput && layout.stations.length ? "no value recorded" : "";
  }

  /**
   * Each label sits under its own station (as in the v1 mockup). One that would overlap a
   * label already placed, as seen from the camera preset `dir`, drops a row; dropping moves
   * a label straight down on screen, so the check is done in screen space.
   */
  function placeLabels(notes: string[], dir: THREE.Vector3) {
    const cnn = layout.mode === "cnn";
    const { x: bx, y: by } = basis(dir);
    const rowH = cnn ? 0.66 : 0.72;
    const labelH = cnn ? 0.3 : 0.34;
    const noteH = cnn ? 0.3 : 0.32;
    const placed: [number, number, number, number][] = [];
    labelFloor = 0;
    const order = [...views].sort((a, b) => a.st.lane - b.st.lane || a.st.index - b.st.index);
    for (const v of order) {
      const { p, label } = v;
      const note = notes[v.st.index] ?? "";
      const noteW = note ? ((cnn ? 0.24 : 0.26) * (24 * note.length + 16)) / 56 : 0;
      const w = Math.max(label.scale.x, noteW) + 0.25;
      const h = labelH + (note ? noteH : 0);
      // start just under the station's on-screen outline, centred on it
      const c = new THREE.Vector3(p.x + p.w / 2, p.y, p.z);
      let low = Infinity;
      for (let i = 0; i < 8; i++) {
        const q = new THREE.Vector3(p.x + (i & 1 ? p.w : 0), p.y + (i & 2 ? 1 : -1) * p.h / 2, p.z + (i & 4 ? 1 : -1) * (cnn ? p.d / 2 : 0));
        low = Math.min(low, q.dot(by));
      }
      const pt = c.clone().addScaledVector(by, low - c.dot(by) - (cnn ? 0.45 : 0.32));
      for (let r = 0; r < 12; r++) {
        const sx = pt.dot(bx), sy = pt.dot(by);
        const rect: [number, number, number, number] = [sx - w / 2, sx + w / 2, sy - h + labelH / 2, sy + labelH / 2];
        if (!placed.some((q) => !(rect[1] < q[0] || rect[0] > q[1] || rect[3] < q[2] || rect[2] > q[3])) || r === 11) {
          placed.push(rect);
          break;
        }
        pt.addScaledVector(by, -rowH);
      }
      label.position.set(pt.x - p.x, pt.y - p.y, pt.z - p.z);
      v.note?.position.copy(label.position).addScaledVector(by, cnn ? -0.3 : -0.32);
      v.label.userData.down = by.clone();
      if (v.st.lane === 0) labelFloor = Math.min(labelFloor, pt.y - (note ? noteH : 0));
    }
  }

  function setNote(v: View, text: string, dim: boolean) {
    if (v.noteText === text && v.note) return;
    disposeObject(v.note);
    v.note = null;
    v.noteText = text;
    if (!text) return;
    const cnn = layout.mode === "cnn";
    const s = textSprite(text, dim ? COLORS.textDim : COLORS.text, cnn ? 0.24 : 0.26);
    const down = (v.label.userData.down as THREE.Vector3 | undefined) ?? new THREE.Vector3(0, 1, 0);
    s.position.copy(v.label.position).addScaledVector(down, cnn ? -0.3 : -0.32);
    v.note = s;
    v.group.add(s);
  }

  // ------------------------------------------------------------------ decorations

  function arcApex(a: View, b: View): number {
    const pa = a.p.x + a.p.w / 2, pb = b.p.x + b.p.w / 2;
    return Math.max(a.p.y + a.p.h / 2, b.p.y + b.p.h / 2) + 0.7 + 0.07 * Math.abs(pb - pa);
  }

  function decorate(cnn: boolean) {
    const deco = new THREE.Group();
    root.add(deco);
    const lineMat = (color: number, opacity = 1) => new THREE.LineBasicMaterial({ color, transparent: true, opacity });
    const skipPairs = new Set(layout.skips.map((s) => `${s.from}>${s.to}`));

    // connectors: the flat row's dataflow, and (3D) where a side branch leaves or joins
    const pts: THREE.Vector3[] = [];
    for (const v of views) {
      for (const i of v.st.inputs) {
        const a = views[i];
        if (skipPairs.has(`${i}>${v.st.index}`)) continue;
        if (cnn && a.st.lane === v.st.lane) continue;
        pts.push(new THREE.Vector3(a.p.x + a.p.w, a.p.y, a.p.z), new THREE.Vector3(v.p.x, v.p.y, v.p.z));
      }
      // fans from the last slab of maps into the flatten column (v1)
      if (cnn && v.st.flatten && v.st.inputs.length) {
        const a = views[v.st.inputs[0]];
        const ax = a.p.x + a.p.w, hy = a.p.h / 2, hz = a.p.d / 2, by = v.p.h / 2;
        for (const [yy, zz] of [[hy, hz], [hy, -hz], [-hy, hz], [-hy, -hz]]) {
          pts.push(new THREE.Vector3(ax, a.p.y + yy, a.p.z + zz), new THREE.Vector3(v.p.x, v.p.y + (yy > 0 ? by : -by), v.p.z));
        }
      }
    }
    if (pts.length) deco.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), lineMat(COLORS.wireDim, 0.75)));

    // skip connections: blue arcs over the top
    for (const s of layout.skips) {
      const a = views[s.from], b = views[s.to];
      const pa = new THREE.Vector3(a.p.x + a.p.w / 2, a.p.y + a.p.h / 2, a.p.z);
      const pb = new THREE.Vector3(b.p.x + b.p.w / 2, b.p.y + b.p.h / 2, b.p.z);
      const apex = arcApex(a, b);
      let ctrl = new THREE.Vector3((pa.x + pb.x) / 2, 2 * apex - (pa.y + pb.y) / 2, (pa.z + pb.z) / 2);
      if (a.st.lane !== b.st.lane) {
        // from a side branch back into the main row: leave its far side, bend down into the target
        pa.set(a.p.x + a.p.w, a.p.y, a.p.z);
        ctrl = new THREE.Vector3(pb.x, pa.y, (pa.z + pb.z) / 2);
      }
      const curve = new THREE.QuadraticBezierCurve3(pa, ctrl, pb);
      const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 64, cnn ? 0.035 : 0.025, 6, false),
        new THREE.MeshBasicMaterial({ color: COLORS.skip, transparent: true, opacity: 0.9 }));
      deco.add(tube);
      const dot = new THREE.Mesh(new THREE.SphereGeometry(cnn ? 0.08 : 0.06, 12, 8), new THREE.MeshBasicMaterial({ color: COLORS.skip }));
      dot.position.copy(pb);
      deco.add(dot);
    }

    // blocks: a bracket under the slabs (3D) or a frame around the cards (flat)
    const main = views.filter((v) => v.st.lane === 0);
    const maxD = Math.max(0.5, ...main.map((v) => v.p.d));
    const deepest = Math.max(0, ...layout.groups.map((g) => g.depth));
    for (const span of layout.groups) {
      const vs = span.stations.map((i) => views[i]);
      const x0 = Math.min(...vs.map((v) => v.p.x));
      const x1 = Math.max(...vs.map((v) => v.p.x + v.p.w));
      const title = `${span.module} · ${span.type}${span.repeat > 1 ? `  × ${span.repeat}` : ""}`;
      if (cnn) {
        const y = labelFloor - 0.85 - span.depth * 0.75;
        const z = maxD / 2;
        const seg = [new THREE.Vector3(x0, y, z), new THREE.Vector3(x1, y, z), new THREE.Vector3(x0, y, z),
          new THREE.Vector3(x0, y + 0.22, z), new THREE.Vector3(x1, y, z), new THREE.Vector3(x1, y + 0.22, z)];
        deco.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(seg), lineMat(COLORS.wire, 0.7)));
        const t = textSprite(title, COLORS.text, 0.28);
        t.position.set((x0 + x1) / 2, y - 0.3, z);
        deco.add(t);
        if (span.repeat > 1) {
          const s2 = textSprite(`showing 1 of ${span.repeat} identical blocks`, COLORS.textDim, 0.22);
          s2.position.set((x0 + x1) / 2, y - 0.6, z);
          deco.add(s2);
        }
      } else {
        const pad = 0.3 + (deepest - span.depth) * 0.55;
        const inside = new Set(span.stations);
        const arcs = layout.skips.filter((k) => inside.has(k.from) && inside.has(k.to)).map((k) => arcApex(views[k.from], views[k.to]));
        const top = Math.max(...vs.map((v) => v.p.y + v.p.h / 2), ...arcs) + pad + (span.repeat > 1 ? 0.15 : 0);
        const bot = Math.min(...vs.map((v) => v.p.y - v.p.h / 2)) - pad - 0.95;
        const a = x0 - pad, b = x1 + pad;
        const rect = [[a, top], [b, top], [b, top], [b, bot], [b, bot], [a, bot], [a, bot], [a, top]]
          .map(([x, y]) => new THREE.Vector3(x, y, -0.01));
        deco.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(rect), lineMat(COLORS.wire, 0.45)));
        if (span.repeat > 1) {
          // the hidden copies, as two offset outlines behind
          for (let k = 1; k <= Math.min(2, span.repeat - 1); k++) {
            const o = 0.12 * k;
            const back = [[a + o, top + o], [b + o, top + o], [b + o, top + o], [b + o, bot + o]]
              .map(([x, y]) => new THREE.Vector3(x, y, -0.02 * k));
            deco.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(back), lineMat(COLORS.wire, 0.25)));
          }
        }
        const t = textSprite(title, COLORS.text, 0.3);
        t.center.set(0, 0);
        t.position.set(a + 0.08, top + 0.06, 0);
        deco.add(t);
      }
    }
  }

  // ------------------------------------------------------------------ data

  function applyProbe(animate: boolean) {
    const p = currentProbe();
    const next = bindProbe(layout, p, info);
    const m = mix.value;
    for (const v of views) {
      const d = next[v.st.index];
      v.dropped = !!d?.dropped;
      v.wire.visible = !v.dropped;
      v.dashed.visible = v.dropped;
      setNote(v, noteFor(v, d, p), !v.dropped);
      if (!d || d.dropped || !hasDrawable(v.st, d)) {
        clearData(v);
        continue;
      }
      const withBars = hasBars(v.st);
      const sig = `${d.signature}|${withBars}`;
      if (!v.data || v.sig !== sig) {
        clearData(v);
        createData(v, d, withBars);
        v.sig = sig;
        updateData(v, d, m, true);
      } else {
        updateData(v, d, m, false);
      }
    }
    data = next;
    if (animate && p) {
      mix.value = 0;
      fadeStart = performance.now();
    } else {
      mix.value = 1;
      for (const v of views) if (v.bars) setBarLengths(v.bars, 1);
    }
    hud.setSummary(refusal ? `${refusal} Showing shapes only.` : summary(layout, data, p), !!refusal);
    paintSelection();
    dirty = true;
  }

  function hasDrawable(st: Station, d: StationData): boolean {
    return !!d.tensor.data && (st.kind === "maps" || st.kind === "rows" || st.kind === "vector");
  }

  function clearData(v: View) {
    disposeObject(v.data);
    v.data = null;
    v.sig = "";
    v.cells = undefined;
    v.heats = undefined;
    v.bars = undefined;
  }

  function createData(v: View, d: StationData, withBars: boolean) {
    const { st, p } = v;
    const t = d.tensor;
    const g = new THREE.Group();
    v.data = g;
    v.group.add(g);
    const cnn = layout.mode === "cnn";
    const ds = t.data!.shape;
    if (cnn && st.kind === "maps" && !(st.isInput && ds[0] <= 4)) {
      const f = mapsField(t);
      const offsets = new Float32Array(f.k * f.h * f.w * 3);
      const ch = p.h / f.h, cw = p.d / f.w;
      let o = 0;
      for (let c = 0; c < f.k; c++) {
        const x = ((f.channels[c] + 0.5) / f.total) * p.w;
        for (let yy = 0; yy < f.h; yy++) {
          for (let zz = 0; zz < f.w; zz++) {
            offsets[o++] = x;
            offsets[o++] = p.h / 2 - (yy + 0.5) * ch;
            offsets[o++] = (zz + 0.5) * cw - p.d / 2;
          }
        }
      }
      // thin boxes, not flat squares: a sheet of voxels per channel that still reads from the front and top
      const thick = Math.max(0.02, Math.min((0.6 * p.w) / f.total, Math.min(cw, ch) * 0.92));
      const base = new THREE.BoxGeometry(thick, ch * 0.92, cw * 0.92);
      v.cells = makeCells(base, offsets, voxelMaterial(mix, { additive: true, opacity: 0.85, lo: 0.25, span: 0.75 }));
      g.add(v.cells.mesh);
    } else if (cnn && (st.kind === "maps" || st.kind === "rows")) {
      // the input image (or a [C, L] tensor): flat viridis planes facing along the network
      const f = heatField(t);
      const n = f.images.length;
      v.heats = f.images.map((_, c) => {
        const h = makeHeat(p.d, p.h, f.rows, f.cols, mix, { span: 0.95 });
        h.mesh.rotation.y = -Math.PI / 2;
        const chIdx = t.channels_shown?.[c] ?? c;
        const total = t.channels_total ?? n;
        h.mesh.position.set(((chIdx + 0.5) / total) * p.w, 0, 0);
        g.add(h.mesh);
        return h;
      });
    } else if (cnn && st.kind === "vector") {
      const slots = waferSlots(st, withBars, t);
      const wh = p.h / slots;
      const offsets = new Float32Array(slots * 3);
      for (let k = 0; k < slots; k++) offsets.set([p.w / 2, p.h / 2 - (k + 0.5) * wh, 0], k * 3);
      const base = new THREE.BoxGeometry(0.08, wh * 0.78, p.d * 0.9);
      v.cells = makeCells(base, offsets, voxelMaterial(mix, { additive: false, opacity: 0.95, lo: 0, span: 1 }));
      g.add(v.cells.mesh);
    } else {
      // flat view: heat maps on planes
      const f = heatField(t);
      const vertical = st.kind === "vector" && p.h > p.w;
      const rows = vertical ? f.cols : f.rows, cols = vertical ? f.rows : f.cols;
      const deck = Math.min(f.images.length, 8);
      const iw = p.w - (deck - 1) * 0.12, ih = p.h - (deck - 1) * 0.12;
      v.heats = f.images.slice(0, deck).map((_, c) => {
        const h = makeHeat(iw, ih, rows, cols, mix);
        h.mesh.position.set(iw / 2 + c * 0.12, (deck - 1 - c) * 0.12 - (deck - 1) * 0.06, -0.04 * (deck - 1 - c));
        g.add(h.mesh);
        return h;
      });
    }
    if (withBars) v.bars = makeBars(v, g);
  }

  function updateData(v: View, d: StationData, m: number, fresh: boolean) {
    const t = d.tensor;
    if (v.cells) {
      if (v.st.kind === "maps" && layout.mode === "cnn") {
        const f = mapsField(t);
        v.cells.set(f.v, f.on, m, fresh);
      } else {
        v.cells.set(waferField(t, v.cells.count), null, m, fresh);
      }
    }
    if (v.heats) {
      const f = heatField(t);
      v.heats.forEach((h, i) => h.set(f.images[i], m, fresh));
    }
    if (v.bars) updateBars(v, d, m, fresh);
  }

  function makeBars(v: View, g: THREE.Group): Bars {
    const n = v.st.shape[0];
    const slot = v.p.h / n;
    const x0 = v.p.w + 0.35;
    const meshes: THREE.Mesh[] = [];
    const materials: THREE.MeshBasicMaterial[] = [];
    for (let k = 0; k < n; k++) {
      const mat = new THREE.MeshBasicMaterial({ color: COLORS.bar, transparent: true, opacity: 0.75 });
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, slot * 0.5, 0.05), mat);
      mesh.position.set(x0, v.p.h / 2 - (k + 0.5) * slot, 0);
      mesh.userData.noFit = true;
      g.add(mesh);
      meshes.push(mesh);
      materials.push(mat);
    }
    return { meshes, materials, from: new Array(n).fill(0), to: new Array(n).fill(0), x0, slot, labels: null, values: [] };
  }

  function updateBars(v: View, d: StationData, m: number, fresh: boolean) {
    const b = v.bars!;
    const logits = decodeTensor(d.tensor);
    if (!logits) return;
    const probs = softmax(logits);
    let top = 0;
    probs.forEach((q, i) => { if (q > probs[top]) top = i; });
    const len = (q: number) => 0.15 + q * 4.2;
    for (let k = 0; k < b.meshes.length; k++) {
      b.from[k] = fresh ? len(probs[k] ?? 0) : b.from[k] + (b.to[k] - b.from[k]) * m;
      b.to[k] = len(probs[k] ?? 0);
      b.materials[k].color.set(k === top ? COLORS.select : COLORS.bar);
      b.materials[k].opacity = k === top ? 1 : 0.75;
    }
    disposeObject(b.labels);
    const labels = new THREE.Group();
    const cnn = layout.mode === "cnn";
    const small = cnn ? 0.24 : 0.26;
    const pv = v.p;
    for (let k = 0; k < b.meshes.length; k++) {
      const y = pv.h / 2 - (k + 0.5) * b.slot;
      const idx = textSprite(String(k), k === top ? COLORS.textYellow : COLORS.textDim, small);
      idx.position.set(pv.w + 0.15, y, 0.05);
      idx.center.set(0.5, 0.5);
      labels.add(idx);
      const val = textSprite(probs[k].toFixed(2), k === top ? COLORS.textYellow : COLORS.textDim, small * 0.85);
      val.center.set(0, 0.5);
      val.position.set(b.x0, y, 0.05);
      b.values[k] = val;
      labels.add(val);
    }
    const label = probe?.input && typeof (probe.input as Record<string, unknown>).label === "number"
      ? `  · label ${(probe.input as Record<string, unknown>).class_name ?? (probe.input as Record<string, unknown>).label}` : "";
    const head = textSprite(`P(${top}) = ${probs[top].toFixed(2)}${label}`, COLORS.textYellow, cnn ? 0.34 : 0.34);
    head.center.set(0, 0.5);
    head.position.set(b.x0, pv.h / 2 + 0.45, 0.05);
    labels.add(head);
    b.labels = labels;
    v.data!.add(labels);
    setBarLengths(b, mix.value);
  }

  function setBarLengths(b: Bars, t: number) {
    for (let k = 0; k < b.meshes.length; k++) {
      const l = b.from[k] + (b.to[k] - b.from[k]) * t;
      b.meshes[k].scale.x = l;
      b.meshes[k].position.x = b.x0 + l / 2;
      b.values[k]?.position.setX(b.x0 + l + 0.12);
    }
  }

  // ------------------------------------------------------------------ selection and kernel lines

  function paintSelection() {
    const on = new Set(selected);
    for (const v of views) {
      const sel = on.has(v.st.index);
      (v.wire.material as THREE.LineBasicMaterial).color.set(sel ? COLORS.select : v.baseColor);
      (v.dashed.material as THREE.LineDashedMaterial).color.set(sel ? COLORS.select : COLORS.hidden);
    }
    lastSweepCell = -1;
    dirty = true;
  }

  function kernelStation(): View | null {
    if (!kernel) return null;
    for (const i of selected) {
      const v = views[i];
      if (v?.st.conv && v.st.inputs.length) return v;
    }
    return null;
  }

  function makeKernel() {
    const group = new THREE.Group();
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(16 * 3), 3));
    const lines = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: COLORS.kernel, transparent: true, opacity: 0.95, depthTest: false }));
    lines.renderOrder = 5;
    lines.frustumCulled = false;
    lines.userData.noFit = true;
    const cell = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).rotateY(Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: COLORS.select, side: THREE.DoubleSide, depthTest: false }));
    cell.renderOrder = 6;
    cell.userData.noFit = true;
    group.add(lines, cell);
    group.visible = false;
    return { group, lines, cell };
  }

  function updateKernel(dt: number): boolean {
    const v = kernelStation();
    if (!kernel || !v) {
      if (kernel?.group.visible) {
        kernel.group.visible = false;
        return true;
      }
      return false;
    }
    const src = views[v.st.inputs[0]];
    const [, H, W] = v.st.shape;
    const [, Hin, Win] = src.st.shape;
    sweep += dt * SWEEP_PER_S;
    const pos = Math.floor(sweep) % (H * W);
    if (pos === lastSweepCell && kernel.group.visible) return false;
    lastSweepCell = pos;
    const yy = Math.floor(pos / W), xx = pos % W;
    const p = v.p, q = src.p;
    const rf = receptiveField(v.st.conv!, yy, xx, Hin, Win);
    const ox = p.x - 0.01;
    const oy = p.y + p.h / 2 - (yy + 0.5) * (p.h / H);
    const oz = p.z + (xx + 0.5) * (p.d / W) - p.d / 2;
    const ix = q.x + q.w;
    const ya = q.y + q.h / 2 - rf.y0 * (q.h / Hin), yb = q.y + q.h / 2 - rf.y1 * (q.h / Hin);
    const za = q.z - q.d / 2 + rf.x0 * (q.d / Win), zb = q.z - q.d / 2 + rf.x1 * (q.d / Win);
    const corners = [[ya, za], [ya, zb], [yb, zb], [yb, za]];
    const arr = kernel.lines.geometry.getAttribute("position") as THREE.BufferAttribute;
    const a = arr.array as Float32Array;
    corners.forEach(([y, z], i) => {
      a.set([ox, oy, oz, ix, y, z], i * 6);
      const [y2, z2] = corners[(i + 1) % 4];
      a.set([ix, y, z, ix, y2, z2], 24 + i * 6);
    });
    arr.needsUpdate = true;
    kernel.cell.position.set(ox, oy, oz);
    kernel.cell.scale.set(1, p.h / H, p.d / W);
    kernel.group.visible = true;
    return true;
  }

  // ------------------------------------------------------------------ camera

  function corners(box: THREE.Box3, out: THREE.Vector3[]) {
    for (let i = 0; i < 8; i++) {
      out.push(new THREE.Vector3(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z));
    }
  }

  /** Points that outline everything drawn: each object's box corners, and label anchors. */
  function basis(dir: THREE.Vector3) {
    const z = dir.clone().normalize();
    let x = new THREE.Vector3(0, 1, 0).cross(z);
    if (x.lengthSq() < 1e-6) x = new THREE.Vector3(1, 0, 0);
    x.normalize();
    return { x, y: z.clone().cross(x).normalize(), z };
  }

  function allPoints(dir: THREE.Vector3): THREE.Vector3[] {
    const { x: bx, y: by } = basis(dir);
    root.updateMatrixWorld(true);
    const pts: THREE.Vector3[] = [];
    const tmp = new THREE.Box3();
    root.traverse((o) => {
      if ((o as THREE.Sprite).isSprite) {
        // a sprite faces the camera: its four corners in the view plane
        const sp = o as THREE.Sprite;
        if (sp.parent?.visible === false) return;
        const c = sp.getWorldPosition(new THREE.Vector3());
        for (const u of [0, 1]) for (const v of [0, 1]) {
          pts.push(c.clone().addScaledVector(bx, sp.scale.x * (u - sp.center.x)).addScaledVector(by, sp.scale.y * (v - sp.center.y)));
        }
        return;
      }
      if (o.userData.noFit || !o.visible) return;
      const geo = (o as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
      if (!geo) return;
      if (!geo.boundingBox) geo.computeBoundingBox();
      corners(tmp.copy(geo.boundingBox!).applyMatrix4(o.matrixWorld), pts);
    });
    if (!pts.length) corners(new THREE.Box3(new THREE.Vector3(-3, -3, -3), new THREE.Vector3(3, 3, 3)), pts);
    return pts;
  }

  function stationPoints(ids: number[]): THREE.Vector3[] {
    const pts: THREE.Vector3[] = [];
    for (const i of ids) {
      const p = views[i]?.p;
      if (!p) continue;
      corners(new THREE.Box3(new THREE.Vector3(p.x, p.y - p.h / 2 - 0.9, p.z - p.d / 2),
        new THREE.Vector3(p.x + p.w + p.bars, p.y + p.h / 2, p.z + p.d / 2)), pts);
    }
    return pts;
  }

  function fitTarget(pts: THREE.Vector3[], dir: THREE.Vector3, margin: number) {
    const aspect = Math.max(0.1, canvas.clientWidth / Math.max(1, canvas.clientHeight)) || 1;
    const { x, y, z } = basis(dir);
    const c = pts.reduce((acc, p) => acc.add(p), new THREE.Vector3()).divideScalar(Math.max(1, pts.length));
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const p of pts) {
      const pt = p.clone().sub(c);
      const px = pt.dot(x), py = pt.dot(y);
      x0 = Math.min(x0, px); x1 = Math.max(x1, px); y0 = Math.min(y0, py); y1 = Math.max(y1, py);
    }
    const target = c.clone().addScaledVector(x, (x0 + x1) / 2).addScaledVector(y, (y0 + y1) / 2);
    const zoom = Math.min((VIEW * aspect) / ((x1 - x0) * margin + 0.6), VIEW / ((y1 - y0) * margin + 0.6));
    return { target, pos: target.clone().addScaledVector(z, 200), zoom: Math.max(0.01, Math.min(zoom, 8)) };
  }

  function frame(goal: { target: THREE.Vector3; pos: THREE.Vector3; zoom: number }, instant: boolean) {
    if (instant) {
      controls.target.copy(goal.target);
      cam.position.copy(goal.pos);
      cam.zoom = goal.zoom;
      cam.updateProjectionMatrix();
      controls.update();
      camGoal = null;
    } else {
      camGoal = goal;
    }
    dirty = true;
  }

  function setPreset(p: Preset) {
    preset = p;
    hud.setPreset(p);
    placeLabels(views.map((v) => v.noteText), DIRS[p]);
    const pts = selected.length ? stationPoints(selected) : allPoints(DIRS[p]);
    frame(fitTarget(pts, DIRS[p], selected.length ? 2.4 : 1.08), false);
  }

  let shownSize = false;
  function resize() {
    const w = Math.max(1, container.clientWidth), h = Math.max(1, container.clientHeight);
    renderer.setSize(w, h, false);
    const a = w / h;
    cam.left = (-VIEW * a) / 2;
    cam.right = (VIEW * a) / 2;
    cam.top = VIEW / 2;
    cam.bottom = -VIEW / 2;
    cam.updateProjectionMatrix();
    dirty = true;
    // Fitted while hidden (a tab with display: none has no size): fit again once it shows.
    const visible = w > 2 && h > 2;
    if (visible && !shownSize && autoFit && views.length) {
      frame(fitTarget(allPoints(DIRS[preset]), DIRS[preset], 1.08), true);
    }
    shownSize = visible;
  }

  // ------------------------------------------------------------------ input

  let downAt: [number, number] | null = null;
  const raycaster = new THREE.Raycaster();
  const onDown = (e: PointerEvent) => { downAt = [e.clientX, e.clientY]; };
  const onUp = (e: PointerEvent) => {
    if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5) return;
    downAt = null;
    const r = canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    raycaster.setFromCamera(ndc, cam);
    const picks = views.map((v) => v.pick).filter((p): p is THREE.Mesh => !!p);
    const hit = raycaster.intersectObjects(picks, false)[0];
    const st = hit ? layout.stations[hit.object.userData.station as number] : null;
    const path = st?.path ?? null;
    selectPath(path, false);
    opts.onSelect?.(path);
  };
  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointerup", onUp);
  hud.onPreset = (p) => (p === "fit" ? frame(fitTarget(allPoints(DIRS[preset]), DIRS[preset], 1.08), false) : setPreset(p));

  function selectPath(path: string | null, move: boolean) {
    selectedPath = path;
    selected = stationsForPath(layout, path);
    paintSelection();
    if (move && selected.length) frame(fitTarget(stationPoints(selected), DIRS[preset], 2.4), false);
  }

  // ------------------------------------------------------------------ loop

  let raf = 0;
  let last = performance.now();
  const loop = (now: number) => {
    raf = requestAnimationFrame(loop);
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    let active = false;
    if (mix.value < 1) {
      const lin = Math.min(1, (now - fadeStart) / FADE_MS);
      mix.value = lin * lin * (3 - 2 * lin);
      for (const v of views) if (v.bars) setBarLengths(v.bars, mix.value);
      active = true;
    }
    if (camGoal) {
      const k = 1 - Math.exp(-dt * 9); // time-based, so a slow frame rate still arrives
      controls.target.lerp(camGoal.target, k);
      cam.position.lerp(camGoal.pos, k);
      cam.zoom += (camGoal.zoom - cam.zoom) * k;
      cam.updateProjectionMatrix();
      if (cam.position.distanceTo(camGoal.pos) < 0.01 && Math.abs(cam.zoom - camGoal.zoom) < 0.002) camGoal = null;
      active = true;
    }
    if (updateKernel(dt)) active = true;
    if (controls.update()) active = true;
    if (active || dirty) {
      renderer.render(scene, cam);
      dirty = false;
    }
  };

  const ro = new ResizeObserver(() => resize());
  ro.observe(container);
  resize();
  raf = requestAnimationFrame(loop);

  // labels are drawn into canvases: redraw them once the web font is in
  const fonts = (document as Document & { fonts?: FontFaceSet }).fonts;
  if (fonts && fonts.status !== "loaded") {
    fonts.ready.then(() => { if (!disposed && desc) build(); }).catch(() => {});
  }

  return {
    setModel(d: any) {
      desc = (d ?? null) as Describe | null;
      build();
    },
    setProbe(p: any | null) {
      const had = !!probe;
      probe = (p ?? null) as Probe | null;
      applyProbe(true);
      if (had !== !!probe) {
        // notes and class bars came or went: lay the labels out again, and refit an untouched view
        placeLabels(views.map((v) => v.noteText), DIRS[preset]);
        if (autoFit && !selected.length) frame(fitTarget(allPoints(DIRS[preset]), DIRS[preset], 1.08), !had);
      }
    },
    select(path: string | null) {
      selectPath(path ?? null, true);
    },
    resize,
    dispose() {
      if (disposed) return;
      disposed = true;
      cancelAnimationFrame(raf);
      ro.disconnect();
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointerup", onUp);
      controls.dispose();
      disposeObject(root);
      scene.clear();
      renderer.renderLists.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
      hud.root.remove();
      views = [];
    },
  };
}

// --------------------------------------------------------------------------- overlay

function makeHud(container: HTMLElement) {
  const root = document.createElement("div");
  root.className = "wb-stage-hud";
  root.style.cssText = `position:absolute;inset:0;pointer-events:none;font:11px/1.4 ${FONT};color:#8a8475;`;
  const bar = document.createElement("div");
  bar.style.cssText = "position:absolute;top:8px;right:8px;display:flex;gap:2px;pointer-events:auto;" +
    "background:rgba(14,13,12,.82);border:1px solid #2a2724;border-radius:6px;padding:2px;";
  const buttons = new Map<string, HTMLButtonElement>();
  const api = {
    root,
    onPreset: null as null | ((p: Preset | "fit") => void),
    setSummary(text: string, warn = false) {
      sum.textContent = text;
      sum.style.color = warn ? "#ffd35a" : "#a59d90";
    },
    setPreset(p: Preset) {
      for (const [k, b] of buttons) {
        const on = k === p;
        b.setAttribute("aria-pressed", String(on));
        b.style.color = on ? "#ffd35a" : "#a59d90";
        b.style.background = on ? "rgba(255,211,90,.08)" : "transparent";
      }
    },
  };
  for (const [key, text, title] of [["front", "Front", "Look along the network from the side"],
    ["three", "¾", "Three-quarter view"], ["top", "Top", "Look down from above"], ["fit", "Fit", "Fit everything in view"]] as const) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = text;
    b.title = title;
    b.style.cssText = `font:500 11px ${FONT};color:#a59d90;background:transparent;border:0;border-radius:4px;padding:3px 8px;cursor:pointer;`;
    b.addEventListener("click", () => api.onPreset?.(key));
    if (key !== "fit") buttons.set(key, b);
    bar.appendChild(b);
  }
  // One footer row, so the hint and the summary never overlap in a narrow panel: the hint
  // gives way (ellipsis) and the summary wraps.
  const foot = document.createElement("div");
  foot.style.cssText = "position:absolute;left:10px;right:10px;bottom:8px;display:flex;align-items:flex-end;gap:16px;";
  const hint = document.createElement("div");
  hint.style.cssText = "flex:1 1 0;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;";
  hint.textContent = "drag to orbit · right-drag to pan · scroll to zoom · click a block";
  hint.title = hint.textContent;
  const sum = document.createElement("div");
  sum.style.cssText = "flex:0 1 auto;max-width:70%;text-align:right;color:#a59d90;";
  foot.append(hint, sum);
  root.append(bar, foot);
  container.appendChild(root);
  return api;
}

