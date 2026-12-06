// Shaders and small three.js helpers for the stage: viridis voxels and heat maps that
// crossfade between two probes, text sprites, and GPU clean-up.
import * as THREE from "three";

/** The shared visual language (mockup/concepts/BRIEF.md). */
export const COLORS = {
  wire: 0x948979,        // warm-grey wireframe
  wireDim: 0x5b554b,     // connectors, fans
  hidden: 0x5f5c58,      // budget-dropped tensors (neutral grey, dashed)
  select: 0xffd35a,      // "look here"
  kernel: 0xeb8423,      // kernel lines
  skip: 0x65c8d0,        // skip connections
  flatten: 0xc06bd8,     // the flatten column (v1 mockup)
  bar: 0x65c8d0,
  text: "#a59d90",
  textDim: "#6f695f",
  textYellow: "#ffd35a",
};

export const FONT = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";

/** Viridis (polynomial fit, the same as the v1 mockup's viridis()). */
const VIRIDIS = /* glsl */ `
vec3 viridis(float t) {
  t = clamp(t, 0.0, 1.0);
  const vec3 c0 = vec3(0.2777273272234177, 0.005407344544966578, 0.3340998053353061);
  const vec3 c1 = vec3(0.1050930431085774, 1.404613529898575, 1.384590162594685);
  const vec3 c2 = vec3(-0.3308618287255563, 0.214847559468213, 0.09509516302823659);
  const vec3 c3 = vec3(-4.634230498983486, -5.799100973351585, -19.33244095627987);
  const vec3 c4 = vec3(6.228269936347081, 14.17993336680509, 56.69055260068105);
  const vec3 c5 = vec3(4.776384997670288, -13.74514537774601, -65.35303263337234);
  const vec3 c6 = vec3(-5.435455855934631, 4.645852612178535, 26.3124352495832);
  return clamp(c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6))))), 0.0, 1.0);
}`;

/** Viridis on the CPU, for anything not drawn by these shaders. */
export function viridis(t: number): [number, number, number] {
  const c = [
    [0.2777273272234177, 0.005407344544966578, 0.3340998053353061],
    [0.1050930431085774, 1.404613529898575, 1.384590162594685],
    [-0.3308618287255563, 0.214847559468213, 0.09509516302823659],
    [-4.634230498983486, -5.799100973351585, -19.33244095627987],
    [6.228269936347081, 14.17993336680509, 56.69055260068105],
    [4.776384997670288, -13.74514537774601, -65.35303263337234],
    [-5.435455855934631, 4.645852612178535, 26.3124352495832],
  ];
  t = Math.min(1, Math.max(0, t));
  const o: [number, number, number] = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    let v = c[6][i];
    for (let k = 5; k >= 0; k--) v = c[k][i] + t * v;
    o[i] = Math.min(1, Math.max(0, v));
  }
  return o;
}

/** One uniform object shared by every fading material: 0 = previous probe, 1 = current. */
export type MixUniform = { value: number };

/**
 * Instanced cells (voxels or wafers) whose value and visibility blend between two probes:
 * attributes offset (vec3), v0/v1 (value 0..1), on0/on1 (shown or not). A cell that turns
 * off shrinks away; one that turns on grows in.
 */
export function voxelMaterial(mix: MixUniform, opts: { additive: boolean; opacity: number; lo: number; span: number }) {
  return new THREE.ShaderMaterial({
    uniforms: { mixT: mix, opacity: { value: opts.opacity }, lo: { value: opts.lo }, span: { value: opts.span } },
    vertexShader: /* glsl */ `
      attribute vec3 offset;
      attribute float v0; attribute float v1; attribute float on0; attribute float on1;
      uniform float mixT; uniform float opacity; uniform float lo; uniform float span;
      varying vec3 vColor; varying float vAlpha;
      ${VIRIDIS}
      void main() {
        float on = mix(on0, on1, mixT);
        vColor = viridis(lo + span * mix(v0, v1, mixT));
        vAlpha = opacity * on;
        vec3 p = position * max(on, 0.0) + offset;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
      }`,
    fragmentShader: /* glsl */ `
      varying vec3 vColor; varying float vAlpha;
      void main() {
        if (vAlpha < 0.01) discard;
        gl_FragColor = vec4(vColor, vAlpha);
      }`,
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide, // boxes: only the faces turned to the camera (a back face would double the glow)
    blending: opts.additive ? THREE.AdditiveBlending : THREE.NormalBlending,
  });
}

export interface Cells {
  mesh: THREE.Mesh;
  geometry: THREE.InstancedBufferGeometry;
  count: number;
  /** blend the current look into "previous", then show `v`/`on` as the new target */
  set(v: Float32Array, on: Float32Array | null, mixNow: number, fresh: boolean): void;
}

/** `base` drawn once per offset (local coordinates), coloured by the voxel material. */
export function makeCells(base: THREE.BufferGeometry, offsets: Float32Array, material: THREE.ShaderMaterial): Cells {
  const count = offsets.length / 3;
  const geometry = new THREE.InstancedBufferGeometry();
  geometry.index = base.index;
  geometry.setAttribute("position", base.getAttribute("position"));
  geometry.setAttribute("offset", new THREE.InstancedBufferAttribute(offsets, 3));
  const attr = (name: string, fill: number) => {
    const a = new THREE.InstancedBufferAttribute(new Float32Array(count).fill(fill), 1);
    a.setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute(name, a);
    return a;
  };
  const v0 = attr("v0", 0), v1 = attr("v1", 0), on0 = attr("on0", 0), on1 = attr("on1", 0);
  geometry.instanceCount = count;
  base.dispose(); // its buffers now belong to `geometry`
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  mesh.userData.noFit = true;
  return {
    mesh, geometry, count,
    set(v, on, m, fresh) {
      const a0 = v0.array as Float32Array, a1 = v1.array as Float32Array;
      const b0 = on0.array as Float32Array, b1 = on1.array as Float32Array;
      for (let i = 0; i < count; i++) {
        if (fresh) {
          a0[i] = v[i];
          b0[i] = 0;
        } else {
          a0[i] = a0[i] + (a1[i] - a0[i]) * m;
          b0[i] = b0[i] + (b1[i] - b0[i]) * m;
        }
        a1[i] = v[i];
        b1[i] = on ? on[i] : 1;
      }
      v0.needsUpdate = v1.needsUpdate = on0.needsUpdate = on1.needsUpdate = true;
    },
  };
}

function dataTexture(rows: number, cols: number, bytes?: Uint8Array): THREE.DataTexture {
  const t = new THREE.DataTexture(bytes ?? new Uint8Array(rows * cols), cols, rows, THREE.RedFormat, THREE.UnsignedByteType);
  t.magFilter = THREE.NearestFilter;
  t.minFilter = THREE.NearestFilter;
  t.unpackAlignment = 1;
  t.generateMipmaps = false;
  t.needsUpdate = true;
  return t;
}

export interface Heat {
  mesh: THREE.Mesh;
  set(bytes: Uint8Array, mixNow: number, fresh: boolean): void;
}

/** A flat rows x cols heat map (row 0 at the top) that crossfades between two probes. */
export function makeHeat(width: number, height: number, rows: number, cols: number, mix: MixUniform,
                         opts: { lo?: number; span?: number; opacity?: number } = {}): Heat {
  const prev = new Uint8Array(rows * cols);
  const cur = new Uint8Array(rows * cols);
  const t0 = dataTexture(rows, cols, prev);
  const t1 = dataTexture(rows, cols, cur);
  const material = new THREE.ShaderMaterial({
    uniforms: {
      tex0: { value: t0 }, tex1: { value: t1 }, mixT: mix,
      lo: { value: opts.lo ?? 0 }, span: { value: opts.span ?? 1 }, opacity: { value: opts.opacity ?? 1 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: /* glsl */ `
      uniform sampler2D tex0; uniform sampler2D tex1; uniform float mixT;
      uniform float lo; uniform float span; uniform float opacity;
      varying vec2 vUv;
      ${VIRIDIS}
      void main() {
        vec2 uv = vec2(vUv.x, 1.0 - vUv.y);
        float v = mix(texture2D(tex0, uv).r, texture2D(tex1, uv).r, mixT);
        gl_FragColor = vec4(viridis(lo + span * v), opacity);
      }`,
    side: THREE.DoubleSide,
    transparent: (opts.opacity ?? 1) < 1,
  });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, height), material);
  return {
    mesh,
    set(bytes, m, fresh) {
      for (let i = 0; i < cur.length; i++) {
        prev[i] = fresh ? bytes[i] : Math.round(prev[i] + (cur[i] - prev[i]) * m);
        cur[i] = bytes[i];
      }
      t0.needsUpdate = true;
      t1.needsUpdate = true;
    },
  };
}

/** A text label that always faces the camera (world-sized, like the v1 mockup's labels). */
export function textSprite(text: string, color: string, height = 0.3): THREE.Sprite {
  const c = document.createElement("canvas");
  const g = c.getContext("2d")!;
  const fs = 40;
  const font = `500 ${fs}px ${FONT}`;
  g.font = font;
  const w = Math.ceil(g.measureText(text).width) + 16;
  c.width = Math.max(4, w);
  c.height = fs + 16;
  g.font = font;
  g.fillStyle = color;
  g.textBaseline = "middle";
  g.fillText(text, 8, c.height / 2);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  const m = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, depthTest: false });
  const s = new THREE.Sprite(m);
  s.scale.set((height * c.width) / c.height, height, 1);
  s.renderOrder = 10;
  s.userData.noFit = true;
  return s;
}

/** Free every geometry, material and texture under `obj` (and detach it). */
export function disposeObject(obj: THREE.Object3D | null | undefined): void {
  if (!obj) return;
  obj.removeFromParent();
  obj.traverse((o) => {
    const any = o as THREE.Mesh;
    any.geometry?.dispose();
    const mats = Array.isArray(any.material) ? any.material : any.material ? [any.material] : [];
    for (const m of mats) {
      for (const v of Object.values(m as unknown as Record<string, unknown>)) {
        if (v instanceof THREE.Texture) v.dispose();
      }
      const u = (m as THREE.ShaderMaterial).uniforms;
      if (u) for (const x of Object.values(u)) if (x?.value instanceof THREE.Texture) x.value.dispose();
      m.dispose();
    }
  });
}
