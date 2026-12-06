// The engine's JSON, as far as the stage reads it. Everything is optional-ish on purpose:
// the stage must draw something (or say why not) for any describe()/probe it is handed.

/** A shape without the batch dim; a node with several tensor outputs has a list of shapes. */
export type Shape = number[];

/** wb.graph/1 node (src/wb/graph.py). */
export interface GraphNode {
  id: string;
  kind: "input" | "module" | "function" | "method" | "param" | "const" | "output" | string;
  name: string;
  module: string | null;
  type: string | null;
  line: number | null;
  shape: Shape | Shape[] | null;
  group: string | null;
  rank: number;
  lane: number;
  minor?: boolean;
  params?: number | null;
}

export interface GraphEdge {
  src: string;
  dst: string;
  src_port: number;
  dst_port: number;
  shape: Shape | null;
  kind: "data" | "skip" | string;
}

export interface GraphGroup {
  id: string;
  module: string;
  type: string;
  parent: string | null;
  line: number | null;
  nodes: string[];
  repeat: number;
  expanded: boolean;
  members: string[];
}

export interface Graph {
  format?: string;
  class?: string;
  inputs?: { name: string; shape: Shape; dtype: string }[];
  nodes: GraphNode[];
  edges: GraphEdge[];
  groups: GraphGroup[];
  main: string[];
  error?: { line: number | null; message: string } | null;
  capped?: { shown: number; total: number; note: string } | null;
}

export interface DescribeLayer {
  path: string;
  type: string;
  args?: { name: string; code: string; keyword?: boolean }[];
  in?: Shape | null;
  out?: Shape | null;
  params?: number | null;
}

/** describe() / `wb inspect --json` / GET /api/model. */
export interface Describe {
  class?: string;
  input_shape?: Shape | null;
  inputs?: { name: string; shape: Shape; dtype: string }[];
  output_shape?: Shape | null;
  layers?: DescribeLayer[];
  error?: { line: number | null; message: string } | null;
  graph?: Graph | null;
}

/** probe.quantize(): uint8 with one min/max per entry of the first dim. */
export interface Quantized {
  dtype: "uint8";
  shape: number[];
  min: (number | null)[];
  max: (number | null)[];
  b64: string;
}

export interface ProbeTensor {
  id: string;
  shape: Shape;
  dtype: string;
  kind: "maps" | "rows" | "vector" | "scalar" | "other";
  stats?: { mean: number | null; std: number | null; min: number | null; max: number | null; zero_frac: number | null };
  data?: Quantized;
  channels_total?: number;
  channels_shown?: number[];
  value?: number | null;
  notes: string[];
  dropped?: boolean;
}

export type ProbeStep =
  | { kind: "input"; values: Record<string, string> }
  | { kind: "line"; line: number; code: string; values: Record<string, unknown>; calls?: number }
  | { kind: "module"; path: string; type: string; leaf: boolean; inputs: string[]; outputs: string[]; calls?: number };

export interface ProbeParamEntry {
  path: string;
  type: string;
  params: Record<string, { shape: Shape; kernels?: { kernel_size: number[] } }>;
}

/** wb.probe/1 (src/wb/probe.py); training snapshots are the same plus `step`. */
export interface Probe {
  format?: string;
  class?: string;
  step?: number;
  caps?: { max_channels: number; max_hw: number; max_vector: number };
  input?: Record<string, unknown> | null;
  inputs?: { name: string; shape: Shape; dtype: string; tensor?: string; source?: string }[];
  steps: ProbeStep[];
  tensors: Record<string, ProbeTensor>;
  params?: ProbeParamEntry[];
  output?: string | unknown[] | null;
  prediction?: { classes: number; top: { class: number; prob: number; logit: number }[] } | null;
  budget?: {
    max_bytes: number;
    used_bytes: number;
    over: boolean;
    applied: string[];
    shrunk: { cap: string; from: number; to: number }[];
    dropped: { tensor: string | null; where: string; why: string }[];
  };
  error?: { line: number | null; message: string } | null;
}
