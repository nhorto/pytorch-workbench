/**
 * The `wb serve` JSON, typed from real responses (tests/fixtures/*.py through the server).
 * See README.md "Local server" and src/wb/describe.py, graph.py, probe.py, runs.py.
 */

export type Shape = number[];
/** "sha256:<hex>" of the file's bytes, BOM and line endings included. */
export type Version = string;

export interface InputSpec {
  name: string;
  shape: Shape;
  dtype: string;
}

export interface LayerArg {
  name: string;
  /** The argument's source text, e.g. "32 * 6 * 6". */
  code: string;
  keyword: boolean;
}

export interface SignatureParam {
  name: string;
  /** repr() of the default, or null for a required parameter. */
  default: string | null;
}

export interface Layer {
  path: string;
  type: string;
  qualname: string | null;
  known: boolean;
  container: boolean;
  code: string;
  line: number;
  end_line: number;
  args: LayerArg[];
  signature: SignatureParam[];
  /** forward() lines that call this layer. */
  calls: number[];
  in: Shape | null;
  out: Shape | null;
  params: number | null;
}

export interface ForwardLine {
  line: number;
  code: string;
  shape: Shape | Shape[] | null;
}

export interface Mismatch {
  path: string;
  param: string;
  written: number | string;
  needed: number | string;
  line: number | null;
  message: string;
}

export interface ModelError {
  line: number | null;
  message: string;
}

// ---------------------------------------------------------------- graph (format wb.graph/1)

export type GraphNodeKind = "input" | "module" | "function" | "method" | "param" | "const" | "output";

export interface GraphNode {
  id: string;
  kind: GraphNodeKind;
  name: string;
  module: string | null;
  type: string | null;
  line: number | null;
  shape: Shape | Shape[] | null;
  group: string | null;
  minor: boolean;
  params: number | null;
  rank: number;
  lane: number;
  mismatch?: { param: string; written: number | string; needed: number | string };
}

export interface GraphEdge {
  src: string;
  dst: string;
  src_port: number;
  dst_port: number;
  shape: Shape | null;
  kind: "data" | "skip";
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
  format: "wb.graph/1";
  class?: string;
  input_shape?: Shape;
  input_dtype?: string | null;
  inputs?: InputSpec[];
  nodes: GraphNode[];
  edges: GraphEdge[];
  groups: GraphGroup[];
  main?: string[];
  counts?: Record<string, number>;
  capped?: { shown: number; total: number; note: string } | null;
  error: ModelError | null;
  timings_ms?: Record<string, number>;
}

// ---------------------------------------------------------------- describe()

/**
 * describe() / `wb inspect --json`. When the file cannot be built at all, only `layers`,
 * `forward`, `mismatches` and `error` are present (all empty but the error).
 */
export interface ModelDescription {
  class?: string;
  class_line?: number;
  classes?: string[];
  input_shape?: Shape | null;
  inputs?: InputSpec[];
  output_shape?: Shape | Shape[] | null;
  total_params?: number | null;
  layers: Layer[];
  forward: ForwardLine[];
  mismatches: Mismatch[];
  skipped?: Array<{ line: number; end_line?: number; code?: string; [key: string]: unknown }>;
  error: ModelError | null;
  graph?: Graph;
  /** Absolute path of the model file. */
  file?: string;
  /** Only from POST /api/describe with text: true. */
  text?: string;
}

/** GET /api/model and the `hello` message's model. */
export interface ModelResponse extends ModelDescription {
  code: string;
  version: Version;
}

// ---------------------------------------------------------------- edits

export type NoteKind = "edit" | "ripple" | "shape" | "warning";

export interface EditNote {
  kind: NoteKind;
  text: string;
  line: number | null;
}

export interface TraceSummary {
  input_shape: Shape;
  inputs: InputSpec[];
  output_shape: Shape | null;
  line_shapes: Record<string, Shape | Shape[]>;
  modules: Record<string, { type: string; in: Shape | null; out: Shape | null; params: number | null }>;
  order: string[];
  fixes: unknown[];
  error: ModelError | null;
  total_params: number;
}

interface EditBase {
  base_version?: Version | null;
  dry_run?: boolean;
  /** Edit this text (an unsaved buffer) instead of the file; only with dry_run. */
  code?: string;
  input?: string | Shape | Record<string, unknown> | InputSpec[];
  class_name?: string;
}

export interface SetEdit extends EditBase {
  op: "set";
  path: string;
  param: string;
  /** A Python expression ("64", "(3, 3)", "'zeros'"); numbers and booleans are sent as is. */
  value: string | number | boolean;
}

export interface AddEdit extends EditBase {
  op: "add";
  after: string;
  type_name: string;
  args?: Record<string, string | number | boolean>;
  name?: string | null;
}

export interface RemoveEdit extends EditBase {
  op: "remove";
  path: string;
}

export interface RenameEdit extends EditBase {
  op: "rename";
  path: string;
  new_name: string;
}

export interface MoveEdit extends EditBase {
  op: "move";
  path: string;
  after: string;
}

export type EditRequest = SetEdit | AddEdit | RemoveEdit | RenameEdit | MoveEdit;
export type EditOp = EditRequest["op"];

export interface EditResult {
  changed: boolean;
  /** The code after the edit (the proposed code for a dry run). */
  code: string;
  /** 1-based lines of the new code that differ from the old. */
  changed_lines: number[];
  notes: EditNote[];
  trace: TraceSummary;
  /** The file's version after the edit (unchanged for a dry run). */
  version: Version;
  written: boolean;
}

export interface SaveResult {
  version: Version;
  written: boolean;
}

// ---------------------------------------------------------------- history

export type HistorySource = "gui" | "code" | "external" | "restore" | string;

export interface HistoryEntry {
  id: string;
  time: string;
  source: HistorySource;
  summary: string;
  before: Version;
  after: Version;
}

export interface HistoryMove {
  version: Version;
  entry: HistoryEntry;
}

// ---------------------------------------------------------------- runs

export type RunStatus = "running" | "finished" | "stopped" | "diverged" | "failed" | string;

export interface RunRow {
  name: string;
  status: RunStatus;
  step: number | null;
  epoch: number | null;
  best_val_acc: number | null;
  best_val_acc_step: number | null;
  final_val_acc: number | null;
  final_loss: number | null;
  started_at: string | null;
  ended_at: string | null;
  duration_s: number | null;
  parent: string | null;
  code_hash: string | null;
  source: string | null;
  config: Record<string, unknown> | null;
  error: string | null;
  stop_reason: string | null;
  changes?: string;
  compared_to?: string | null;
  layer_changes?: unknown;
}

export interface RunsResponse {
  runs_dir: string;
  runs: RunRow[];
}

/** One metrics.jsonl row: step, time, maybe epoch, and any logged values ("train/loss", "val/acc"). */
export interface MetricRow {
  step: number;
  time?: number;
  epoch?: number;
  [metric: string]: number | string | null | undefined;
}

export interface RunDetails {
  run: Record<string, unknown> & { name: string; status: RunStatus };
  metrics: MetricRow[];
}

export interface TrainResponse {
  run: string;
}

export interface StopResponse {
  run: string;
  stop_requested: boolean;
}

export interface RestoreRequest {
  step?: number | null;
  code: boolean;
  weights: boolean;
  base_version?: Version | null;
}

export interface RestoreResult {
  run: string;
  step: number | null;
  code: unknown;
  weights: unknown;
  version: Version | null;
}

// ---------------------------------------------------------------- probe (format wb.probe/1)

export interface TensorStats {
  mean: number;
  std: number;
  min: number;
  max: number;
  zero_frac: number;
  nan: number;
  inf: number;
  count: number;
}

export interface QuantizedData {
  dtype: "uint8";
  shape: Shape;
  /** Per stored channel: the value that 0 and 255 stand for. */
  min: number[];
  max: number[];
  b64: string;
}

export interface ProbeTensor {
  id: string;
  shape: Shape;
  dtype: string;
  stats: TensorStats;
  kind: "maps" | "vector" | "scalar" | string;
  channels_total?: number;
  channels_shown?: number[];
  data?: QuantizedData;
  dropped?: boolean;
  capped?: boolean;
  notes: string[];
}

export type ProbeStep =
  | { kind: "input"; values: Record<string, string> }
  | { kind: "module"; path: string; type: string; leaf: boolean; inputs: string[]; outputs: string[] }
  | { kind: "line"; line: number; code: string; values: Record<string, string> }
  | { kind: string; [key: string]: unknown };

export interface ProbeReport {
  format: "wb.probe/1";
  class: string;
  file: string;
  input_shape: Shape;
  output_shape: Shape | null;
  seed: number;
  caps: { max_channels: number; max_hw: number; max_vector: number };
  weights: Record<string, unknown>;
  input: Record<string, unknown>;
  inputs: Array<InputSpec & Record<string, unknown>>;
  steps: ProbeStep[];
  tensors: Record<string, ProbeTensor>;
  params: Array<{ path: string; type: string; params: Record<string, unknown> }>;
  output: unknown;
  prediction: unknown;
  capped: unknown;
  budget?: Record<string, unknown>;
  error: ModelError | null;
  timings_ms: Record<string, number>;
}

export interface ProbeQuery {
  digit?: number;
  sample?: string;
  weights?: string;
  max_channels?: number;
  input?: string;
  max_bytes?: number;
}

// ---------------------------------------------------------------- live messages (WS /api/live, SSE /api/events)

export interface HelloMessage {
  type: "hello";
  version: Version;
  model: ModelResponse;
}

export interface ModelMessage {
  type: "model";
  version: Version;
  model: ModelDescription;
  code: string;
  changed_lines: number[];
  /** Who made the change: "gui", "code", "external", "restore". */
  source: string;
}

export interface HistoryMessage {
  type: "history";
  entry: HistoryEntry;
}

export interface MetricsMessage {
  type: "metrics";
  run: string;
  rows: MetricRow[];
}

export interface RunMessage {
  type: "run";
  run: string;
  status: RunStatus;
}

export interface EditResultMessage extends EditResult {
  type: "edit_result";
}

export interface ErrorMessage {
  type: "error";
  status: number;
  error: string;
  version?: Version;
}

export type LiveMessage =
  | HelloMessage
  | ModelMessage
  | HistoryMessage
  | MetricsMessage
  | RunMessage
  | EditResultMessage
  | ErrorMessage;

/** The error body of a failed request: `{error, version?}`, or FastAPI's `{detail}` for a 422. */
export interface ErrorBody {
  error?: string;
  version?: Version;
  detail?: string | Array<{ loc: Array<string | number>; msg: string; type: string }>;
}
