/**
 * A typed client for every `wb serve` endpoint. Writes carry the session token in X-WB-Token;
 * a stale `base_version` comes back as an ApiError with status 409 and the file's `version`.
 */
import type {
  EditRequest, EditResult, ErrorBody, HistoryEntry, HistoryMove, ModelDescription, ModelResponse,
  ProbeQuery, ProbeReport, RestoreRequest, RestoreResult, RunDetails, RunsResponse, SaveResult,
  StopResponse, TrainResponse, Version,
} from "./types";

export const TOKEN_PLACEHOLDER = "__WB_TOKEN__";

/**
 * The session token `wb serve` (or the dev plugin) wrote into index.html's
 * `<meta name="wb-token">`. Null when there is none (`--no-token`, or no server found in dev).
 */
export function readToken(doc: Pick<Document, "querySelector"> | null =
  typeof document === "undefined" ? null : document): string | null {
  const content = doc?.querySelector<HTMLMetaElement>('meta[name="wb-token"]')?.content ?? "";
  return content && content !== TOKEN_PLACEHOLDER ? content : null;
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly body: ErrorBody | null = null,
  ) {
    super(message);
    this.name = "ApiError";
  }

  /** The file's current version, sent with a 409. */
  get version(): Version | undefined {
    return this.body?.version;
  }

  get isConflict(): boolean {
    return this.status === 409;
  }
}

export function errorMessage(body: ErrorBody | null, status: number): string {
  if (body?.error) return body.error;
  if (typeof body?.detail === "string") return body.detail;
  if (Array.isArray(body?.detail)) {
    return body.detail.map((d) => `${d.loc.filter((p) => p !== "body").join(".")}: ${d.msg}`).join("; ");
  }
  return status === 403 ? "the server refused the request: missing or wrong session token" : `HTTP ${status}`;
}

export interface ClientOptions {
  /** Origin and path prefix of the server, "" for the page's own origin. */
  base?: string;
  token?: string | null;
  fetch?: typeof fetch;
}

type Query = Record<string, string | number | boolean | null | undefined>;

export class WbClient {
  readonly base: string;
  token: string | null;
  private readonly fetchImpl: typeof fetch;

  constructor(options: ClientOptions = {}) {
    this.base = (options.base ?? "").replace(/\/$/, "");
    this.token = options.token ?? null;
    this.fetchImpl = options.fetch ?? ((...args) => fetch(...args));
  }

  url(path: string, query?: Query): string {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(query ?? {})) {
      if (value !== undefined && value !== null && value !== "") params.set(key, String(value));
    }
    const search = params.toString();
    return `${this.base}/api/${path}${search ? `?${search}` : ""}`;
  }

  async request<T>(method: "GET" | "POST", path: string, body?: unknown, query?: Query,
    signal?: AbortSignal): Promise<T> {
    const headers: Record<string, string> = {};
    if (this.token) headers["X-WB-Token"] = this.token;
    if (body !== undefined) headers["Content-Type"] = "application/json";
    let response: Response;
    try {
      response = await this.fetchImpl(this.url(path, query), {
        method,
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        cache: "no-store",
        signal,
      });
    } catch (error) {
      if (signal?.aborted) throw error; // the caller cancelled: an AbortError, not a network problem
      throw new ApiError(0, `cannot reach wb serve (${(error as Error).message})`);
    }
    let data: unknown = null;
    const text = await response.text();
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = { error: text.slice(0, 200) };
      }
    }
    if (!response.ok) {
      const errorBody = (data && typeof data === "object" ? data : null) as ErrorBody | null;
      throw new ApiError(response.status, errorMessage(errorBody, response.status), errorBody);
    }
    return data as T;
  }

  // ---- model and code

  /** GET /api/model: the description plus full `code`, `file` and `version`. */
  model(): Promise<ModelResponse> {
    return this.request("GET", "model");
  }

  /** POST /api/describe: the description of any code (an unsaved buffer). Never writes. */
  describe(code: string, options: { text?: boolean; input?: EditRequest["input"]; class_name?: string } = {}):
    Promise<ModelDescription> {
    return this.request("POST", "describe", { code, ...options });
  }

  /** POST /api/edit. A dry run returns the proposed code and keeps the current version. */
  edit(edit: EditRequest): Promise<EditResult> {
    return this.request("POST", "edit", edit);
  }

  /** POST /api/code: write the whole file, if it is still at `baseVersion`. */
  saveCode(code: string, baseVersion: Version): Promise<SaveResult> {
    return this.request("POST", "code", { code, base_version: baseVersion });
  }

  // ---- history

  history(): Promise<HistoryEntry[]> {
    return this.request("GET", "history");
  }

  undo(baseVersion?: Version | null): Promise<HistoryMove> {
    return this.request("POST", "undo", { base_version: baseVersion ?? null });
  }

  redo(baseVersion?: Version | null): Promise<HistoryMove> {
    return this.request("POST", "redo", { base_version: baseVersion ?? null });
  }

  revert(entryId: string, baseVersion?: Version | null): Promise<HistoryMove> {
    return this.request("POST", `revert/${encodeURIComponent(entryId)}`, { base_version: baseVersion ?? null });
  }

  // ---- runs and training

  runs(): Promise<RunsResponse> {
    return this.request("GET", "runs");
  }

  run(name: string): Promise<RunDetails> {
    return this.request("GET", `runs/${encodeURIComponent(name)}`);
  }

  /** The same data as `wb compare --json`. */
  compare(a: string, b: string): Promise<Record<string, unknown>> {
    return this.request("GET", `runs/${encodeURIComponent(a)}/compare/${encodeURIComponent(b)}`);
  }

  /** POST /api/train with trainer settings, e.g. {dataset: "fake", max_steps: 20}. */
  train(config: Record<string, unknown>): Promise<TrainResponse> {
    return this.request("POST", "train", config);
  }

  stop(name: string): Promise<StopResponse> {
    return this.request("POST", `runs/${encodeURIComponent(name)}/stop`, {});
  }

  restore(name: string, body: RestoreRequest): Promise<RestoreResult> {
    return this.request("POST", `runs/${encodeURIComponent(name)}/restore`, body);
  }

  // ---- probe

  /** GET /api/probe. Pass a signal to cancel a probe that a newer one replaces. */
  probe(query: ProbeQuery = {}, signal?: AbortSignal): Promise<ProbeReport> {
    return this.request("GET", "probe", undefined, query as Query, signal);
  }

  // ---- live

  /** ws(s)://…/api/live with the token as a query parameter (browsers cannot set WS headers). */
  liveUrl(origin: string = typeof location === "undefined" ? "http://127.0.0.1:8765" : location.href): string {
    const url = new URL(this.url("live", { token: this.token }), origin);
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    return url.toString();
  }

  /** The Server-Sent Events fallback (EventSource cannot set headers either). */
  eventsUrl(origin: string = typeof location === "undefined" ? "http://127.0.0.1:8765" : location.href): string {
    return new URL(this.url("events", { token: this.token }), origin).toString();
  }
}
