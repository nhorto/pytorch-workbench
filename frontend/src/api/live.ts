/**
 * The live connection: WebSocket /api/live, reconnecting with backoff, falling back to the
 * one-way Server-Sent Events stream /api/events when WebSockets keep failing (a proxy that
 * does not pass them, for example). Every (re)connect starts with a `hello` carrying the
 * whole model, so a client that missed messages while away is back in sync at once.
 */
import type { LiveMessage } from "./types";

export type ConnectionState = "connecting" | "live" | "sse" | "reconnecting" | "offline";
export type Transport = "ws" | "sse";

export interface ConnectionInfo {
  state: ConnectionState;
  transport: Transport | null;
  /** Failed attempts since the last good connection. */
  attempt: number;
  /** Milliseconds until the next attempt, while reconnecting. */
  retryIn: number | null;
}

interface SocketLike {
  onopen: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  readyState: number;
  send(data: string): void;
  close(code?: number, reason?: string): void;
}

interface EventSourceLike {
  addEventListener(type: string, listener: (ev: { data?: unknown }) => void): void;
  close(): void;
}

export type WebSocketFactory = new (url: string) => SocketLike;
export type EventSourceFactory = new (url: string) => EventSourceLike;

export interface LiveOptions {
  wsUrl: () => string;
  sseUrl: () => string;
  onMessage: (message: LiveMessage) => void;
  onState?: (info: ConnectionInfo) => void;
  WebSocket?: WebSocketFactory | null;
  EventSource?: EventSourceFactory | null;
  /** First retry delay, doubled per failure up to maxDelay (ms). */
  initialDelay?: number;
  maxDelay?: number;
  /** WebSocket attempts in a row that end before a `hello` before trying SSE. */
  wsFailuresBeforeSse?: number;
}

/** Message types the server broadcasts; `edit_result` and `error` only answer WebSocket edits. */
const SSE_TYPES = ["hello", "model", "history", "metrics", "run", "edit_result"] as const;
const OPEN = 1;

export class LiveConnection {
  private readonly opts: Required<Omit<LiveOptions, "onState">> & Pick<LiveOptions, "onState">;
  private socket: SocketLike | null = null;
  private source: EventSourceLike | null = null;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private stopped = true;
  private attempt = 0;
  private wsFailures = 0;
  private info: ConnectionInfo = { state: "offline", transport: null, attempt: 0, retryIn: null };

  constructor(options: LiveOptions) {
    this.opts = {
      WebSocket: typeof WebSocket === "undefined" ? null : (WebSocket as unknown as WebSocketFactory),
      EventSource: typeof EventSource === "undefined" ? null : (EventSource as unknown as EventSourceFactory),
      initialDelay: 500,
      maxDelay: 10_000,
      wsFailuresBeforeSse: 2,
      ...options,
    };
  }

  get state(): ConnectionInfo {
    return this.info;
  }

  start(): void {
    if (!this.stopped) return;
    this.stopped = false;
    this.connect();
  }

  stop(): void {
    this.stopped = true;
    this.clearTimer();
    this.teardown();
    this.setState({ state: "offline", transport: null, attempt: 0, retryIn: null });
  }

  /** Reconnect now (e.g. the browser came back online), skipping the backoff wait. */
  reconnectNow(): void {
    if (this.stopped || this.info.state === "live" || this.info.state === "sse") return;
    this.clearTimer();
    this.teardown();
    this.connect();
  }

  /** Sends over the WebSocket; false when there is none open (SSE is one-way). */
  send(message: unknown): boolean {
    if (!this.socket || this.socket.readyState !== OPEN) return false;
    this.socket.send(JSON.stringify(message));
    return true;
  }

  private connect(): void {
    const useSse = !this.opts.WebSocket
      || (this.opts.EventSource != null && this.wsFailures >= this.opts.wsFailuresBeforeSse);
    if (useSse && this.opts.EventSource) this.openSse();
    else if (this.opts.WebSocket) this.openWs();
    else this.setState({ state: "offline", transport: null, attempt: this.attempt, retryIn: null });
  }

  private openWs(): void {
    const Ctor = this.opts.WebSocket!;
    this.setState({ state: this.attempt ? "reconnecting" : "connecting", transport: "ws", attempt: this.attempt, retryIn: null });
    let socket: SocketLike;
    try {
      socket = new Ctor(this.opts.wsUrl());
    } catch {
      this.wsFailures++;
      this.retry();
      return;
    }
    this.socket = socket;
    let greeted = false;
    let ended = false;
    socket.onmessage = (event) => {
      const message = parse(event.data);
      if (!message) return;
      if (message.type === "hello") {
        greeted = true;
        this.attempt = 0;
        this.wsFailures = 0;
        this.setState({ state: "live", transport: "ws", attempt: 0, retryIn: null });
      }
      this.opts.onMessage(message);
    };
    const end = () => {
      if (ended || this.socket !== socket) return;
      ended = true;
      this.socket = null;
      socket.onmessage = socket.onclose = socket.onerror = socket.onopen = null;
      try {
        socket.close();
      } catch {
        /* already closed */
      }
      if (!greeted) this.wsFailures++;
      if (!this.stopped) this.retry();
    };
    socket.onclose = end;
    socket.onerror = end;
  }

  private openSse(): void {
    const Ctor = this.opts.EventSource!;
    this.setState({ state: this.attempt ? "reconnecting" : "connecting", transport: "sse", attempt: this.attempt, retryIn: null });
    let source: EventSourceLike;
    try {
      source = new Ctor(this.opts.sseUrl());
    } catch {
      this.wsFailures = 0;
      this.retry();
      return;
    }
    this.source = source;
    let greeted = false;
    let ended = false;
    for (const type of SSE_TYPES) {
      source.addEventListener(type, (event) => {
        if (this.source !== source) return;
        const message = parse(event.data);
        if (!message) return;
        if (message.type === "hello") {
          greeted = true;
          this.attempt = 0;
          this.setState({ state: "sse", transport: "sse", attempt: 0, retryIn: null });
        }
        this.opts.onMessage(message);
      });
    }
    // "error" is both EventSource's own failure event and a possible message type.
    source.addEventListener("error", (event) => {
      if (this.source !== source || ended) return;
      const message = event.data !== undefined ? parse(event.data) : null;
      if (message) {
        this.opts.onMessage(message);
        return;
      }
      ended = true;
      this.source = null;
      source.close(); // retry on our own schedule, not EventSource's
      // Give the WebSocket one more chance first (the server may have restarted), then SSE again.
      this.wsFailures = greeted ? this.opts.wsFailuresBeforeSse - 1 : 0;
      if (!this.stopped) this.retry();
    });
  }

  private retry(): void {
    this.attempt++;
    const delay = Math.min(this.opts.maxDelay, this.opts.initialDelay * 2 ** (this.attempt - 1));
    this.setState({ state: "reconnecting", transport: null, attempt: this.attempt, retryIn: delay });
    this.clearTimer();
    this.timer = setTimeout(() => {
      this.timer = null;
      if (!this.stopped) this.connect();
    }, delay);
  }

  private teardown(): void {
    const socket = this.socket;
    this.socket = null;
    if (socket) {
      socket.onmessage = socket.onclose = socket.onerror = socket.onopen = null;
      try {
        socket.close();
      } catch {
        /* ignore */
      }
    }
    const source = this.source;
    this.source = null;
    source?.close();
  }

  private clearTimer(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
  }

  private setState(info: ConnectionInfo): void {
    this.info = info;
    this.opts.onState?.(info);
  }
}

function parse(data: unknown): LiveMessage | null {
  if (typeof data !== "string") return null;
  try {
    const value = JSON.parse(data);
    return value && typeof value === "object" && typeof value.type === "string" ? (value as LiveMessage) : null;
  } catch {
    return null;
  }
}
