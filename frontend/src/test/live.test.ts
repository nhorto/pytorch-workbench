import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LiveConnection, type ConnectionInfo } from "../api/live";
import type { LiveMessage } from "../api/types";
import { modelResponse, V1 } from "./fixtures";

class FakeSocket {
  static all: FakeSocket[] = [];
  onopen: ((ev: unknown) => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;
  onclose: ((ev: unknown) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  readyState = 0;
  sent: string[] = [];
  closed = false;
  constructor(readonly url: string) {
    FakeSocket.all.push(this);
  }
  send(data: string) {
    this.sent.push(data);
  }
  close() {
    this.closed = true;
    this.readyState = 3;
  }
  // test helpers
  open() {
    this.readyState = 1;
    this.onopen?.({});
  }
  receive(message: object) {
    this.onmessage?.({ data: JSON.stringify(message) });
  }
  drop() {
    this.readyState = 3;
    this.onclose?.({});
  }
}

class FakeEventSource {
  static all: FakeEventSource[] = [];
  listeners = new Map<string, Array<(ev: { data?: unknown }) => void>>();
  closed = false;
  constructor(readonly url: string) {
    FakeEventSource.all.push(this);
  }
  addEventListener(type: string, fn: (ev: { data?: unknown }) => void) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn]);
  }
  close() {
    this.closed = true;
  }
  emit(type: string, data?: object) {
    for (const fn of this.listeners.get(type) ?? []) fn(data === undefined ? {} : { data: JSON.stringify(data) });
  }
}

const hello = { type: "hello", version: V1, model: modelResponse() };

function connect(extra: Partial<ConstructorParameters<typeof LiveConnection>[0]> = {}) {
  const messages: LiveMessage[] = [];
  const states: ConnectionInfo[] = [];
  const live = new LiveConnection({
    wsUrl: () => "ws://h/api/live?token=t",
    sseUrl: () => "http://h/api/events?token=t",
    onMessage: (m) => messages.push(m),
    onState: (s) => states.push(s),
    WebSocket: FakeSocket,
    EventSource: FakeEventSource,
    ...extra,
  });
  live.start();
  return { live, messages, states, last: () => states.at(-1)! };
}

beforeEach(() => {
  vi.useFakeTimers();
  FakeSocket.all = [];
  FakeEventSource.all = [];
});
afterEach(() => vi.useRealTimers());

describe("LiveConnection", () => {
  it("connects over WebSocket and passes messages on", () => {
    const { live, messages, last } = connect();
    expect(last().state).toBe("connecting");
    const socket = FakeSocket.all[0]!;
    expect(socket.url).toBe("ws://h/api/live?token=t");
    socket.open();
    socket.receive(hello);
    expect(last()).toMatchObject({ state: "live", transport: "ws" });
    socket.receive({ type: "history", entry: { id: "x" } });
    socket.onmessage?.({ data: "not json" });
    expect(messages.map((m) => m.type)).toEqual(["hello", "history"]);
    expect(live.send({ type: "edit" })).toBe(true);
    expect(socket.sent).toEqual(['{"type":"edit"}']);
    live.stop();
    expect(socket.closed).toBe(true);
    expect(last().state).toBe("offline");
  });

  it("reconnects with a growing backoff and resets after a hello", () => {
    const { last } = connect({ initialDelay: 100, maxDelay: 1000, wsFailuresBeforeSse: 99 });
    FakeSocket.all[0]!.open();
    FakeSocket.all[0]!.receive(hello);
    FakeSocket.all[0]!.drop();
    expect(last()).toMatchObject({ state: "reconnecting", attempt: 1, retryIn: 100 });
    vi.advanceTimersByTime(99);
    expect(FakeSocket.all).toHaveLength(1);
    vi.advanceTimersByTime(1);
    expect(FakeSocket.all).toHaveLength(2);
    FakeSocket.all[1]!.drop();
    expect(last().retryIn).toBe(200);
    vi.advanceTimersByTime(200);
    FakeSocket.all[2]!.drop();
    expect(last().retryIn).toBe(400);
    vi.advanceTimersByTime(400);
    for (let i = 0; i < 5; i++) {
      FakeSocket.all.at(-1)!.drop();
      vi.advanceTimersByTime(1000);
    }
    FakeSocket.all.at(-1)!.drop();
    expect(last().retryIn).toBe(1000); // capped
    vi.advanceTimersByTime(1000);
    const socket = FakeSocket.all.at(-1)!;
    socket.open();
    socket.receive(hello);
    expect(last()).toMatchObject({ state: "live", attempt: 0 });
    socket.drop();
    expect(last().retryIn).toBe(100);
  });

  it("falls back to Server-Sent Events when the WebSocket keeps failing", () => {
    const { messages, last } = connect({ initialDelay: 10, wsFailuresBeforeSse: 2 });
    FakeSocket.all[0]!.onerror?.({});
    vi.advanceTimersByTime(10);
    FakeSocket.all[1]!.drop();
    vi.advanceTimersByTime(20);
    expect(FakeSocket.all).toHaveLength(2);
    const source = FakeEventSource.all[0]!;
    expect(source.url).toBe("http://h/api/events?token=t");
    source.emit("hello", hello);
    expect(last()).toMatchObject({ state: "sse", transport: "sse" });
    source.emit("model", { type: "model", version: V1 });
    source.emit("run", { type: "run", run: "calm-otter", status: "running" });
    expect(messages.map((m) => m.type)).toEqual(["hello", "model", "run"]);

    // The stream drops: one more WebSocket try first (the server may be back), then SSE again.
    source.emit("error");
    expect(source.closed).toBe(true);
    expect(last().state).toBe("reconnecting");
    vi.advanceTimersByTime(10);
    expect(FakeSocket.all).toHaveLength(3);
    FakeSocket.all[2]!.drop();
    vi.advanceTimersByTime(20);
    expect(FakeEventSource.all).toHaveLength(2);
  });

  it("uses SSE straight away without WebSocket support", () => {
    const { last } = connect({ WebSocket: null });
    expect(FakeSocket.all).toHaveLength(0);
    FakeEventSource.all[0]!.emit("hello", hello);
    expect(last().state).toBe("sse");
  });

  it("reconnectNow skips the wait", () => {
    const { live } = connect({ initialDelay: 5000, wsFailuresBeforeSse: 99 });
    FakeSocket.all[0]!.drop();
    expect(FakeSocket.all).toHaveLength(1);
    live.reconnectNow();
    expect(FakeSocket.all).toHaveLength(2);
    vi.advanceTimersByTime(5000);
    expect(FakeSocket.all).toHaveLength(2); // the old timer was cleared
  });
});
