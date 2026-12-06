/**
 * When to probe: a real CPU forward pass per request, so requests are debounced (the file
 * often changes several times in a row: an edit, then its shape comments) and a newer request
 * cancels the one in flight, whose answer would be for code that no longer exists.
 */
import { loadProbe, type Deps } from "./actions";

export const PROBE_DELAY = 400;

export class ProbeScheduler {
  private timer: ReturnType<typeof setTimeout> | null = null;
  private controller: AbortController | null = null;

  constructor(private readonly deps: Deps, private readonly delay = PROBE_DELAY) {}

  /** Probe after `delay` ms of quiet, with the store's current query. */
  request(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = setTimeout(() => {
      this.timer = null;
      void this.run();
    }, this.delay);
  }

  /** Probe now, cancelling any probe still in flight. */
  async run(): Promise<void> {
    this.controller?.abort();
    const controller = new AbortController();
    this.controller = controller;
    try {
      await loadProbe(this.deps, this.deps.getState().probe.query, controller.signal);
    } finally {
      if (this.controller === controller) this.controller = null;
    }
  }

  dispose(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    if (this.controller) {
      this.controller.abort();
      this.controller = null;
      this.deps.dispatch({ type: "probe", probe: { loading: false } });
    }
  }
}
