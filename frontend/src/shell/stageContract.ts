/**
 * The contract between the shell and the 3D feature-map stage. The stage lives in
 * src/stage/index.ts (built separately) and exports `createStage` with exactly this shape.
 */
export interface StageOptions {
  /** The user picked a layer in 3D (null: clicked the void). */
  onSelect?(path: string | null): void;
}

export interface Stage {
  /** describe()'s JSON (layers, forward, graph, ...): see src/api/types.ts ModelDescription. */
  setModel(desc: any): void;
  /** GET /api/probe's report (wb.probe/1), or null while there is none. */
  setProbe(probe: any | null): void;
  /** Highlight a layer by path (null clears). Must not call onSelect back. */
  select(path: string | null): void;
  /** The container changed size. */
  resize(): void;
  dispose(): void;
}

export interface StageModule {
  createStage(container: HTMLElement, opts?: StageOptions): Stage;
}
