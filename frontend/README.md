# wb front end

The web front end for `wb serve`: a typed API client, a live connection, a store, a CodeMirror
code editor, and a layer list and inspector that drive the typed edits. `App.tsx` is a plain
shell to show these pieces working. It is scaffolding, not the final layout. The layout
concepts (Stage, Chain, Engine, Notebook, Graph) can each be built from the same parts.

![The foundation shell](docs/foundation.png)

## Build

```sh
cd frontend
npm ci
npm run build        # type-checks, then writes ../src/wb/web/
wb serve -f path/to/model.py --open
```

`npm run build` writes to `src/wb/web/`. That folder is git-ignored and is included in the Python
package as package data. When `src/wb/web/index.html` exists, `wb serve` serves the app at `/`.
Without a build, `/` serves the built-in debug page instead. The debug page is always available
at `/debug`. `--static DIR` still serves any other front-end folder.

## Develop

```sh
wb serve -f path/to/model.py                     # terminal 1: the API (any port)
cd frontend && WB_MODEL=path/to/model.py npm run dev   # terminal 2: Vite with hot reload
```

On Windows PowerShell, set the model path first with `$env:WB_MODEL="path\to\model.py"`, then run
`npm run dev`. Without `WB_MODEL`, the dev server uses `model.py` in the folder where you ran npm.

**How the token works.** Every write, the WebSocket and the event stream need the session token
that `wb serve` creates at startup. In a build, the server replaces `__WB_TOKEN__` in
`index.html` (`<meta name="wb-token" content="__WB_TOKEN__">`) with the token, HTML-escaped, or
with an empty string under `--no-token`. In dev, the small plugin in `wb-dev.ts` does the same
job. It reads `.wb/server.json` beside the model, the discovery file that `wb serve` writes,
which holds `{url, token, ...}`. It also proxies `/api` (including the WebSocket) to that `url`.

- The file is read again on every page load, so after restarting `wb serve` you only need to
  reload the page.
- `WB_URL` and `WB_TOKEN` override the discovered values.
- The app reads the token with `readToken()` in `src/api/client.ts`. If the placeholder was never
  replaced, it treats that as "no token".

```sh
npm test             # Vitest: diff/merge, store, conflict handling, reconnect, decorations
npm run typecheck
```

## Structure

| path | what |
|---|---|
| `src/api/types.ts` | Types for every response and live message, written from real server JSON |
| `src/api/client.ts` | `WbClient`: one method per endpoint, the token header, `ApiError` (409 carries the file's `version`), live/SSE URLs |
| `src/api/live.ts` | `LiveConnection`: WebSocket `/api/live`, reconnects with backoff, falls back to SSE `/api/events` |
| `src/api/store.ts` | Pure reducer and a tiny store: model, code, version, history, runs, metrics, selection, probe, connection; `undoState()` |
| `src/api/actions.ts` | Workflows: preview/apply edits, save text, undo/redo/revert, probe, each with its 409 handling |
| `src/api/diff.ts` | Line diff (Myers), minimal text changes, three-way merge, diff rows for previews |
| `src/api/react.tsx` | `<WbProvider>`, `useWb(selector)`, `useDeps()`, `useLive()` |
| `src/editor/` | `CodeEditor` (CodeMirror 6, Python, Vim toggle), theme, shape-hint/error/selection decorations |
| `src/model/` | `LayerList`, `Inspector`, `EditPreview` (dry run: notes, ripple, diff), `HistoryPanel`, `useEditFlow` |
| `src/shell/` | `Header`, `StageSlot` and the stage contract |
| `src/stage/` | The 3D feature-map stage. It is built separately, not in this package. `compat.ts` refuses a probe made from a different model (another class, other layers or shapes) |
| `src/train/` | The Train tab: settings and Start/Stop (`POST /api/train`, read-only while a run is live), the run dashboard (status, step/total, ETA, health, uPlot loss and accuracy charts from stored and live metrics), and the Model/Train/Runs tabs |
| `src/runs/` | The Runs tab: the run list, compare two runs (settings, layer-level code changes, diff, metric overlay), restore a checkpoint's code and/or weights, and the snapshot scrubber that plays a run's saved feature maps on its own stage |
| `src/styles/tokens.css` | The shared palette and fonts as CSS variables |

### Versions and conflicts

The file's version is the SHA-256 of its bytes. Every write sends the version it was based on.
A stale write gets a 409, and each workflow handles it in its own way:

- **Typed edits.** The edit is previewed again on the new file. If it has the same effect (the
  same edit and ripple notes), it is applied there. Otherwise the user sees the new preview.
- **Editor saves.** The unsaved text is rebased onto the new file with a three-way line merge,
  then saved. If the changes overlap, nothing is written, the user's text is kept, and a banner
  offers "Keep mine and save" or "Take the file's version".
- **Undo, redo and revert.** If the 409 carries our own version, there was nothing to do. Any
  other version means the file changed first, so the store is refreshed and the user decides
  again.

### The code editor

- **Saving is explicit.** Use Ctrl/Cmd+S, or `:w` in Vim mode.
  - There is deliberately no autosave on a debounce. Every save writes the real `model.py` that
    Neovim, the trainer and other clients watch, and adds an undo entry.
  - An autosave would push half-typed, unparsable code to all of them, and would fill the
    history with "Saved model code" rows.
- **Shape hints keep up while you type.** The unsaved buffer is described with
  `POST /api/describe`, which never writes the file.
- **Outside changes keep your place.** A change from a GUI edit, Neovim or another client is
  applied as a minimal diff: a line diff, trimmed to the characters that changed.
  - The cursor, selection, scroll position and local undo stack all stay where they were.
  - The changed lines flash briefly.
  - If you have unsaved edits, the outside change is merged into them.
- **Vim mode** uses `@replit/codemirror-vim`. Turn it on with the toggle; the setting is
  remembered in `localStorage`.

## The stage interface

The 3D stage is a separate module at `src/stage/index.ts`. It must export:

```ts
createStage(container: HTMLElement, opts?: {onSelect?(path: string|null): void}): {
  setModel(desc: any): void;      // describe() JSON: layers, forward, graph (wb.graph/1), ...
  setProbe(probe: any|null): void; // GET /api/probe report (wb.probe/1), or null
  select(path: string|null): void; // highlight a layer; must not call onSelect back
  resize(): void;                  // the container changed size
  dispose(): void;
}
```

`src/shell/StageSlot.tsx` loads the stage with `import.meta.glob("../stage/index.ts")`. Vite
resolves that call at build time, so the app builds whether or not the file exists. Without it,
the slot shows a placeholder with the model's layer pipeline.

When the stage is present, `StageSlot` does the following:

1. Mounts it once.
2. Calls `resize()` from a `ResizeObserver`.
3. Passes every new description to `setModel`.
4. Runs `GET /api/probe?digit=7` 400 ms after the file settles on a new version, and passes the
   report to `setProbe`.
5. Wires selection both ways. `onSelect` sets the store's selection, which the layer list,
   inspector and editor follow. A selection made anywhere else reaches the stage through
   `select()`.

The TypeScript types are in `src/shell/stageContract.ts`.
