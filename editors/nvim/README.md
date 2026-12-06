# wb for Neovim

Shapes inline and workbench edits from inside Neovim. Your `model.py` stays the source of truth:
the plugin sends the **buffer text** to the `wb` engine (`--stdin`, it never writes the file),
draws what comes back, and puts edits into the buffer as small, undoable changes. You save.

```
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)  [1, 28, 28] → [16, 28, 28]  160 params
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3)            [16, 14, 14] → [32, 12, 12]  4,640 params
    ...
        x = torch.flatten(x, 1)    # [1152]
        x = self.dropout(x)        → [1152]
        x = self.fc1(x)            # [10]
```

Needs Neovim 0.10+ and a working `wb` (see the repo README; torch CPU is enough). No Python
inside Neovim (no pynvim).

## Install

The engine first, once:

```sh
cd ~/pytorch-workbench
uv venv .venv && uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e .
```

### lazy.nvim

```lua
{
  dir = "~/pytorch-workbench/editors/nvim",
  ft = "python",
  opts = {
    cmd = { vim.fn.expand("~/pytorch-workbench/.venv/bin/wb") },
  },
}
```

(`opts` makes lazy.nvim call `require("wb").setup(opts)`.)

### Without a plugin manager

```lua
vim.opt.runtimepath:append(vim.fn.expand("~/pytorch-workbench/editors/nvim"))
require("wb").setup({ cmd = { vim.fn.expand("~/pytorch-workbench/.venv/bin/wb") } })
```

Run `:helptags ~/pytorch-workbench/editors/nvim/doc` once to get `:help wb`.

## What you get

- **Shapes at the end of `forward()` lines** (`→ [32, 12, 12]`, dim). Lines that already have a
  correct `# [..]` comment are left alone; a stale comment gets its shape in a warning colour.
- **At `__init__` layer lines**: in → out shape and parameter count.
- **Diagnostics** (namespace `wb`) for size mismatches and errors, at the line where the model
  fails and at the layer's definition, with the fix: `fc1.in_features is 100 but its input has
  1152  (:Wb set fc1.in_features 1152)`.
- Runs on `BufEnter`, `BufWritePost` and, debounced, while you type. It never blocks: each run is an
  async `wb inspect`, one at a time per buffer, and a result for text you've since changed is
  thrown away. Without a server each run imports torch (a few seconds); you'll see
  `wb: loading…` once. With `wb serve` running for the file it takes milliseconds (see below).
- Only Python buffers with an `nn.Module` subclass are touched.

## Commands

| command | does |
|---|---|
| `:Wb set conv2.out_channels 64` | set an argument (with the ripple: `fc1.in_features` follows) |
| `:Wb add BatchNorm2d --after conv1 [--name bn1] [--arg k=v]` | add a torch.nn layer |
| `:Wb remove dropout` | remove a layer and take its call out of `forward()` |
| `:Wb rename fc1 head` | rename `self.<layer>` everywhere in the class |
| `:Wb move dropout --after fc1` | move a layer to run right after another (init line and forward call), with the ripple |
| `:Wb layer` | float for the layer on the cursor line (its definition or a `forward` call). `<CR>`/`e` on an argument asks for a new value and runs `:Wb set`; `q` closes |
| `:Wb inspect` (or `:Wb`) | the `wb inspect` table in a scratch split (`q` closes) |
| `:Wb refresh` | run inspect now |
| `:Wb toggle` | automatic inspect on/off |
| `:Wb server` | which transport the buffer uses: `connected to http://127.0.0.1:8765 (live sync on)` or `using the CLI (...)` |
| `:Wb sync` | take the server's current code into the buffer, over unsaved changes (`u` brings them back) |

Tab completes subcommands, layer paths, `layer.parameter` (every constructor parameter, not just
the ones written), the current value, torch.nn types and `--after`/`--arg` names.

Edits are applied as **minimal line hunks** (`vim.diff`, bottom-up `nvim_buf_set_lines`) in a
single undo step: `u` reverts the whole edit, including the ripple and the refreshed shape
comments, and the cursor and marks elsewhere stay put. The changed lines flash for 1.5 s
and the notes come up as one one-line notification:

```
wb: conv2.out_channels: 32 → 64; ripple fc1.in_features: 32 * 6 * 6 → 64 * 6 * 6; 3 shape comments updated
```

If you type while an edit is running, the edit is not applied (run it again).

## With `wb serve` (the GUI's server)

When `wb serve -f model.py` is running, the plugin uses it instead of spawning the CLI:

- **Instant inspects.** Torch stays loaded in the server: on the test fixture an inspect takes
  ~7 ms (saved buffer) or ~30 ms (unsaved buffer) instead of ~2.2 s.
- **Live sync.** Edits made in the GUI, in another editor or by an undo in the workbench land in
  the open buffer as minimal hunks, in one undo step (`u` takes them back). The buffer stays
  unmodified and Neovim treats the file as freshly read, so no "file changed" prompt follows.
  If the buffer has **unsaved changes**, nothing is touched and you get
  `wb: file changed outside Neovim (GUI edit); :Wb sync to take it`.
- **Edits never write the file behind your back.** `:Wb set` and friends ask the server for a dry
  run on the buffer's text (saved or not) and apply the result as hunks. You save; the server
  sees the save through its file watcher.

How the plugin finds the server: `wb serve` writes `.wb/server.json` next to the model while it
listens (`{url, pid, token, file, started}`, user-only permissions) and removes it when it stops.
The plugin reads that file next to the buffer's file, checks the pid is alive and that
`GET /api/model` answers for the same file. A missing, stale or silent server means the CLI,
and the plugin falls back to the CLI as soon as the server stops answering.
`transport = "server"` uses only the server, `"cli"` never looks. Needs `curl`.

Under the hood (`lua/wb/transport_server.lua`, all async through `vim.system` + `curl`):

| request | server call |
|---|---|
| inspect, unmodified buffer | `GET /api/model` when the file matches the buffer and the editor has no model overrides |
| inspect with different text or model options | `POST /api/describe {code, class_name?, input_shape?}` |
| `:Wb set/add/remove/rename` | `POST /api/edit {op, ..., dry_run: true, code: <buffer>}` |
| live sync | `curl -N <url>/api/events` (Server-Sent Events), `model` messages |
| `:Wb sync` | `GET /api/model` |

The token goes in a header file in Neovim's private temp dir, not on curl's command line. The
event stream is stopped when the buffer is wiped and on `VimLeavePre`.
Configured `class` and `input` values apply to both descriptions and edits. The server accepts
`input_shape` in CLI syntax such as `"1,28,28"`.

## Configuration

```lua
require("wb").setup({
  cmd = { "wb" },        -- or "/path/to/python" (runs python -m wb.cli), or "/path/to/wb"
  auto = true,           -- inspect on BufEnter/BufWritePost/TextChanged
  debounce_ms = 300,
  filetypes = { "python" },
  input = nil,           -- e.g. "1,28,28": passed as --input
  class = nil,           -- model class if the file has several
  virtual_text = true,   -- shapes on forward() lines
  layer_hints = true,    -- shapes and params on __init__ lines
  diagnostics = true,
  flash_ms = 1500,
  notify_loading = true,
  arrow = "→",
  float = { border = "rounded" },
  transport = "auto",    -- "auto" (wb serve if running, else CLI) | "server" | "cli" | a table
})
```

Highlights (all `default` links, override freely): `WbShape` (Comment), `WbShapeStale`
(DiagnosticVirtualTextWarn), `WbLayer` (Comment), `WbFlash` (IncSearch), `WbFloatTitle`,
`WbFloatLabel`, `WbFloatDefault`.

Statusline: `require("wb").status()` gives `wb: loading…`, `wb: error` or
`wb: [10] 16,330 params`.

## Layout

| file | job |
|---|---|
| `lua/wb/init.lua` | setup, autocmds, `:Wb`, per-buffer state, `edit()`, `receive_model()`, live-sync policy (`on_remote_model()`, `sync()`) |
| `lua/wb/transport.lua` | **the only code that knows how to reach the engine**: picks the server or the CLI |
| `lua/wb/transport_server.lua` | `wb serve` discovery, HTTP via curl, the SSE event stream |
| `lua/wb/render.lua` | virtual text, layer hints, diagnostics |
| `lua/wb/apply.lua` | new code → minimal hunks, one undo step, flash |
| `lua/wb/layer.lua` | `:Wb layer` float |
| `lua/wb/complete.lua` | completion |

A custom transport implements the same function as the built-in ones:

```lua
-- req = { cmd = "inspect"|"set"|"add"|"remove"|"rename", args = {...}, code = "<buffer>",
--         file = "/abs/model.py", json = true, buf = <bufnr>, modified = <bool> }
-- cb({ ok = true, data = <same JSON as the CLI> }) or cb({ ok = false, error = "..." }), on the main loop
require("wb.transport").use({ run = function(req, cb) ... end })
```

Code pushed from elsewhere goes through `require("wb").on_remote_model({ file, code, version,
source })`, which applies it with `receive_model()` (the same minimal-hunk, one-undo-step path as
`:Wb set`) when the buffer has no unsaved changes.

## Tests

Headless, against the real engine:

```sh
editors/nvim/tests/run.sh                      # uses <repo>/.venv/bin/wb, else wb on PATH
WB_CMD=/path/to/wb editors/nvim/tests/run.sh
```

The server tests start a real `wb serve` on a temporary copy of `tests/fixtures/model.py`, so the
engine needs the server extras (`uv pip install --python .venv/bin/python -e ".[server]"`) and
`curl`. They print the inspect timings (CLI vs server).

### Windows

Use Neovim 0.10+ and `curl.exe` (included with current Windows 10 and 11 installations)
for the server transport and its tests. With the engine and its server extras installed in
`.venv`, run from the repository root in PowerShell:

```powershell
.\editors\nvim\tests\run.ps1
```

The runner looks for the official portable ZIP extracted under
`$env:LOCALAPPDATA\nvim-portable`, then for `nvim.exe` on PATH. Pass `-Nvim` for a
different executable and set `$env:WB_CMD` to override `.venv\Scripts\wb.exe`.
