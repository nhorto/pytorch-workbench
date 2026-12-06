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
  thrown away. The first run imports torch (a few seconds); you'll see `wb: loading…` once.
- Only Python buffers with an `nn.Module` subclass are touched.

## Commands

| command | does |
|---|---|
| `:Wb set conv2.out_channels 64` | set an argument (with the ripple: `fc1.in_features` follows) |
| `:Wb add BatchNorm2d --after conv1 [--name bn1] [--arg k=v]` | add a torch.nn layer |
| `:Wb remove dropout` | remove a layer and take its call out of `forward()` |
| `:Wb rename fc1 head` | rename `self.<layer>` everywhere in the class |
| `:Wb layer` | float for the layer on the cursor line (its definition or a `forward` call). `<CR>`/`e` on an argument asks for a new value and runs `:Wb set`; `q` closes |
| `:Wb inspect` (or `:Wb`) | the `wb inspect` table in a scratch split (`q` closes) |
| `:Wb refresh` | run inspect now |
| `:Wb toggle` | automatic inspect on/off |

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
  transport = nil,       -- see "Server" below
})
```

Highlights (all `default` links, override freely): `WbShape` (Comment), `WbShapeStale`
(DiagnosticVirtualTextWarn), `WbLayer` (Comment), `WbFlash` (IncSearch), `WbFloatTitle`,
`WbFloatLabel`, `WbFloatDefault`.

Statusline: `require("wb").status()` gives `wb: loading…`, `wb: error` or
`wb: [10] 16,330 params`.

## Layout, and the server seam

| file | job |
|---|---|
| `lua/wb/init.lua` | setup, autocmds, `:Wb`, per-buffer state, `edit()`, `receive_model()` |
| `lua/wb/transport.lua` | **the only code that knows how to reach the engine** |
| `lua/wb/render.lua` | virtual text, layer hints, diagnostics |
| `lua/wb/apply.lua` | new code → minimal hunks, one undo step, flash |
| `lua/wb/layer.lua` | `:Wb layer` float |
| `lua/wb/complete.lua` | completion |

Today the transport spawns `wb <cmd> --stdin -f <file> --json` per request, which pays torch's
import every time. The workbench server (step 4) keeps one process alive. To switch, a server
transport only has to implement the same function:

```lua
-- req = { cmd = "inspect"|"set"|"add"|"remove"|"rename", args = {...}, code = "<buffer>", file = "/abs/model.py", json = true }
-- cb({ ok = true, data = <same JSON as the CLI> }) or cb({ ok = false, error = "..." }), on the main loop
require("wb.transport").use({ run = function(req, cb) ... end })
```

Edits made elsewhere (the 3D stage, the layer list) arrive from the server as
`{"type":"model", code, version}`. Hand them to

```lua
require("wb").receive_model({ file = path, code = msg.code, version = msg.version })
```

which finds the open buffer for `file` and applies the code through the same minimal-hunk,
one-undo-step path as `:Wb set` (and flashes the lines). It returns nil when the file isn't open.
The WebSocket client itself is not written yet.

## Tests

Headless, against the real engine:

```sh
editors/nvim/tests/run.sh                      # uses <repo>/.venv/bin/wb, else wb on PATH
WB_CMD=/path/to/wb editors/nvim/tests/run.sh
```
