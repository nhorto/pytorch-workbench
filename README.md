# pytorch-workbench (`wb`)

Your `model.py`, made visible. The `.py` file is the source of truth: the workbench reads it
(layers, shapes, line numbers) and makes small, exact edits to it. Any front end (3D stage,
layer list, Neovim, notebook) sits on top of this engine.

Status: **step 1 of the backend** (read and edit model code). No UI yet.

## Try it

```
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -e ".[dev]"

wb inspect -f tests/fixtures/model.py
wb set conv2.out_channels 64 -f tests/fixtures/model.py --dry-run
wb add BatchNorm2d --after conv1 --dry-run
wb remove dropout --dry-run
wb rename fc1 head --dry-run
```

`-f` defaults to `./model.py`. Add `--json` for machine-readable output.

## What an edit does

1. **The edit itself**, as a minimal change. Every other byte of the file is kept:
   comments, spacing, tabs, CRLF line endings, BOM.
2. **The ripple.** The model is run on PyTorch's `meta` device (shapes only, no math). Any layer
   whose input size no longer matches gets its size argument rewritten in the same style:
   `nn.Linear(32 * 6 * 6, 10)` becomes `nn.Linear(64 * 6 * 6, 10)`, and `conv2`'s `in_channels`
   follows `conv1`'s `out_channels`.
3. **Shape comments** in `forward()` like `# [32, 12, 12]` are refreshed.

If something can't be fixed automatically (e.g. the size is a variable), the file is still
edited and you get a warning saying where the model will fail.

## Layout

| file | job |
|---|---|
| `src/wb/source.py` | parse with LibCST: model class, layers, arguments, line numbers |
| `src/wb/trace.py` | run on the meta device: per-line and per-layer shapes, params, size mismatches |
| `src/wb/edits.py` | `set_arg`, `insert_layer`, `remove_layer`, `rename_layer` + ripple + comments |
| `src/wb/describe.py` | everything a front end needs to draw the model, as JSON |
| `src/wb/cli.py` | the `wb` command |

## Conventions the engine understands

- The model is an `nn.Module` subclass. With several in a file, the outermost one is used
  (or `--class`).
- Layers are `self.name = nn.Something(...)` in `__init__`, including inside `nn.Sequential(...)`
  and `nn.ModuleList([...])` (named `features.0`, `features.1`, ...).
- The input shape comes from `def forward(self, x):  # x: [1, 28, 28]`, a module-level
  `INPUT_SHAPE = (1, 28, 28)`, or `--input 1,28,28`. The batch dimension is not included.
- Running `inspect` or an edit executes the model file (like `python model.py` would, but with
  `__name__` not set to `"__main__"`). Only use it on code you trust.

## Tests

```
.venv\Scripts\python -m pytest -q
```

License: Apache-2.0.
