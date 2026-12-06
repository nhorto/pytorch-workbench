# pytorch-workbench (`wb`)

> **Status: early, engine only.** The engine, command line, local server and Neovim plugin work
> and are tested on Windows, Linux and Windows on ARM. The web front end (`frontend/`) has its
> foundation: the code editor, layer list and typed edits. The 3D feature-map view and the
> training dashboard are not built yet. Expect breaking changes.

Your `model.py`, made visible. The `.py` file is the source of truth: the workbench reads it
(layers, shapes, line numbers) and makes small, exact edits to it. Any front end (3D stage,
layer list, Neovim, notebook) sits on top of this engine.

The local server exposes the engine over JSON, a WebSocket and Server-Sent Events. A built-in
debug page exercises the API, and the Neovim plugin (`editors/nvim`) uses it when it is running.

## Try it

Python 3.10+ and PyTorch (the CPU build is enough).

```sh
git clone https://github.com/nhorto/pytorch-workbench
cd pytorch-workbench
python -m venv .venv

# Windows
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -e ".[dev,probe,server]"

# macOS / Linux
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[dev,probe,server]"
```

Then, with the virtual environment active:

```
wb inspect -f tests/fixtures/model.py
wb set conv2.out_channels 64 -f tests/fixtures/model.py --dry-run
wb add BatchNorm2d --after conv1 --dry-run
wb remove dropout --dry-run
wb rename fc1 head --dry-run
wb move dropout --after fc1 --dry-run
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

## Probe: what each layer sees

```
wb probe -f tests/fixtures/model.py                  # random weights (seed 0), synthetic digit 7
wb probe --weights run.safetensors --digit 3
wb probe --image photo.png --html probe.html          # self-contained page of feature maps
wb probe --sample mnist:123                           # a real dataset example
wb probe --json                                       # everything, for front ends
wb probe --max-bytes 500k                             # a tighter size budget (default 2M)
```

A real CPU forward pass on one input, recording every layer's input/output and every
`forward()` line's value. Big tensors are capped (16 evenly spaced channels, maps ≤ 64 px,
vectors ≤ 4096 values, all adjustable) and each kept map is stored as uint8 with its own
min/max, so the whole probe of the example model is ~60 KB of JSON. Every tensor also gets
health stats over all its values (mean, std, min, max, fraction zero, NaN/inf). Needs
`pip install -e ".[probe]"` (numpy, pillow, safetensors).

**Input.** By default a synthetic hand-drawn digit 7 (`--digit` picks another), or `--image`
(.png/.jpg resized to fit, or a model-ready .npy), or `--sample NAME[:SPLIT]:INDEX` for a real
example from the trainer's datasets: `mnist`, `fashion-mnist` (both downloaded once, like
`wb train`) or `fake` (seeded, offline). The split is `train`, `val` or `test` (default), so
`mnist:123` is test image 123. With several `forward()` inputs it goes to the first float one,
loaded in that input's shape. The sample is normalized as in training, and the report's
`input` block says where it came from: `source: "sample"` plus `dataset`, `split`, `index`,
`label` and `class_name` (training snapshots record their fixed validation image the same way).

**Size budget.** Caps are per tensor, so a deep model (a ResNet-50, a 12-layer transformer)
can still add up to many megabytes. The whole report also has a budget, `--max-bytes`
(default 2 MB of compact JSON; `0` turns it off). A report under it is unchanged, byte for
byte. Over it, the probe takes these steps in order, stopping as soon as it fits:

1. at most 8 channels per tensor (and per conv kernel);
2. maps ≤ 32 px, vectors ≤ 1024 values;
3. values seen only on `forward()` lines (not a layer's output) become stats-only;
4. at most 4 channels, maps ≤ 16 px, vectors ≤ 256 values;
5. conv kernels dropped;
6. values for every 2nd layer output only, then every 4th, 8th, …, then none;
7. the probe input's and the output's values dropped too.

Every tensor always keeps its shape and health stats, and the same model, input and budget
always give the same report. Shrinking re-pools the stored maps, so there is no second forward
pass. A 60-layer test CNN (16 channels at 32×32) goes from 2.96 MB to 1.50 MB at the default
budget (step 1 is enough). The report then has a `budget` block that a front end can turn into
"maps hidden to save space". At `--max-bytes 1M` the same model gives:

```json
"budget": {"max_bytes": 1000000, "used_bytes": 826645, "over": false,
           "applied": ["at most 8 channels per tensor", "forward-line values: stats only"],
           "shrunk": [{"cap": "max_channels", "from": 16, "to": 8}],
           "dropped": [{"tensor": "t2", "where": "line 71: x = F.relu(self.c0(x))", "why": "line value"}, ...]}
```

A step that would change nothing (here maps ≤ 32 px, as the maps are already 32 px) is skipped.

`caps`, each tensor's `notes` and `capped` describe what is left. A dropped tensor has
`"dropped": true` and no `data` or `channels_shown`; `decode()` returns `None` for it. `over` is
true only when even stats alone don't fit. Training snapshots use the same budget, set per run
with `probe_max_bytes` (`wb train --probe-max-bytes`, default 1 MB, since a run saves one per
checkpoint), and the run report says when maps were shrunk or hidden.

## Layout

| file | job |
|---|---|
| `src/wb/source.py` | parse with LibCST: model class, layers, arguments, line numbers, declared inputs |
| `src/wb/inputs.py` | the input spec (`--input` syntax, overrides by name), no torch needed |
| `src/wb/trace.py` | run on the meta device: per-line and per-layer shapes, params, size mismatches |
| `src/wb/edits.py` | `set_arg`, `insert_layer`, `remove_layer`, `rename_layer` + ripple + comments |
| `src/wb/describe.py` | everything a front end needs to draw the model, as JSON |
| `src/wb/graph.py` | the dataflow graph (`describe()["graph"]`): nodes, edges, skip connections, groups, layout hints |
| `src/wb/probe.py` | real forward pass on a probe input: capped, quantized activations + kernels |
| `src/wb/probe_html.py`, `probe_cli.py` | the static HTML check page and the `wb probe` command |
| `src/wb/data.py`, `train.py` | datasets (MNIST, Fashion-MNIST, offline fake data) and the trainer |
| `src/wb/runs.py`, `runs_cli.py`, `codediff.py` | run history: folders, index, compare, restore, `wb.init/log/finish` |
| `src/wb/report.py` | the standalone HTML run report (`wb report`) |
| `src/wb/server.py`, `history.py`, `discovery.py` | the local server, undo/redo history, `.wb/server.json` |
| `src/wb/cli.py` | the `wb` command |
| `editors/nvim/` | the Neovim plugin (`:Wb`), see its README |
| `frontend/` | the web front end (Vite + React + TypeScript): API client, store, code editor, layer list; builds into `src/wb/web/` |

## Conventions the engine understands

- The model is an `nn.Module` subclass. With several in a file, the outermost one is used
  (or `--class`).
- Layers are `self.name = nn.Something(...)` in `__init__`, including inside `nn.Sequential(...)`
  and `nn.ModuleList([...])` (named `features.0`, `features.1`, ...).
- The input shape comes from `def forward(self, x):  # x: [1, 28, 28]`, a module-level
  `INPUT_SHAPE = (1, 28, 28)`, or `--input 1,28,28`. The batch dimension is not included.
- Inputs that aren't float (token ids for `nn.Embedding`) name their dtype after the shape,
  `# x: [16] long`, or with a module-level `INPUT_DTYPE = "long"`.
- A `forward()` with several inputs gives each one by name, in the same comment
  (`def forward(self, x, mask):  # x: [16] long, mask: [16] bool`; for a signature over several
  lines, a comment after each argument works too) or with dicts:
  `INPUT_SHAPE = {"img": (3, 32, 32), "meta": (10,)}`, `INPUT_DTYPE = {"x": "long"}`. A plain
  tuple or string is the first input's. Every required argument needs a shape; an argument
  with a default (`mask=None`) is only passed when it has one, otherwise it keeps its default.
- `--input` takes `[NAME=]SHAPE[:DTYPE]` and can be repeated: `--input img=3,32,32 --input meta=10`,
  `--input x=16:long`, or in one string `--input "x=16:long mask=16:bool"`. Without a name it is
  the first input (`--input 1,28,28`, as before). It wins over the file, input by input.
- The trace, graph (one input node per argument), probe and edits all use every input. The probe
  feeds token ids below the smallest `nn.Embedding` size, a bool mask that is True over the first
  3/4 of the last dimension, and the digit, `--image` or `--sample` (in that input's shape) to the
  first float input. The size budget covers every input; each one keeps its values until the
  very last budget step. `describe()` /
  `wb inspect --json` list them as `"inputs": [{name, shape, dtype}]`; `input_shape` stays the
  first input's. `wb train` still trains single-input models only and says so for the others.
- Only **definitions** in the model file are run: imports, classes, functions, plain constants
  and any assignment the model uses. Other top-level code (a training loop, plots, `model = Net()`,
  dataset downloads, notebook cells, `if __name__ == "__main__":`) is skipped, so a percent-format
  notebook works as a model file and clicking around never starts training. `wb inspect --json`
  lists what was skipped under `"skipped"`. Classes and functions still run user code, so only
  use the workbench on code you trust.

## Training and run history

```
wb train                                   # ./model.py on MNIST, 1 epoch, SGD lr 0.01 momentum 0.9
wb train --max-steps 300 --lr 0.05 --optimizer adam --name brisk-heron
wb train --dataset fake                    # offline: seeded random data shaped from the model
wb train --resume calm-otter@400 --max-steps 900
wb runs                                    # table, with what changed in the code vs the previous run
wb show calm-otter
wb report calm-otter --html calm-otter.html  # shareable metrics, feature maps and model code
wb compare calm-otter brisk-heron          # config diff, layer-level code diff, metrics side by side
wb restore calm-otter@400                  # code + weights back; the current file goes to .wb/backups/
wb stop calm-otter                         # a running run saves a checkpoint and ends as "stopped"
wb delete slow-newt --yes
```

Every run is a folder in `runs/` next to the model file: `run.json` (status, config, times, code
hash, final and best metrics, checkpoints, parent), a byte-exact `model.py` snapshot,
`metrics.jsonl` (one flushed JSON object per line), `stdout.log` and `checkpoints/`
(`step-000500.safetensors` weights plus `step-000500.state.pt` optimizer and RNG state).
`runs/index.sqlite` only speeds up listing and is rebuilt from the folders when needed.

A run is marked `diverged` (and stopped) when the loss is NaN/inf or its smoothed value grows
past 10x its lowest. Ctrl-C or a `STOP` file in the run folder ends it as `stopped`, with a
checkpoint. Resuming loads weights, optimizer state and RNG and keeps the data order, so a
resumed run continues exactly where the parent left off.

Your own training loop gets the same history:

```python
import wb
run = wb.init(config={"lr": 0.01})        # snapshots ./model.py, creates runs/<name>/
wb.log({"train/loss": loss}, step=step)
run.checkpoint(model, step)
wb.finish()
```

In Python: `wb.train(path, {"dataset": "fake", "max_steps": 50}, callbacks={"on_checkpoint": fn})`,
`wb.RunStore("runs").list()`, `wb.get_dataset("mnist", "val")`, `wb.sample("mnist", 7)`.
MNIST is downloaded once to `~/.cache/wb/datasets` (or `$WB_CACHE`).

`wb report RUN` writes a standalone HTML report to `runs/<name>/report.html`. Open
it locally to inspect metrics and scrub through the saved feature-map snapshots.

## Local server

```sh
python -m pip install -e ".[server]"
wb serve -f tests/fixtures/model.py --open
```

The default address is `http://127.0.0.1:8765/`. The server picks what to show at `/` in this
order:

1. `--static DIR`, if you give one;
2. the built web app in `src/wb/web/` (run `npm run build` in `frontend/`; see
   [frontend/README.md](frontend/README.md));
3. the built-in debug page.

The debug page is also always available at `/debug`. In the front end's `index.html`, the text
`__WB_TOKEN__` is replaced with the session token.

Every POST, the WebSocket and the event stream require the startup token in the `X-WB-Token`
header or the `token` query parameter. The web app and the debug page use it automatically. For integrations on a trusted
local machine you can disable the check with `--no-token`. The server executes the model file.

| Method and path | Request and response |
|---|---|
| `GET /api/model` | Model description plus full `code`, absolute `file`, and `version` |
| `POST /api/edit` | `{op, base_version, dry_run?, ...args}` → edit result with `version` and `written`. With `code` and `dry_run: true` it edits that text (an unsaved editor buffer) instead of the file; `base_version` is then optional |
| `POST /api/describe` | `{code, text?}` → the model description of that code (as `wb inspect --json`; `text` adds the human table). Never touches the file |
| `GET /api/events` | The `WS /api/live` messages as Server-Sent Events (`event: <type>`, `data: <json>`), with a `: ping` comment every 15 s |
| `POST /api/code` | `{code, base_version}` → `{version, written}` |
| `GET /api/history` | Chronological array of `{id, time, source, summary, before, after}` |
| `POST /api/undo`, `/api/redo`, `/api/revert/{id}` | Optional `{base_version}` → `{version, entry}` |
| `GET /api/runs` | `{runs_dir, runs}` with the same rows as `wb runs --json` |
| `GET /api/runs/{name}` | `{run, metrics}` |
| `GET /api/runs/{a}/compare/{b}` | Run summaries, config and code diffs, and metrics as in `wb compare --json` |
| `GET /api/runs/{name}/probes` | `{run, steps}`: the steps that have a saved feature-map snapshot (`runs/<name>/probes/`) |
| `GET /api/runs/{name}/probes/{step}` | That snapshot: a probe report (`wb.probe/1`) plus `step`; 404 for a step without one |
| `POST /api/train` | Trainer settings such as `{"dataset":"fake","max_steps":20}` → `{run}` on start |
| `POST /api/runs/{name}/stop` | Writes the run's STOP file and returns `{run, stop_requested}` |
| `POST /api/runs/{name}/restore` | `{step?, code, weights, base_version?}` → restore result with `version` for code restores |
| `GET /api/probe` | Optional `digit`, `sample` (e.g. `mnist:123`, as `wb probe --sample`), `weights=RUN@STEP`, `max_channels`, `input` and `max_bytes` (size budget in bytes, default 2000000, `0` for none) query parameters → probe report |

Edit arguments are `{path, param, value}` for `set`, `{after, type_name, args?, name?}` for
`add`, `{path}` for `remove`, `{path, new_name}` for `rename`, and `{path, after}` for `move`. String values are Python
expressions. `POST /api/edit`, `POST /api/describe` and `GET /api/probe` take an optional `input` that
replaces the server's `--input` for that request: the `--input` syntax (`"x=16:long mask=16:bool"`),
a shape (`[1, 28, 28]`), `{"img": [3, 32, 32], "meta": "10:double"}` or `[{name, shape, dtype}]`. A dry run returns the proposed code and keeps the current version. Versions are
SHA-256 hashes of the file's bytes, including any BOM and line endings. Stale writes return
HTTP 409 with `{error, version}`.

History and snapshots are stored in `.wb/` beside the model. An external save starts a new
undo/redo sequence. Revert can explicitly restore any recorded version and adds its own history
entry.

`WS /api/live` sends `hello` with the current model response, then debounced `model` messages
with `version`, the model description, `code`, `changed_lines` and `source`. Other messages
carry `history` entries, `metrics` batches (`run`, `rows`), and `run` status changes
(`run`, `status`). A client can send an HTTP edit body with `"type":"edit"` and receives an
`edit_result` or an `error` with `status`. `GET /api/events` carries the same messages one way,
for clients without a WebSocket (`curl -N`).

While it listens, `wb serve` writes `.wb/server.json` next to the model:
`{url, pid, token, file, started}`, readable only by the user where the OS allows, removed on a
clean shutdown. A client finds the server for a file by reading it, checking that the pid is
alive and that `GET /api/model` answers with the same `file`; otherwise it is stale. In Python:
`wb.discovery.find("model.py")`.

## Tests

```
python -m pytest -q                      # with the venv active and ".[dev,probe,server]" installed
editors/nvim/tests/run.sh                # Neovim plugin, headless (needs nvim 0.10+)
```

## License

Apache-2.0, see [LICENSE](LICENSE).
