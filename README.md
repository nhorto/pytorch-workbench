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

## Probe: what each layer sees

```
wb probe -f tests/fixtures/model.py                  # random weights (seed 0), synthetic digit 7
wb probe --weights run.safetensors --digit 3
wb probe --image photo.png --html probe.html          # self-contained page of feature maps
wb probe --json                                       # everything, for front ends
```

A real CPU forward pass on one input, recording every layer's input/output and every
`forward()` line's value. Big tensors are capped (16 evenly spaced channels, maps ≤ 64 px,
vectors ≤ 4096 values, all adjustable) and each kept map is stored as uint8 with its own
min/max, so the whole probe of the example model is ~60 KB of JSON. Every tensor also gets
health stats over all its values (mean, std, min, max, fraction zero, NaN/inf). Needs
`pip install -e ".[probe]"` (numpy, pillow, safetensors).

## Layout

| file | job |
|---|---|
| `src/wb/source.py` | parse with LibCST: model class, layers, arguments, line numbers |
| `src/wb/trace.py` | run on the meta device: per-line and per-layer shapes, params, size mismatches |
| `src/wb/edits.py` | `set_arg`, `insert_layer`, `remove_layer`, `rename_layer` + ripple + comments |
| `src/wb/describe.py` | everything a front end needs to draw the model, as JSON |
| `src/wb/graph.py` | the dataflow graph (`describe()["graph"]`): nodes, edges, skip connections, groups, layout hints |
| `src/wb/probe.py` | real forward pass on a probe input: capped, quantized activations + kernels |
| `src/wb/probe_html.py`, `probe_cli.py` | the static HTML check page and the `wb probe` command |
| `src/wb/cli.py` | the `wb` command |

## Conventions the engine understands

- The model is an `nn.Module` subclass. With several in a file, the outermost one is used
  (or `--class`).
- Layers are `self.name = nn.Something(...)` in `__init__`, including inside `nn.Sequential(...)`
  and `nn.ModuleList([...])` (named `features.0`, `features.1`, ...).
- The input shape comes from `def forward(self, x):  # x: [1, 28, 28]`, a module-level
  `INPUT_SHAPE = (1, 28, 28)`, or `--input 1,28,28`. The batch dimension is not included.
- Inputs that aren't float (token ids for `nn.Embedding`) name their dtype after the shape,
  `# x: [16] long`, or with a module-level `INPUT_DTYPE = "long"`.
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

## Tests

```
.venv\Scripts\python -m pytest -q
```

License: Apache-2.0.
