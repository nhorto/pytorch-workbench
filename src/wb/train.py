"""The built-in trainer for the standard case: an image classifier on MNIST-like data.

    wb train                                  # ./model.py on MNIST, 1 epoch, SGD lr 0.01
    wb train --max-steps 300 --lr 0.05 --name brisk-heron
    wb train --resume calm-otter@400 --max-steps 900

    from wb import train
    run = train("model.py", {"dataset": "fake", "max_steps": 20},
                callbacks={"on_checkpoint": lambda ev: print(ev["step"], ev["path"])})

Every run is recorded in runs/ next to the model file (see runs.py). The model class
is built by executing model.py, the same way `wb inspect` does.

Callbacks get one dict argument (the "event"): run, model, optimizer, step, epoch,
metrics; on_checkpoint also gets `checkpoint` (the run.json entry) and `path` (the
weights file). Returning "stop" from any callback ends the run gracefully (status
"stopped", with a final checkpoint), like a STOP file or Ctrl-C does.

Divergence: a NaN/inf loss, or a smoothed loss more than 10x its running minimum, marks
the run "diverged" and stops it at once (no checkpoint of the broken weights). The
running minimum is floored at 10% of the first loss, so a near-zero loss does not turn
ordinary noise into a false alarm.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import get_dataset
from .runs import Run, RunStore, clean
from .source import Parsed, WorkbenchError

OPTIMIZERS = ("sgd", "adam", "adamw")
LOSSES = ("auto", "ce", "nll")
EXPLODE = 10.0  # smoothed loss > EXPLODE x its running minimum = diverged


@dataclass
class TrainConfig:
    dataset: str = "mnist"
    epochs: int = 1
    max_steps: int | None = None        # overrides epochs when set (a global step count)
    lr: float = 0.01
    optimizer: str = "sgd"
    momentum: float = 0.9               # sgd only
    weight_decay: float | None = None   # None: the optimizer's own default
    batch_size: int = 64
    seed: int = 1
    checkpoint_every: int = 200
    eval_every: int = 200
    log_every: int = 20
    eval_size: int | None = None        # validation images per mid-run check (None: all); the final check uses all
    loss: str = "auto"
    device: str = "cpu"
    threads: int = 4
    class_name: str | None = None
    input_shape: list | None = None
    probe: bool = True                  # save feature maps of one fixed val image at start + each checkpoint
    probe_channels: int = 8             # channels kept per tensor in those snapshots
    probe_max_bytes: int | None = 1_000_000  # size budget per snapshot (JSON bytes); None or 0: none

    @classmethod
    def from_dict(cls, d: dict | None) -> "TrainConfig":
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise WorkbenchError(f"unknown training setting(s): {', '.join(sorted(unknown))}")
        cfg = cls(**d)
        cfg.check()
        return cfg

    def check(self) -> None:
        if self.optimizer not in OPTIMIZERS:
            raise WorkbenchError(f"optimizer should be one of {', '.join(OPTIMIZERS)}")
        if self.loss not in LOSSES:
            raise WorkbenchError(f"loss should be one of {', '.join(LOSSES)}")
        for k in ("epochs", "batch_size", "checkpoint_every", "eval_every", "log_every", "eval_size", "threads"):
            if getattr(self, k) is not None and getattr(self, k) < 1:
                raise WorkbenchError(f"{k} should be at least 1")
        if self.probe_max_bytes is not None and self.probe_max_bytes < 0:
            raise WorkbenchError("probe_max_bytes should be at least 0")
        if self.max_steps is not None and self.max_steps < 0:
            raise WorkbenchError("max_steps should be at least 0")
        if self.input_shape is not None:
            self.input_shape = [int(v) for v in self.input_shape]


# --------------------------------------------------------------------------- helpers


def _read_code(code_or_path) -> tuple[bytes, Path | None]:
    if isinstance(code_or_path, bytes):
        return code_or_path, None
    s = str(code_or_path)
    if isinstance(code_or_path, Path) or ("\n" not in s and (s.endswith(".py") or os.path.isfile(s))):
        p = Path(code_or_path)
        if not p.is_file():
            raise WorkbenchError(f"{p} not found (use -f to point at your model file)")
        return p.read_bytes(), p.resolve()
    return str(code_or_path).encode("utf-8"), None


def build_model(code: str, class_name: str, filename: str) -> torch.nn.Module:
    """Execute the model file (like trace.py does) and instantiate its model class."""
    filename = os.path.abspath(filename)
    ns = {"__name__": "__wb_model__", "__file__": filename}
    folder = os.path.dirname(filename)
    sys.path.insert(0, folder)
    try:
        code = Parsed(code, class_name).runnable()  # definitions only, like trace.build_model
        exec(compile(code, filename, "exec"), ns)
        return ns[class_name]()
    except Exception as e:
        raise WorkbenchError(f"could not build {class_name} from {filename}: {type(e).__name__}: {e}") from e
    finally:
        try:
            sys.path.remove(folder)
        except ValueError:
            pass


def looks_like_log_probs(out: torch.Tensor) -> bool:
    """True if every row is log-probabilities (all <= 0 and logsumexp == 0), e.g. from log_softmax."""
    if out.dim() != 2 or not torch.isfinite(out).all():
        return False
    return bool((out <= 1e-6).all()) and bool(torch.logsumexp(out.double(), dim=1).abs().max() < 1e-3)


def looks_like_probs(out: torch.Tensor) -> bool:
    if out.dim() != 2 or not torch.isfinite(out).all():
        return False
    return bool(((out >= 0) & (out <= 1)).all()) and bool((out.double().sum(1) - 1).abs().max() < 1e-3)


def _make_optimizer(cfg: TrainConfig, params):
    kw = {} if cfg.weight_decay is None else {"weight_decay": cfg.weight_decay}
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, **kw)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, **kw)
    return torch.optim.AdamW(params, lr=cfg.lr, **kw)


class _Callbacks:
    def __init__(self, cbs):
        if cbs is None:
            cbs = []
        elif isinstance(cbs, dict) or not isinstance(cbs, (list, tuple)):
            cbs = [cbs]
        self.cbs = cbs

    def __call__(self, name: str, event: dict) -> bool:
        """Fire `name`; True if a callback asked to stop."""
        stop = False
        for cb in self.cbs:
            fn = cb.get(name) if isinstance(cb, dict) else getattr(cb, name, None)
            if fn is not None and fn(event) == "stop":
                stop = True
        return stop


def _fmt_time(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


class _Diverged(Exception):
    pass


class _Stop(Exception):
    pass


# --------------------------------------------------------------------------- train


def train(code_or_path="model.py", config=None, callbacks=None, *, name: str | None = None,
          resume: str | None = None, runs_dir=None, model_file=None, verbose: bool = True,
          events=None, name_seed=None) -> Run:
    """Train the model in `code_or_path` (a path, or the code itself) and record the run.

    config:    a dict of TrainConfig fields (or a TrainConfig). With `resume`, unset fields
               come from the parent run's config.
    callbacks: {"on_step": fn, "on_eval": fn, "on_checkpoint": fn}, an object with those
               methods, or a list of either.
    resume:    "RUN" or "RUN@STEP": load that checkpoint (weights, optimizer, RNG) and continue
               the step count in a new run whose `parent` points back.
    runs_dir:  where runs live (default: runs/ next to the model file, or ./runs for code strings).
    events:    optional function receiving JSON-able progress events (start, log, eval,
               checkpoint, end), e.g. to print JSON lines for a front end.
    Returns the finished Run; its status says how it ended. Errors in the user's code mark
    the run "failed" and are raised.
    """
    raw, path = _read_code(code_or_path)
    if model_file is not None:
        path = Path(model_file).resolve()
    filename = str(path) if path else os.path.abspath("model.py")
    store = RunStore(runs_dir) if runs_dir else (RunStore.for_model(path) if path else RunStore("runs"))
    emit = events or (lambda ev: None)
    fire = _Callbacks(callbacks)

    user = asdict(config) if isinstance(config, TrainConfig) else dict(config or {})
    parent_run, parent_step, state = None, None, None
    if resume:
        parent_run, at = store.resolve(resume)
        cp = parent_run.checkpoint_at(at)
        parent_step = cp["step"]
        inherited = {k: v for k, v in (parent_run.config or {}).items() if k in {f.name for f in fields(TrainConfig)}}
        user = {**inherited, **user}
    cfg = TrainConfig.from_dict(user)

    code = raw.decode("utf-8-sig")
    parsed = Parsed(code, cfg.class_name)
    required = [a.name for a in parsed.forward_args() if a.required]
    if len(required) > 1:
        raise WorkbenchError(f"wb train supports models with one input, but {parsed.class_name}.forward() "
                             f"takes {', '.join(required)}; train it with your own loop and use "
                             "wb.init()/wb.log() to keep the run history")
    input_shape = cfg.input_shape or (list(parsed.input_shape()) if parsed.input_shape() else None)

    torch.set_num_threads(cfg.threads)
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    model = build_model(code, parsed.class_name, filename).to(device)

    # data: the fake set needs the model's input shape and its number of outputs
    num_classes = None
    if cfg.dataset == "fake":
        if not input_shape:
            raise WorkbenchError("the fake dataset needs the input shape: add `# x: [1, 28, 28]` to forward() "
                                 "or pass --input")
        model.eval()
        with torch.no_grad():
            probe = model(torch.zeros((2, *input_shape), device=device))
        if not isinstance(probe, torch.Tensor) or probe.dim() != 2:
            raise WorkbenchError("the trainer expects forward() to return class scores shaped [batch, classes]")
        num_classes = probe.shape[1]
    train_ds = get_dataset(cfg.dataset, "train", input_shape=input_shape, num_classes=num_classes, seed=cfg.seed)
    val_ds = get_dataset(cfg.dataset, "val", input_shape=input_shape, num_classes=num_classes, seed=cfg.seed)
    if input_shape and list(input_shape) != train_ds.input_shape:
        raise WorkbenchError(f"the model's input is {input_shape} but {cfg.dataset} images are {train_ds.input_shape}")

    # loss: look at what forward() returns on a real batch
    model.eval()
    with torch.no_grad():
        out = model(train_ds.x[:8].to(device))
    if not isinstance(out, torch.Tensor) or out.dim() != 2:
        raise WorkbenchError("the trainer expects forward() to return class scores shaped [batch, classes] "
                             f"(got {getattr(out, 'shape', type(out).__name__)})")
    if out.shape[1] < train_ds.num_classes:
        raise WorkbenchError(f"the model has {out.shape[1]} outputs but {cfg.dataset} has "
                             f"{train_ds.num_classes} classes")
    notes = []
    loss_kind = cfg.loss
    if loss_kind == "auto":
        loss_kind = "nll" if looks_like_log_probs(out) else "ce"
        if loss_kind == "ce" and looks_like_probs(out):
            notes.append("forward() seems to return probabilities (softmax); cross-entropy expects raw "
                         "scores, so training will be slow. Return logits or log_softmax instead.")
    loss_fn = F.nll_loss if loss_kind == "nll" else F.cross_entropy

    optimizer = _make_optimizer(cfg, model.parameters())
    start_step = 0
    if parent_run is not None:
        try:
            parent_run.load_weights(model, parent_step)
        except Exception as e:
            raise WorkbenchError(f"the weights of {parent_run.name}@{parent_step} do not fit the current model "
                                 f"code ({e}). Restore the run's code first: wb restore {parent_run.name} --code") from e
        state = parent_run.load_state(parent_step)
        if state and state.get("optimizer") is not None and state.get("optimizer_type") == type(optimizer).__name__:
            optimizer.load_state_dict(state["optimizer"])
            for g in optimizer.param_groups:  # a new --lr wins over the saved one
                g["lr"] = cfg.lr
        elif state:
            notes.append(f"optimizer changed ({state.get('optimizer_type')} → {type(optimizer).__name__}); "
                         "starting it fresh")
        if state and state.get("torch_rng") is not None:
            torch.set_rng_state(state["torch_rng"])
        start_step = parent_step

    n_train, bs = len(train_ds), cfg.batch_size
    spe = math.ceil(n_train / bs)
    total = cfg.max_steps if cfg.max_steps is not None else cfg.epochs * spe
    params = sum(p.numel() for p in model.parameters())
    if start_step >= total:
        raise WorkbenchError(f"{parent_run.name}@{start_step} is already at step {start_step} of {total}; "
                             f"pass a larger --max-steps or --epochs to continue")

    config_out = {k: v for k, v in asdict(cfg).items()}
    run = Run.create(store, config=config_out, name=name, model_file=path, code=raw,
                     model_class=parsed.class_name, source="wb train", name_seed=name_seed,
                     parent={"run": parent_run.name, "step": parent_step} if parent_run else None)
    run.meta["trainer"] = {"loss": loss_kind, "steps_per_epoch": spe, "total_steps": total,
                           "train_size": n_train, "val_size": len(val_ds), "params": params,
                           "input_shape": train_ds.input_shape, "classes": train_ds.num_classes}
    run.save()
    run.capture_output()
    term = run._tee[0] if run._tee else sys.stdout  # the real terminal, for the \r progress line
    tty = verbose and hasattr(term, "isatty") and term.isatty()

    def say(line: str) -> None:
        if verbose:
            print(line, flush=True)
        else:
            run.write_log(line + "\n")

    emit({"event": "start", "run": run.name, "dir": str(run.dir), "total_steps": total, "start_step": start_step})
    origin = f" (resumed from {parent_run.name}@{parent_step})" if parent_run else ""
    say(f"{run.name}{origin}  {parsed.class_name} {params:,} params  {cfg.dataset} {n_train:,} train / "
        f"{len(val_ds):,} val  {cfg.optimizer} lr {cfg.lr}  loss {loss_kind}  {total - start_step} steps  "
        f"→ {run.dir}")
    for n in notes:
        say(f"note: {n}")

    def evaluate(limit: int | None) -> dict:
        model.eval()
        n = len(val_ds) if limit is None else min(limit, len(val_ds))
        tot_loss, correct = 0.0, 0
        with torch.no_grad():
            for i in range(0, n, 500):
                x = val_ds.x[i:min(i + 500, n)].to(device)
                y = val_ds.y[i:min(i + 500, n)].to(device)
                o = model(x)
                tot_loss += float(loss_fn(o, y, reduction="sum"))
                correct += int((o.argmax(1) == y).sum())
        model.train()
        return {"val/loss": tot_loss / max(n, 1), "val/acc": correct / max(n, 1)}

    # Feature-map snapshots: one fixed validation image, run through the model at the start and at
    # every checkpoint, so a dashboard can show the maps sharpening as training goes.
    probe_x, probe_note, probe_info, probe_failed = None, None, None, False
    if cfg.probe:
        want = 7 if train_ds.num_classes > 7 else 0
        hits = (val_ds.y == want).nonzero()
        i = int(hits[0]) if len(hits) else 0
        probe_x = val_ds.x[i].clone()
        label = int(val_ds.y[i])
        class_name = val_ds.classes[label] if val_ds.classes else str(label)
        probe_note = f"{cfg.dataset} val #{i} (label {class_name})"
        probe_info = {"dataset": val_ds.name, "split": "val", "index": i, "label": label, "class_name": class_name}

    def save_probe(step: int) -> None:
        nonlocal probe_failed
        if probe_x is None or probe_failed:
            return
        try:
            from .probe import probe as run_probe

            weights = {k: v.detach().to("cpu") for k, v in model.state_dict().items()}
            r = run_probe(code, class_name=parsed.class_name, input_shape=input_shape, filename=filename,
                          weights=weights, sample=probe_x, sample_note=probe_note, sample_info=probe_info,
                          max_channels=cfg.probe_channels, max_bytes=cfg.probe_max_bytes)
            r["step"] = step
            r.pop("timings_ms", None)
            out = run.dir / "probes" / f"step-{step:06d}.json"
            out.parent.mkdir(exist_ok=True)
            tmp = out.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(r, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, out)
            emit({"event": "probe", "run": run.name, "step": step, "path": str(out)})
        except Exception as e:  # never let a visualisation snapshot kill training
            probe_failed = True
            say(f"note: feature-map snapshots turned off ({type(e).__name__}: {e})")

    def save_checkpoint(step: int, epoch: float, extra_rows=None) -> dict:
        st = {"torch_rng": torch.get_rng_state(), "epoch": epoch, "config": config_out,
              "detector": {"ema": ema, "min_ema": min_ema, "first": first_loss}}
        entry = run.checkpoint(model, step, optimizer=optimizer, state=st, epoch=epoch)
        save_probe(step)
        path_ = str(run.dir / entry["weights"])
        emit({"event": "checkpoint", "run": run.name, "step": step, "path": path_})
        ev = {"run": run, "model": model, "optimizer": optimizer, "step": step, "epoch": epoch,
              "metrics": dict(run.meta["final_metrics"]), "checkpoint": entry, "path": path_}
        return fire("on_checkpoint", ev)

    status, error, reason = "finished", None, None
    step = start_step
    ema = min_ema = first_loss = None
    if state and state.get("detector"):
        ema, min_ema, first_loss = (state["detector"].get(k) for k in ("ema", "min_ema", "first"))
    perm_epoch, perm = -1, None
    w_loss = w_correct = w_n = w_steps = 0
    last_val = None
    last_ckpt = None
    save_probe(start_step)
    t_start = time.perf_counter()
    model.train()
    try:
        try:
            while step < total:
                if run.stop_requested():
                    reason = "stop-file"
                    raise _Stop
                e, b = divmod(step, spe)
                if e != perm_epoch:
                    g = torch.Generator().manual_seed(cfg.seed * 100_003 + e)
                    perm, perm_epoch = torch.randperm(n_train, generator=g), e
                idx = perm[b * bs:(b + 1) * bs]
                x, y = train_ds.x[idx].to(device), train_ds.y[idx].to(device)
                optimizer.zero_grad(set_to_none=True)
                out = model(x)
                loss = loss_fn(out, y)
                lv = float(loss.detach())
                step += 1
                epoch = step / spe
                if not math.isfinite(lv):
                    run.log({"train/loss": lv, "lr": cfg.lr}, step=step, epoch=epoch)
                    error = f"loss became {lv} at step {step}"
                    raise _Diverged
                loss.backward()
                optimizer.step()

                first_loss = lv if first_loss is None else first_loss
                ema = lv if ema is None else 0.9 * ema + 0.1 * lv
                min_ema = ema if min_ema is None else min(min_ema, ema)
                floor = max(min_ema, 0.1 * first_loss)
                if ema > EXPLODE * floor:
                    run.log({"train/loss": lv, "lr": cfg.lr}, step=step, epoch=epoch)
                    error = (f"loss exploded at step {step}: smoothed {ema:.4g} is more than "
                             f"{EXPLODE:g}x its lowest ({floor:.4g})")
                    raise _Diverged

                w_loss += lv * len(y)
                w_correct += int((out.detach().argmax(1) == y).sum())
                w_n += len(y)
                w_steps += 1
                row = {}
                if step % cfg.log_every == 0 or step == total:
                    row.update({"train/loss": w_loss / w_n, "train/acc": w_correct / w_n, "lr": cfg.lr})
                    w_loss = w_correct = w_n = w_steps = 0
                do_eval = step % cfg.eval_every == 0 or step == total
                if do_eval:
                    last_val = evaluate(None if step == total else cfg.eval_size)
                    row.update(last_val)
                if row:
                    run.log(row, step=step, epoch=epoch)
                    emit({"event": "log", "run": run.name, **clean(row), "step": step})
                    _progress(run.name, step, total, start_step, epoch, row, last_val, t_start, tty, term, say,
                              newline=do_eval)
                stop = False
                if do_eval:
                    emit({"event": "eval", "run": run.name, "step": step, **clean(last_val)})
                    stop |= fire("on_eval", {"run": run, "model": model, "optimizer": optimizer, "step": step,
                                             "epoch": epoch, "metrics": dict(last_val)})
                if step % cfg.checkpoint_every == 0 or step == total:
                    stop |= bool(save_checkpoint(step, epoch))
                    last_ckpt = step
                stop |= fire("on_step", {"run": run, "model": model, "optimizer": optimizer, "step": step,
                                         "epoch": epoch, "metrics": {"train/loss": lv, **row}})
                if stop and step < total:
                    reason = "callback"
                    raise _Stop
        except KeyboardInterrupt:
            reason = "ctrl-c"
            raise _Stop
    except _Stop:
        status = "stopped"
        if step > start_step and last_ckpt != step:
            epoch = step / spe
            row = evaluate(cfg.eval_size)
            run.log(row, step=step, epoch=epoch)
            save_checkpoint(step, epoch)
    except _Diverged:
        status = "diverged"
    except Exception as e:
        status, error = "failed", f"{type(e).__name__}: {e}"
        run.write_log(traceback.format_exc())
        run.finish(status, error=error)
        emit({"event": "end", "run": run.name, "status": status, "error": error})
        raise

    if tty:
        term.write("\r\x1b[K")  # clear a leftover transient progress line
    secs = time.perf_counter() - t_start
    run.meta["trainer"]["train_seconds"] = round(secs, 3)
    run.meta["trainer"]["steps_per_second"] = round((step - start_step) / secs, 2) if secs > 0 else None
    fm = run.meta["final_metrics"]
    acc = fm.get("val/acc")
    tail = f"  val acc {acc * 100:.2f}%" if isinstance(acc, float) else ""
    if status == "diverged":
        say(f"{run.name} diverged: {error}")
    elif status == "stopped":
        say(f"{run.name} stopped at step {step} ({reason}){tail}")
    else:
        say(f"{run.name} finished: {step} steps in {_fmt_time(secs)}{tail}")
    run.finish(status, error=error, stop_reason=reason)
    emit({"event": "end", "run": run.name, "status": status, "step": step, "error": error,
          "final_metrics": run.meta["final_metrics"]})
    return run


def _progress(name, step, total, start, epoch, row, last_val, t0, tty, term, say, newline) -> None:
    dt = time.perf_counter() - t0
    rate = (step - start) / dt if dt > 0 else 0.0
    eta = (total - step) / rate if rate > 0 else 0.0
    parts = [f"{name}", f"step {step:>{len(str(total))}}/{total}", f"ep {epoch:.2f}"]
    if "train/loss" in row:
        parts.append(f"loss {row['train/loss']:.4f}")
        parts.append(f"acc {row['train/acc'] * 100:5.1f}%")
    if last_val:
        parts.append(f"val {last_val['val/acc'] * 100:5.1f}%")
    parts.append(f"{rate:.0f} it/s")
    parts.append(f"eta {_fmt_time(eta)}")
    line = "  ".join(parts)
    if tty and not newline:
        term.write("\r" + line + "\x1b[K")
        term.flush()
    elif tty:
        term.write("\r" + line + "\x1b[K\n")
        term.flush()
        if hasattr(sys.stdout, "log"):
            sys.stdout.log.write(line + "\n")
    else:
        say(line)


def event_printer(stream=None):
    """An `events` function that prints one JSON object per line (for `wb train --json`)."""
    stream = stream or sys.stdout

    def emit(ev):
        stream.write(json.dumps(clean(ev), allow_nan=False) + "\n")
        stream.flush()
    return emit
