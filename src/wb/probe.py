"""Run a model file for real on one probe input and record what every layer sees.

Where trace.py only learns shapes (meta device), the probe does a real CPU forward
pass with seeded random weights or weights loaded from a file, and records the
activations: per layer (module hooks, input and output) and per forward() line
(the same same-line instrumentation trace.py uses), in execution order.

Everything comes back as one JSON-able dict, small enough to send to a front end:

- big tensors are capped: at most `max_channels` channels (evenly spaced), spatial maps
  bigger than `max_hw` are average-pooled down, 1-D vectors beyond `max_vector` too,
  and every cap is written down ("showing 16 of 32 channels");
- each kept map is quantized to uint8 with its own min/max (so values can be recovered
  with `decode`), packed and base64-encoded;
- every tensor also gets health stats over all its values (mean, std, min, max,
  fraction exactly zero, NaN/inf counts);
- the whole report has a size budget (`max_bytes`, default 2 MB of JSON): a deep model
  that goes over it gets fewer channels and smaller maps, then some values kept as
  stats only, and a "budget" block saying so (see fit_budget). Under it, nothing changes.

The probe input is a synthetic hand-drawn digit (default "7"), an image or .npy file,
a dataset example (`sample="mnist:123"`) or any tensor (`sample=`, e.g. the fixed
validation image of a training run).
Like trace.py, this executes the model file: only use it on code you trust.
"""
from __future__ import annotations

import base64
import json
import math
import os
import time
from collections import Counter
from functools import partial
from typing import Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .source import Parsed, WorkbenchError
from .trace import assigned_names, build_model, call_args, error_info, resolve_inputs

FORMAT = "wb.probe/1"
DEFAULT_MAX_BYTES = 2_000_000  # whole report as compact JSON; see fit_budget
FAKE_SEED = 1  # `fake` samples use the trainer's default seed, so they match its data
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff")


# --------------------------------------------------------------------------- numbers


def _f32(x) -> float | None:
    """A float32 value as the shortest JSON float that reads back to the same float32."""
    x = np.float32(x)
    return float(str(x)) if np.isfinite(x) else None


def _g6(x) -> float | None:
    """Rounded to 6 significant digits, None for NaN/inf (JSON has no NaN)."""
    x = float(x)
    return float(f"{x:.6g}") if np.isfinite(x) else None


def stats(t: torch.Tensor) -> dict:
    """Health stats over every value of a tensor."""
    t = t.detach()
    if t.is_complex():
        t = t.abs()
    t = t.double() if t.dtype != torch.float64 else t
    n = t.numel()
    nan = int(torch.isnan(t).sum()) if n else 0
    inf = int(torch.isinf(t).sum()) if n else 0
    f = t[torch.isfinite(t)] if (nan or inf) else t.reshape(-1)
    if f.numel():
        mean, std = f.mean().item(), f.std(correction=0).item()
        lo, hi = f.min().item(), f.max().item()
    else:
        mean = std = lo = hi = float("nan")
    zero = (t == 0).sum().item() / n if n else 0.0
    return {"mean": _g6(mean), "std": _g6(std), "min": _g6(lo), "max": _g6(hi),
            "zero_frac": _g6(zero), "nan": nan, "inf": inf, "count": n}


def even_indices(n: int, k: int) -> list[int]:
    """k indices spread evenly over range(n), starting at 0 (all of them if n <= k)."""
    if n <= k:
        return list(range(n))
    return [i * n // k for i in range(max(k, 1))]


def quantize(x: torch.Tensor | np.ndarray) -> dict:
    """uint8-pack x, with one min/max per entry of its first dimension (a "group").

    Value = min + q / 255 * (max - min); the round-trip error is at most (max - min) / 510.
    NaN/inf are stored as min (their count is in the tensor's stats).
    """
    a = np.asarray(x.detach().cpu().float().numpy() if isinstance(x, torch.Tensor) else x,
                   dtype=np.float32)
    shape = list(a.shape)
    g = a.reshape(shape[0] if a.ndim > 1 else 1, -1)
    finite = np.isfinite(g)
    big = np.where(finite, g, np.inf)
    small = np.where(finite, g, -np.inf)
    lo = big.min(axis=1)
    hi = small.max(axis=1)
    empty = ~np.isfinite(lo)
    lo[empty], hi[empty] = 0.0, 0.0
    span = hi.astype(np.float64) - lo
    scale = np.divide(255.0, span, out=np.zeros_like(span), where=span > 0)
    q = np.rint((g.astype(np.float64) - lo[:, None]) * scale[:, None])
    q = np.where(finite, q, 0.0)
    q = np.clip(q, 0, 255).astype(np.uint8)
    return {"dtype": "uint8", "shape": shape,
            "min": [_f32(v) for v in lo], "max": [_f32(v) for v in hi],
            "b64": base64.b64encode(q.tobytes()).decode("ascii")}


def decode(data: dict | None) -> np.ndarray | None:
    """The float32 values back from a `quantize` dict (within (max - min) / 510).

    Also takes a whole encoded tensor (uses its "data"). None when there are no values:
    a stats-only tensor, e.g. one dropped by the size budget.
    """
    if data is not None and "b64" not in data:
        data = data.get("data")
    if data is None:
        return None
    shape = data["shape"]
    q = np.frombuffer(base64.b64decode(data["b64"]), dtype=np.uint8).astype(np.float64)
    q = q.reshape(len(data["min"]), -1)
    lo = np.asarray(data["min"], dtype=np.float64)[:, None]
    hi = np.asarray(data["max"], dtype=np.float64)[:, None]
    return (lo + q / 255.0 * (hi - lo)).astype(np.float32).reshape(shape)


def _fit(h: int, w: int, cap: int) -> tuple[int, int]:
    s = cap / max(h, w)
    return max(1, round(h * s)), max(1, round(w * s))


def _plan(shape, max_channels: int, max_hw: int, max_vector: int):
    """What the caps keep of a tensor of this shape (batch dim removed).

    Returns (channels kept or None, target size or None, notes): the size is a length for
    vectors and rows, (h, w) for maps, None when the values fit as they are.
    """
    keep, size, notes = None, None, []
    if len(shape) == 1:
        n = shape[0]
        if n > max_vector:
            size = max_vector
            notes.append(f"vector average-pooled from {n} to {max_vector} values")
    elif len(shape) in (2, 3):
        c = shape[0]
        keep = even_indices(c, max_channels)
        if len(keep) < c:
            notes.append(f"showing {len(keep)} of {c} channels")
        if len(shape) == 3:
            h, w = shape[1:]
            if max(h, w) > max_hw and h * w:
                size = _fit(h, w, max_hw)
                notes.append(f"maps average-pooled from {h}×{w} to {size[0]}×{size[1]}")
        elif shape[1] > max_vector:
            size = max_vector
            notes.append(f"rows average-pooled from {shape[1]} to {max_vector} values")
    return keep, size, notes


def _pool(x: torch.Tensor, size) -> torch.Tensor:
    """Average-pool the last dim (vector [N], rows [C, N]) or last two (maps [C, H, W]) to `size`."""
    if size is None:
        return x
    if x.dim() == 1:
        return F.adaptive_avg_pool1d(x[None, None], size)[0, 0]
    if x.dim() == 2:
        return F.adaptive_avg_pool1d(x[None], size)[0]
    return F.adaptive_avg_pool2d(x[None], size)[0]


def encode_tensor(t: torch.Tensor, max_channels: int = 16, max_hw: int = 64,
                  max_vector: int = 4096) -> dict:
    """One activation (batch dim already removed) as stats plus capped, quantized data.

    kind "maps"   [C, H, W]: C maps, `channels_shown` of them kept, each pooled to fit max_hw
    kind "rows"   [C, L]   : C rows (e.g. Conv1d), same channel cap, L pooled to max_vector
    kind "vector" [N]      : kept in full up to max_vector, else average-pooled
    kind "scalar" []       : the value
    kind "other"           : stats only

    A tensor can also have no "data" at all (empty, or dropped by the probe's size budget:
    then it has "dropped": true); its stats are always there.
    """
    t = t.detach()
    out: dict = {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
                 "stats": stats(t)}
    x = (t.abs() if t.is_complex() else t).float().cpu()
    keep, size, notes = _plan(t.shape, max_channels, max_hw, max_vector)
    if t.dim() == 0:
        out["kind"] = "scalar"
        out["value"] = _g6(x.item())
    elif t.dim() == 1:
        out["kind"] = "vector"
        out["data"] = quantize(_pool(x, size))
    elif t.dim() in (2, 3):
        out["channels_total"], out["channels_shown"] = t.shape[0], keep
        out["kind"] = "maps" if t.dim() == 3 else "rows"
        x = _pool(x[keep], size)
        if x.numel():
            out["data"] = quantize(x)
    else:
        out["kind"] = "other"
        notes.append(f"{t.dim()}-D tensor: stats only, values not encoded")
    out["notes"] = notes
    return out


def _kernel_notes(o: int, i: int, keep_o: list, keep_i: list) -> list[str]:
    notes = []
    if len(keep_o) < o:
        notes.append(f"showing {len(keep_o)} of {o} filters")
    if len(keep_i) < i:
        notes.append(f"showing {len(keep_i)} of {i} input channels")
    return notes


def encode_kernels(w: torch.Tensor, max_channels: int = 16) -> dict:
    """Conv kernels [O, I, *k], capped to max_channels filters and input channels.

    Quantized with one min/max per kept filter.
    """
    o, i = w.shape[:2]
    keep_o, keep_i = even_indices(o, max_channels), even_indices(i, max_channels)
    k = w.detach().float().cpu()[keep_o][:, keep_i]
    return {"channels_total": o, "channels_shown": keep_o,
            "in_channels_total": i, "in_channels_shown": keep_i,
            "kernel_size": list(w.shape[2:]), "data": quantize(k),
            "notes": _kernel_notes(o, i, keep_o, keep_i)}


# --------------------------------------------------------------------------- digits
# Unit box, x to the right, y down. Each digit is a few strokes (polylines).


def _line(a, b, n=16):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) * np.asarray(a) + t * np.asarray(b)


def _arc(cx, cy, rx, ry, a0, a1, n=64):
    th = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + rx * np.cos(th), cy + ry * np.sin(th)], axis=1)


def _bez(p0, p1, p2, n=32):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.asarray(p0) + 2 * (1 - t) * t * np.asarray(p1) + t ** 2 * np.asarray(p2)


_DIGITS = {
    0: lambda: [_arc(.5, .5, .36, .48, -95, 275)],
    1: lambda: [_line((.36, .2), (.58, .02)), _line((.58, .02), (.52, .98))],
    2: lambda: [_arc(.5, .28, .34, .26, 190, 385), _bez((.81, .39), (.45, .7), (.1, .97)),
                _line((.1, .97), (.92, .95))],
    3: lambda: [_arc(.47, .26, .33, .24, 200, 450), _arc(.47, .73, .38, .26, 260, 515)],
    4: lambda: [_line((.62, .02), (.08, .66)), _line((.08, .66), (.94, .66)),
                _line((.7, .12), (.66, .98))],
    5: lambda: [_line((.88, .03), (.3, .03)), _line((.3, .03), (.23, .48)),
                _arc(.5, .68, .35, .29, 215, 505)],
    6: lambda: [_bez((.74, .03), (.2, .15), (.16, .66)), _arc(.5, .7, .34, .28, 180, 540)],
    7: lambda: [_line((.08, .04), (.9, .04)), _bez((.9, .04), (.6, .45), (.45, .98))],
    8: lambda: [_arc(.5, .25, .29, .23, 0, 365), _arc(.5, .72, .35, .26, 0, 365)],
    9: lambda: [_arc(.5, .3, .34, .27, 0, 362), _bez((.84, .3), (.82, .7), (.68, .98))],
}


def digit_image(digit: int, size: int = 28, seed: int = 0) -> np.ndarray:
    """A synthetic hand-drawn-looking digit, light on dark, values in [0, 1], [size, size].

    Strokes are slanted and wobbled a little (deterministic for a given digit and seed),
    drawn anti-aliased in a 20×20 box (scaled with `size`) and centred by mass, like MNIST.
    """
    if digit not in _DIGITS:
        raise WorkbenchError(f"--digit should be 0-9 (got {digit!r})")
    if size > 96:  # draw small, then smooth-resize: the distance field is O(pixels × segments)
        small = torch.from_numpy(digit_image(digit, 96, seed))[None, None]
        return F.interpolate(small, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()
    rng = np.random.default_rng([seed, digit])
    slant = rng.uniform(0.08, 0.22)
    freq, phase = rng.uniform(0.6, 1.4, 2), rng.uniform(0, 2 * np.pi, 2)
    amp = 0.02
    sc = size / 28
    starts, ends = [], []
    for st in _DIGITS[digit]():
        x, y = st[:, 0], st[:, 1]
        x2 = x + slant * (0.5 - y) + amp * np.sin(2 * np.pi * freq[0] * y + phase[0])
        y2 = y + amp * np.sin(2 * np.pi * freq[1] * x + phase[1])
        pts = np.stack([(7 + x2 * 14) * sc, (4 + y2 * 20) * sc], axis=1)
        starts.append(pts[:-1])
        ends.append(pts[1:])
    a, b = np.concatenate(starts), np.concatenate(ends)
    c = np.arange(size) + 0.5
    gx, gy = np.meshgrid(c, c)
    g = np.stack([gx.ravel(), gy.ravel()], axis=1)[:, None, :]       # [P, 1, 2]
    ab = (b - a)[None]                                                # [1, S, 2]
    t = np.clip(((g - a[None]) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    d = np.sqrt((((a[None] + t[..., None] * ab) - g) ** 2).sum(-1)).min(axis=1)
    half = rng.uniform(1.1, 1.4) * sc
    img = np.clip(half - d.reshape(size, size) + 0.5, 0, 1)          # ~1 px anti-aliased edge
    total = img.sum()
    if total > 0:  # centre of mass to the middle, by whole pixels
        rows, cols = np.arange(size), np.arange(size)
        dy = int(round((size - 1) / 2 - (img.sum(1) * rows).sum() / total))
        dx = int(round((size - 1) / 2 - (img.sum(0) * cols).sum() / total))
        img = np.roll(img, (dy, dx), axis=(0, 1))
        if dy > 0: img[:dy] = 0
        elif dy < 0: img[dy:] = 0
        if dx > 0: img[:, :dx] = 0
        elif dx < 0: img[:, dx:] = 0
    return img.astype(np.float32)


# --------------------------------------------------------------------------- inputs


def _image_like(shape) -> tuple[int, int, int] | None:
    """(C, H, W) when `shape` looks like an image ([C, H, W] with C <= 4, or [H, W])."""
    if len(shape) == 3 and shape[0] <= 4 and min(shape[1:]) >= 8:
        return tuple(shape)
    if len(shape) == 2 and min(shape) >= 8:
        return (1, *shape)
    return None


def _normalize(img: np.ndarray, how) -> tuple[np.ndarray, str]:
    """img [C, H, W] in [0, 1] -> normalized, plus a word for what was done."""
    c = img.shape[0]
    if how == "auto":
        how = "imagenet" if c == 3 else "mnist"
    if how == "mnist":
        return (img - MNIST_MEAN) / MNIST_STD, "mnist"
    if how == "imagenet" and c == 3:
        m = np.asarray(IMAGENET_MEAN, np.float32)[:, None, None]
        s = np.asarray(IMAGENET_STD, np.float32)[:, None, None]
        return (img - m) / s, "imagenet"
    if how in (None, "none"):
        return img, "none"
    if isinstance(how, (tuple, list)) and len(how) == 2:
        return (img - how[0]) / how[1], f"mean {how[0]}, std {how[1]}"
    raise WorkbenchError(f"unknown normalization {how!r} (auto, mnist, imagenet, none or (mean, std))")


def _load_image(path: str, chw: tuple[int, int, int]) -> tuple[np.ndarray, list[str]]:
    from PIL import Image, ImageOps

    c, h, w = chw
    notes = []
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        size = im.size
        mode = {3: "RGB", 4: "RGBA"}.get(c, "L")
        im = ImageOps.fit(im.convert(mode), (w, h), method=Image.Resampling.BILINEAR)
        a = np.asarray(im, dtype=np.float32) / 255.0
    if size != (w, h):
        notes.append(f"image resized from {size[0]}×{size[1]} to {w}×{h} (centre crop to fit)")
    a = a[None] if a.ndim == 2 else a.transpose(2, 0, 1)
    if mode == "L":
        if a.mean() > 0.5:
            a = 1.0 - a
            notes.append("inverted to light-on-dark, like MNIST")
        if c != 1:
            a = np.repeat(a, c, axis=0)
            notes.append(f"grayscale repeated over {c} channels")
    return a, notes


def make_input(shape, *, digit: int | None = None, image: str | os.PathLike | None = None,
               sample: torch.Tensor | np.ndarray | None = None, sample_note: str | list[str] | None = None,
               sample_info: dict | None = None, seed: int = 0, normalize="auto", dtype=torch.float32,
               high: int = 2) -> tuple[torch.Tensor, dict]:
    """The probe input with a batch dim of 1, and a dict saying where it came from.

    Precedence: `sample` (a model-ready tensor, e.g. a real dataset sample; used as is;
    `sample_info` such as {"dataset", "split", "index", "label"} goes into the dict),
    then `image` (.png/.jpg/... resized to fit, or a model-ready .npy), then a synthetic
    `digit` (default 7) for image-shaped inputs, else Gaussian noise from `seed`.
    An integer `dtype` (token ids) gets seeded random integers in [0, high) instead, and a
    bool `dtype` a padding-style mask (True over the first 3/4 of the last dim).
    """
    shape = tuple(int(d) for d in shape)
    info: dict = {"notes": []}

    def model_ready(a, what) -> torch.Tensor:
        t = torch.as_tensor(np.asarray(a) if not isinstance(a, torch.Tensor) else a).detach()
        if tuple(t.shape) == (1, *shape):
            t = t[0]                     # had a batch dim
        elif len(shape) == 3 and shape[0] == 1 and tuple(t.shape) == shape[1:]:
            t = t[None]                  # [H, W] for a one-channel model
        if tuple(t.shape) != shape:
            raise WorkbenchError(f"{what} has shape {list(t.shape)} but the model takes {list(shape)}")
        return t.to(dtype)

    if sample is not None:
        x = model_ready(sample, "the sample")
        info.update({"source": "sample", "normalize": "as given", **(sample_info or {})})
        if sample_note:
            info["notes"] += [sample_note] if isinstance(sample_note, str) else list(sample_note)
        return x[None], info

    if image is None and dtype == torch.bool:
        # a padding-style mask: True over the first 3/4 of the last dim, False after. Neither
        # True-means-keep nor True-means-pad masks out a whole row, so softmax stays finite.
        n = shape[-1] if shape else 1
        keep = max(1, math.ceil(n * 3 / 4)) if n > 1 else n
        x = (torch.arange(n) < keep).expand(shape if shape else (1,)).reshape(shape).clone()
        info.update(source="mask", normalize="none")
        info["notes"].append(f"bool mask: True for the first {keep} of {n} positions, False after")
        return x[None], info

    if image is None and not (dtype.is_floating_point or dtype.is_complex):
        g = torch.Generator().manual_seed(seed)
        info.update(source="tokens", normalize="none")
        info["notes"].append(f"seeded random integers in [0, {high}) (seed {seed})")
        return torch.randint(0, max(int(high), 1), (1, *shape), generator=g).to(dtype), info

    chw = _image_like(shape)
    if image is not None:
        path = os.fspath(image)
        if not os.path.exists(path):
            raise WorkbenchError(f"{path} not found")
        info["path"] = path
        if path.lower().endswith(".npy"):
            x = model_ready(np.load(path, allow_pickle=False), path)
            info.update(source="npy", normalize="as given")
            info["notes"].append(".npy used as given (assumed already normalized)")
            return x[None], info
        if not path.lower().endswith(IMAGE_EXTS):
            raise WorkbenchError(f"unsupported input file {path} (use .png, .jpg or .npy)")
        if chw is None:
            raise WorkbenchError(f"the model input {list(shape)} is not image-shaped; use a .npy file")
        img, notes = _load_image(path, chw)
        img, how = _normalize(img, normalize)
        info.update(source="image", normalize=how)
        info["notes"] += notes
        return torch.from_numpy(img.reshape(shape).copy()).to(dtype)[None], info

    if chw is not None:
        d = 7 if digit is None else int(digit)
        c, h, w = chw
        s = min(h, w)
        img = np.zeros((h, w), np.float32)
        top, left = (h - s) // 2, (w - s) // 2
        img[top:top + s, left:left + s] = digit_image(d, s)  # same drawing whatever the init seed
        img = np.repeat(img[None], c, axis=0)
        img, how = _normalize(img, normalize)
        info.update(source="digit", digit=d, normalize=how)
        if (h, w) != (28, 28):
            info["notes"].append(f"synthetic digit drawn at {h}×{w}")
        if c > 1:
            info["notes"].append(f"digit repeated over {c} channels")
        return torch.from_numpy(img.reshape(shape).copy()).to(dtype)[None], info

    if digit is not None:
        info["notes"].append(f"input {list(shape)} is not image-shaped, so no digit was drawn")
    g = torch.Generator().manual_seed(seed)
    info.update(source="noise", normalize="none")
    info["notes"].append(f"seeded Gaussian noise (seed {seed})")
    return torch.randn((1, *shape), generator=g).to(dtype), info


def load_sample(spec: str, input_shape) -> tuple[torch.Tensor, list[str], dict]:
    """A real dataset example from "NAME[:SPLIT]:INDEX", e.g. "mnist:123" or "fake:val:3".

    NAME is a data.py dataset (mnist, fashion-mnist, fake), SPLIT defaults to "test" and
    INDEX to 0. Returns the model-ready tensor (normalized like the trainer's data), notes
    and the `input` fields that say where it came from.
    """
    from .data import NAMES, SPLITS, _STATS, sample

    parts = [s.strip() for s in str(spec).split(":")]
    name, split, index = parts[0].lower(), "test", "0"
    if len(parts) == 2:
        index = parts[1]
    elif len(parts) == 3:
        split, index = parts[1].lower(), parts[2]
    elif len(parts) > 3:
        raise WorkbenchError(f"--sample should look like mnist:123 or mnist:test:123 (got {spec!r})")
    if name not in NAMES:
        raise WorkbenchError(f"unknown dataset {name!r} in --sample (have: {', '.join(NAMES)})")
    if split not in SPLITS:
        raise WorkbenchError(f"split should be one of {', '.join(SPLITS)} (got {split!r})")
    try:
        i = int(index)
    except ValueError:
        raise WorkbenchError(f"the sample index should be a whole number (got {index!r})") from None
    shape = [int(d) for d in input_shape]
    opts = {"input_shape": shape, "seed": FAKE_SEED} if name == "fake" else {}
    s = sample(name, i, split, **opts)
    x, notes = s.x, [f"{s.dataset} {s.split} #{s.index} (label {s.class_name})"]
    if list(x.shape) != shape:
        if x.numel() != int(np.prod(shape)):
            raise WorkbenchError(f"{name} examples are {list(x.shape)} but the model takes {shape}")
        notes.append(f"reshaped from {list(x.shape)} to {shape}")
        x = x.reshape(shape)
    mean, std = _STATS.get(name, (None, None))
    info = {"dataset": s.dataset, "split": s.split, "index": s.index, "label": s.label,
            "class_name": s.class_name,
            "normalize": f"mean {mean}, std {std}" if mean is not None else "none"}
    return x, notes, info


# --------------------------------------------------------------------------- weights


def load_weights(model: nn.Module, weights) -> dict:
    """Load a .safetensors / .pt file or a state_dict, non-strictly, and say what matched."""
    if isinstance(weights, (str, os.PathLike)):
        path = os.fspath(weights)
        if not os.path.exists(path):
            raise WorkbenchError(f"weights file {path} not found")
        try:
            if path.lower().endswith(".safetensors"):
                from safetensors.torch import load_file
                sd = load_file(path, device="cpu")
            else:
                sd = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as e:
            raise WorkbenchError(f"could not read weights from {path}: {type(e).__name__}: {e}") from None
        report = {"source": "file", "path": path}
    else:
        sd = weights
        report = {"source": "state_dict"}
    if isinstance(sd, nn.Module):
        sd = sd.state_dict()
    for key in ("state_dict", "model_state_dict", "model"):  # common checkpoint wrappers
        if isinstance(sd, Mapping) and isinstance(sd.get(key), Mapping):
            sd = sd[key]
            report["unwrapped"] = key
            break
    if not isinstance(sd, Mapping):
        raise WorkbenchError("weights should be a state_dict (a mapping of names to tensors)")
    tensors = {k: v for k, v in sd.items() if isinstance(v, torch.Tensor)}
    own = model.state_dict()
    mismatched = [{"key": k, "expected": list(own[k].shape), "got": list(v.shape)}
                  for k, v in tensors.items() if k in own and own[k].shape != v.shape]
    bad = {m["key"] for m in mismatched}
    r = model.load_state_dict({k: v for k, v in tensors.items() if k not in bad}, strict=False)
    report.update(
        loaded=sum(1 for k in tensors if k in own and k not in bad),
        missing=[k for k in r.missing_keys if k not in bad],
        unexpected=list(r.unexpected_keys) + sorted(str(k) for k in sd if k not in tensors),
        mismatched=mismatched,
    )
    return report


# --------------------------------------------------------------------------- probe


def probe(code: str, *, class_name: str | None = None, input_shape=None, filename: str = "model.py",
          weights=None, seed: int = 0, digit: int | None = None, image=None,
          sample: torch.Tensor | np.ndarray | str | None = None,
          sample_note: str | list[str] | None = None, sample_info: dict | None = None,
          normalize="auto", max_channels: int = 16, max_hw: int = 64,
          max_vector: int = 4096, max_bytes: int | None = DEFAULT_MAX_BYTES) -> dict:
    """Run the model in `code` on one probe input and return activations as JSON-able data.

    weights: None (random init, seeded), a .safetensors/.pt path, or a state_dict.
    Input: `sample` (model-ready tensor, e.g. a dataset sample, or a dataset spec such as
    "mnist:123", see load_sample), else `image` (path), else synthetic `digit` (default 7;
    noise for non-image inputs). See make_input.
    With several forward() inputs these go to the first float one (a dataset spec is loaded
    in that input's shape; `sample` may also be a dict of tensors by input name); the others
    get noise, token ids or a bool mask, and the report lists every one under "inputs"
    ("input" stays the main one's).
    max_bytes: size budget for the whole report as compact JSON (None or 0: no budget).
    Over it, the report is shrunk step by step; see fit_budget.
    """
    clock = time.perf_counter
    t_start = clock()
    timings: dict[str, float] = {}

    def lap(name, since):
        timings[name] = round((clock() - since) * 1000, 2)
        return clock()

    p = Parsed(code, class_name)
    inputs = resolve_inputs(p, input_shape)
    shape = inputs[0].shape if inputs else ()
    # The digit, image or sample goes to the first float input (the first input if none is float).
    main = next((i for i in inputs if i.dtype.is_floating_point), inputs[0] if inputs else None)
    if isinstance(sample, str):  # a dataset spec such as "mnist:123", in the main input's shape
        if main is None:
            raise WorkbenchError("forward() takes no input to feed the sample to")
        sample, notes, info = load_sample(sample, main.shape)
        sample_note = notes + ([sample_note] if isinstance(sample_note, str) else list(sample_note or []))
        sample_info = {**info, **(sample_info or {})}
    names, codes = {}, {}
    for st in p.forward_lines():
        line = p.line(st)
        names[line] = assigned_names(st)
        raw, c = p.lines[line - 1], st.trailing_whitespace.comment
        codes[line] = (raw[: raw.rfind(c.value)] if c is not None and c.value in raw else raw).strip()
    caps = {"max_channels": max_channels, "max_hw": max_hw, "max_vector": max_vector}
    res: dict = {
        "format": FORMAT, "class": p.class_name, "file": filename, "input_shape": list(shape),
        "output_shape": None, "seed": seed, "caps": caps, "weights": None, "input": None,
        "inputs": [], "steps": [], "tensors": {}, "params": [], "output": None, "prediction": None,
        "capped": [], "error": None, "timings_ms": timings,
    }

    tensors = res["tensors"]
    seen: dict[tuple[int, int], str] = {}
    alive: list[torch.Tensor] = []  # keeps recorded tensors alive so their id() stays unique
    encode_time = [0.0]

    def put(v):
        """Record a value: tensor -> id ("t3"), tuple/list -> list, anything else -> None."""
        if isinstance(v, (tuple, list)):
            return [put(e) for e in v]
        if not isinstance(v, torch.Tensor):
            return None
        key = (id(v), v._version)
        tid = seen.get(key)
        if tid is None:
            t0 = clock()
            tid = seen[key] = f"t{len(tensors)}"
            alive.append(v)
            tensors[tid] = {"id": tid, **encode_tensor(v[0] if v.dim() else v, **caps)}
            encode_time[0] += clock() - t0
        return tid

    steps = res["steps"]
    line_calls: Counter = Counter()
    mod_calls: Counter = Counter()
    first: dict[tuple, dict] = {}
    pending: dict[str, list] = {}

    def rec(line, *vals):
        line_calls[line] += 1
        if line_calls[line] > 1:
            return
        nm = names.get(line, [])
        if len(nm) != len(vals):
            nm = [f"value{i}" for i in range(len(vals))]
        step = {"kind": "line", "line": line, "code": codes.get(line, ""),
                "values": {n: put(v) for n, v in zip(nm, vals)}}
        first[("line", line)] = step
        steps.append(step)

    def ret(line, val):
        line_calls[line] += 1
        if line_calls[line] == 1:
            step = {"kind": "line", "line": line, "code": codes.get(line, ""),
                    "values": {"return": put(val)}}
            first[("line", line)] = step
            steps.append(step)
        return val

    # ---- build
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = build_model(p, filename, rec, ret)
    except Exception as exc:
        res["error"] = error_info(exc, filename)
        timings["total"] = round((clock() - t_start) * 1000, 2)
        return res
    model.eval()
    t = lap("build", t_start)

    res["weights"] = {"source": "random", "seed": seed}
    if weights is not None:
        res["weights"] = {**load_weights(model, weights), "seed": seed}
    t = lap("weights", t)

    pdtype = next((q.dtype for q in model.parameters() if q.is_floating_point()), torch.float32)
    vocab = [m.num_embeddings for m in model.modules() if isinstance(m, (nn.Embedding, nn.EmbeddingBag))]
    # The main input gets the digit, image or sample; a dict `sample` gives inputs by name.
    # The other inputs get noise, token ids or a mask.
    made: dict[str, tuple[torch.Tensor, dict]] = {}
    for k, inp in enumerate(inputs):
        # float inputs follow the weights' dtype; token ids stay below the smallest vocabulary
        dtype = pdtype if inp.dtype.is_floating_point else inp.dtype
        mine = inp is main
        if isinstance(sample, Mapping):
            s = sample.get(inp.name)
        else:
            s = sample if mine else None
        made[inp.name] = make_input(inp.shape, digit=digit if mine else None, image=image if mine else None,
                                    sample=s, sample_note=sample_note if s is not None else None,
                                    sample_info=sample_info if mine and not isinstance(sample, Mapping) else None,
                                    seed=seed + k, normalize=normalize, dtype=dtype, high=min(vocab or [2]))
    if isinstance(sample, Mapping):
        unknown = set(sample) - set(made)
        if unknown:
            raise WorkbenchError(f"sample has no forward() input called {', '.join(sorted(unknown))} "
                                 f"(inputs: {', '.join(made)})")
    info = made[main.name][1] if main is not None else {"notes": []}
    t = lap("input", t)

    # ---- hooks
    def pre(path, mod, args):
        if mod_calls[path] == 0 and path not in pending:
            pending[path] = [put(a) for a in args if isinstance(a, torch.Tensor)]

    def post(path, mod, args, out):
        mod_calls[path] += 1
        if mod_calls[path] > 1:
            return
        o = put(out)
        step = {"kind": "module", "path": path, "type": type(mod).__name__,
                "leaf": not any(True for _ in mod.children()),
                "inputs": pending.pop(path, []),
                "outputs": [o] if isinstance(o, str) else _flat(o)}
        first[("module", path)] = step
        steps.append(step)

    handles = []
    for path, mod in model.named_modules():
        if path:
            handles.append(mod.register_forward_pre_hook(partial(pre, path)))
            handles.append(mod.register_forward_hook(partial(post, path)))

    for inp in inputs:
        xi, ii = made[inp.name]
        ii["tensor"] = put(xi)
        res["inputs"].append({"name": inp.name, "shape": list(inp.shape),
                              "dtype": str(xi.dtype).replace("torch.", ""), **ii})
    res["input"] = info  # the main input's, for single-input clients
    steps.append({"kind": "input", "values": {inp.name: made[inp.name][1]["tensor"] for inp in inputs}})
    encode_time[0] = 0.0  # the input's own encoding counts as input prep, not forward
    t = clock()
    out = None
    args, kwargs = call_args(inputs, lambda i: made[i.name][0])
    try:
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            out = model(*args, **kwargs)
    except Exception as exc:
        res["error"] = error_info(exc, filename)
    finally:
        for h in handles:
            h.remove()
    elapsed = clock() - t
    timings["encode"] = round(encode_time[0] * 1000, 2)
    timings["forward"] = round((elapsed - encode_time[0]) * 1000, 2)
    t = clock()

    for (kind, key), step in first.items():
        n = (line_calls if kind == "line" else mod_calls)[key]
        if n > 1:
            step["calls"] = n  # only the first call is recorded
    if out is not None:
        o = put(out)
        res["output"] = o
        res["output_shape"] = tensors[o]["shape"] if isinstance(o, str) else None
        res["prediction"] = _predict(out)

    # ---- weights to draw
    for path, mod in model.named_modules():
        direct = list(mod.named_parameters(recurse=False))
        if not path or not direct:
            continue
        entry = {"path": path, "type": type(mod).__name__, "params": {}}
        for name, prm in direct:
            entry["params"][name] = {"shape": list(prm.shape), "stats": stats(prm)}
        conv = isinstance(mod, nn.modules.conv._ConvNd) and not mod.transposed
        if conv and getattr(mod, "weight", None) is not None and mod.weight.dim() in (3, 4):
            entry["params"]["weight"]["kernels"] = encode_kernels(mod.weight, max_channels)
        res["params"].append(entry)

    # ---- what was capped, in words
    label = {}
    for step in steps:
        for tid in _step_tensors(step):
            label.setdefault(tid, step_label(step))
    res["capped"] = _capped(res, label)
    t = lap("params", t)
    if max_bytes and fit_budget(res, max_bytes, label):
        lap("budget", t)
    timings["total"] = round((clock() - t_start) * 1000, 2)
    return res


def _capped(res: dict, label: dict) -> list[dict]:
    capped = []
    for tid, td in res["tensors"].items():
        if td["notes"]:
            capped.append({"tensor": tid, "where": label.get(tid, tid), "notes": td["notes"]})
    for entry in res["params"]:
        k = _kernels(entry)
        if k and k["notes"]:
            capped.append({"tensor": None, "where": f"{entry['path']} kernels", "notes": k["notes"]})
    return capped


def _kernels(entry: dict) -> dict | None:
    return entry["params"]["weight"].get("kernels") if "weight" in entry["params"] else None


# --------------------------------------------------------------------------- size budget

TIMINGS_RESERVE = 256  # bytes kept free for timings_ms, which the measured size leaves out


def report_size(res: dict) -> int:
    """Bytes of a report as compact ASCII JSON (as `wb probe --json` prints it), without timings_ms."""
    return len(json.dumps({k: v for k, v in res.items() if k != "timings_ms"}, separators=(",", ":")))


def _reencode(td: dict, caps: dict) -> bool:
    """Shrink one encoded tensor's stored values to tighter caps. True if anything changed.

    Works from the stored (already capped, uint8) values: keeps an evenly spaced subset of
    the shown channels and average-pools the rest down, then quantizes again. The notes are
    rewritten as if the tensor had been encoded with these caps in the first place.
    """
    data = td.get("data")
    if data is None or td["kind"] not in ("maps", "rows", "vector"):
        return False
    keep, size, notes = _plan(td["shape"], **caps)
    v, shown = None, td.get("channels_shown")
    if keep is not None and len(keep) < len(shown):
        pos = even_indices(len(shown), len(keep))
        v, shown = decode(data)[pos], [shown[i] for i in pos]
    have = data["shape"][1:] if td["kind"] != "vector" else data["shape"]
    want = list(size) if isinstance(size, tuple) else [size]
    if size is not None and want != have:
        v = _pool(torch.from_numpy(decode(data) if v is None else v), size).numpy()
    if v is None:
        return False
    td["data"] = quantize(v)
    if "channels_shown" in td:
        td["channels_shown"] = shown
    td["notes"] = notes
    return True


def _shrink_kernels(k: dict, max_channels: int) -> bool:
    so, si = k["channels_shown"], k["in_channels_shown"]
    po, pi = even_indices(len(so), max_channels), even_indices(len(si), max_channels)
    if len(po) == len(so) and len(pi) == len(si):
        return False
    k["data"] = quantize(decode(k["data"])[po][:, pi])
    k["channels_shown"], k["in_channels_shown"] = [so[i] for i in po], [si[i] for i in pi]
    k["notes"] = _kernel_notes(k["channels_total"], k["in_channels_total"],
                               k["channels_shown"], k["in_channels_shown"])
    return True


def _nth(n: int) -> str:
    """2 -> "2nd", 4 -> "4th", 32 -> "32nd"."""
    end = "th" if n % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{end}"


def fit_budget(res: dict, max_bytes: int, label: dict | None = None) -> bool:
    """Shrink a probe report in place until it fits in `max_bytes`. False if it already fit.

    The size is `report_size` (compact JSON) plus TIMINGS_RESERVE. While the report is too
    big, these steps are taken in order, each only if still needed:

    1. at most 8 channels per tensor (and per conv kernel);
    2. maps to at most 32 px, vectors and rows to at most 1024 values;
    3. values seen only on forward() lines (not a layer's output) become stats-only;
    4. at most 4 channels, maps to 16 px, vectors to 256 values;
    5. conv kernels dropped (what each layer sees matters more than its weights);
    6. values for every 2nd layer output only, then every 4th, 8th, ..., then none;
    7. the inputs' and the output's values dropped too (the report may still be over).

    Caps only ever tighten (a cap already below a step's value stays). The probe inputs (all
    of them, for a multi-input model) and the model output keep their original caps and
    values until the last step. Every tensor keeps
    its health stats (over all its values) and its shape. Shrinking works on the stored
    values (no second forward pass), and the same report and budget give the same result.

    Adds res["budget"] = {max_bytes, used_bytes, over, applied (the steps taken, in words),
    shrunk ([{cap, from, to}]), dropped ([{tensor, where, why}])}. A dropped tensor has no
    "data" (nor "channels_shown"), gets "dropped": true and no cap notes; res["caps"] and the
    remaining tensors' notes and res["capped"] describe what is left.
    """
    limit = max_bytes - TIMINGS_RESERVE
    if report_size(res) <= limit:
        return False
    tensors = res["tensors"]
    if label is None:
        label = {}
        for step in res["steps"]:
            for tid in _step_tensors(step):
                label.setdefault(tid, step_label(step))
    given = [i.get("tensor") for i in res.get("inputs") or [res.get("input") or {}]]
    ends = list(dict.fromkeys(tid for tid in [*given, *_flat(res.get("output"))] if tid in tensors))
    outs = list(dict.fromkeys(tid for step in res["steps"] if step["kind"] == "module"
                              for tid in step["outputs"] if tid in tensors and tid not in ends))
    taken = set(ends) | set(outs)
    lines = [tid for tid in tensors if tid not in taken]
    requested = dict(res["caps"])
    budget = res["budget"] = {"max_bytes": max_bytes, "used_bytes": 0, "over": False,
                              "applied": [], "shrunk": [], "dropped": []}

    def shrink(**tighter) -> bool:
        caps = res["caps"]
        old = dict(caps)
        caps.update({k: min(caps[k], v) for k, v in tighter.items()})
        changed = 0
        if caps != old:
            for tid, td in tensors.items():
                if tid not in ends:
                    changed += _reencode(td, caps)
            for entry in res["params"]:
                k = _kernels(entry)
                if k:
                    changed += _shrink_kernels(k, caps["max_channels"])
        if not changed:  # no tensor is affected by these caps: leave them as they were
            caps.update(old)
            return False
        budget["shrunk"] = [{"cap": k, "from": requested[k], "to": caps[k]}
                            for k in requested if caps[k] != requested[k]]
        return True

    def drop(tids, why) -> bool:
        n = 0
        for tid in tids:
            td = tensors[tid]
            if "data" in td:
                del td["data"]
                td.pop("channels_shown", None)
                td["notes"] = []
                td["dropped"] = True
                budget["dropped"].append({"tensor": tid, "where": label.get(tid, tid), "why": why})
                n += 1
        return n > 0

    def drop_kernels() -> bool:
        n = 0
        for entry in res["params"]:
            if _kernels(entry):
                del entry["params"]["weight"]["kernels"]
                budget["dropped"].append({"tensor": None, "where": f"{entry['path']} kernels",
                                          "why": "kernels"})
                n += 1
        return n > 0

    def thin(every: int) -> bool:
        return drop([tid for i, tid in enumerate(outs) if i % every], "layer output")

    steps = [
        ("at most 8 channels per tensor", lambda: shrink(max_channels=8)),
        ("maps ≤ 32 px, vectors ≤ 1024 values", lambda: shrink(max_hw=32, max_vector=1024)),
        ("forward-line values: stats only", lambda: drop(lines, "line value")),
        ("at most 4 channels, maps ≤ 16 px, vectors ≤ 256 values",
         lambda: shrink(max_channels=4, max_hw=16, max_vector=256)),
        ("conv kernels dropped", drop_kernels),
    ]
    every = 2
    while every < len(outs):
        steps.append((f"values for every {_nth(every)} layer output only", partial(thin, every)))
        every *= 2
    steps += [("layer outputs: stats only", lambda: drop(outs, "layer output")),
              ("input and output: stats only", lambda: drop(ends, "input or output"))]

    def measure() -> int:
        res["capped"] = _capped(res, label)
        budget["used_bytes"] = report_size(res)
        budget["used_bytes"] = report_size(res)  # now counting its own digits
        return budget["used_bytes"]

    for text, step in steps:
        if step():
            budget["applied"].append(text)
            if measure() <= limit:
                break
    else:
        budget["over"] = True
        measure()
    return True


def _flat(v) -> list[str]:
    if isinstance(v, str):
        return [v]
    if isinstance(v, list):
        return [x for e in v for x in _flat(e)]
    return []


def _step_tensors(step: dict) -> list[str]:
    if step["kind"] == "module":
        return step["outputs"]
    return [x for v in step["values"].values() for x in _flat(v)]


def step_label(step: dict) -> str:
    if step["kind"] == "module":
        return f"{step['path']} ({step['type']})"
    if step["kind"] == "line":
        return f"line {step['line']}: {step['code']}"
    return "input"


def _predict(out) -> dict | None:
    """Softmax top-5 when the output is one vector of class scores per sample."""
    if not (isinstance(out, torch.Tensor) and out.is_floating_point() and out.dim() == 2
            and out.shape[0] == 1 and out.shape[1] >= 2 and torch.isfinite(out).all()):
        return None
    logits = out[0].double()
    probs = torch.softmax(logits, 0)
    k = min(5, logits.numel())
    top = torch.topk(probs, k)
    return {"classes": logits.numel(),
            "top": [{"class": int(i), "prob": _g6(probs[i]), "logit": _g6(logits[i])}
                    for i in top.indices.tolist()]}
