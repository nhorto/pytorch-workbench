"""Datasets for the built-in trainer, without torchvision.

    get_dataset("mnist", "train")   # 55,000 images, normalized, as tensors in memory
    get_dataset("mnist", "val")     # the last 5,000 of the official training set
    get_dataset("mnist", "test")    # the official 10,000 test images
    get_dataset("fake", "train", input_shape=(1, 28, 28), num_classes=10)
    sample("mnist", 7)              # one real digit, e.g. for the probe / feature maps

MNIST (and Fashion-MNIST) are downloaded once as the original idx .gz files into
`~/.cache/wb/datasets/<name>/` (or `$WB_CACHE/<name>/`), checked against their known
size and MD5, and parsed with numpy. The `fake` dataset is seeded random images whose
labels are learnable (each class adds its own fixed pattern), for tests and offline use.
"""
from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .source import WorkbenchError

VAL_SIZE = 5000  # held out from the end of the official training set

_MIRRORS = {
    "mnist": ["https://ossci-datasets.s3.amazonaws.com/mnist/"],
    "fashion-mnist": ["http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"],
}

# file -> (size in bytes, md5); the same files torchvision uses
_FILES = {
    "mnist": {
        "train-images-idx3-ubyte.gz": (9912422, "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
        "train-labels-idx1-ubyte.gz": (28881, "d53e105ee54ea40749a09fcbcd1e9432"),
        "t10k-images-idx3-ubyte.gz": (1648877, "9fb629c4189551a2d022fa330f9573f3"),
        "t10k-labels-idx1-ubyte.gz": (4542, "ec29112dd5afa0611ce80d1b7f02629c"),
    },
    "fashion-mnist": {
        "train-images-idx3-ubyte.gz": (26421880, "8d4fb7e6c68d591d4c3dfef9ec88bf0d"),
        "train-labels-idx1-ubyte.gz": (29515, "25c81989df183df01b3e8a0aad5dffbe"),
        "t10k-images-idx3-ubyte.gz": (4422102, "bef4ecab320f06d8554ea6380940ec79"),
        "t10k-labels-idx1-ubyte.gz": (5148, "bb300cfdad3c16e7a12a480ee83cd310"),
    },
}

_STATS = {"mnist": (0.1307, 0.3081), "fashion-mnist": (0.2860, 0.3530)}
_CLASSES = {
    "mnist": [str(i) for i in range(10)],
    "fashion-mnist": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt",
                      "Sneaker", "Bag", "Ankle boot"],
}
NAMES = ("mnist", "fashion-mnist", "fake")
SPLITS = ("train", "val", "test")


@dataclass
class Dataset:
    """A whole split in memory: x is float32 [N, C, H, W] (normalized), y is int64 [N]."""
    name: str
    split: str
    x: torch.Tensor
    y: torch.Tensor
    classes: list[str]
    mean: float = 0.0
    std: float = 1.0
    raw: torch.Tensor | None = field(default=None, repr=False)  # uint8 pixels, if the data has them

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]

    @property
    def input_shape(self) -> list[int]:
        return list(self.x.shape[1:])

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def info(self) -> dict:
        return {"name": self.name, "split": self.split, "size": len(self), "input_shape": self.input_shape,
                "classes": self.classes, "mean": self.mean, "std": self.std}


@dataclass
class Sample:
    """One example. `x` is the model input without the batch dim; to_dict() is JSON-able."""
    dataset: str
    split: str
    index: int
    x: torch.Tensor
    label: int
    class_name: str
    pixels: list | None  # raw uint8 image as nested lists [H][W] (or [C][H][W]), for display

    def to_dict(self) -> dict:
        return {"dataset": self.dataset, "split": self.split, "index": self.index, "label": self.label,
                "class_name": self.class_name, "shape": list(self.x.shape), "pixels": self.pixels}


# --------------------------------------------------------------------------- cache + download


def cache_dir() -> Path:
    base = os.environ.get("WB_CACHE")
    return Path(base) if base else Path.home() / ".cache" / "wb" / "datasets"


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ok(path: Path, size: int | None, md5: str | None) -> bool:
    if not path.is_file():
        return False
    if size is not None and path.stat().st_size != size:
        return False
    return md5 is None or _md5(path) == md5


def download(name: str, quiet: bool = False) -> Path:
    """Fetch the dataset's files into the cache (once). Returns the folder."""
    if name not in _FILES:
        raise WorkbenchError(f"nothing to download for dataset {name!r}")
    folder = cache_dir() / name
    folder.mkdir(parents=True, exist_ok=True)
    for fname, (size, md5) in _FILES[name].items():
        dest = folder / fname
        if _ok(dest, size, md5):
            continue
        errors = []
        for mirror in _MIRRORS[name]:
            url = mirror + fname
            if not quiet:
                print(f"downloading {url}", flush=True)
            fd, tmp = tempfile.mkstemp(dir=folder, suffix=".part")
            os.close(fd)
            try:
                with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f)
                if not _ok(Path(tmp), size, md5):
                    raise WorkbenchError(f"{url}: size or checksum does not match")
                os.replace(tmp, dest)
                break
            except Exception as e:  # try the next mirror
                errors.append(f"{url}: {e}")
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
        else:
            raise WorkbenchError(f"could not download {name} ({'; '.join(errors)}). "
                                 f"You can put the original idx .gz files in {folder} yourself, "
                                 "or use --dataset fake offline.")
    return folder


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    if len(data) < 4 or data[0] != 0 or data[1] != 0 or data[2] != 0x08:
        raise WorkbenchError(f"{path} is not an idx file of unsigned bytes")
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    offset = 4 + 4 * ndim
    arr = np.frombuffer(data, dtype=np.uint8, offset=offset)
    if arr.size != int(np.prod(dims)):
        raise WorkbenchError(f"{path} is truncated")
    return arr.reshape(dims)


@lru_cache(maxsize=4)
def _load_idx_set(name: str, part: str) -> tuple[torch.Tensor, torch.Tensor]:
    folder = download(name)
    prefix = "train" if part == "train" else "t10k"
    images = _read_idx(folder / f"{prefix}-images-idx3-ubyte.gz")
    labels = _read_idx(folder / f"{prefix}-labels-idx1-ubyte.gz")
    return torch.from_numpy(images.copy()), torch.from_numpy(labels.astype(np.int64))


# --------------------------------------------------------------------------- public


def get_dataset(name: str = "mnist", split: str = "train", *, input_shape=None,
                num_classes: int | None = None, size: int | None = None, seed: int = 0) -> Dataset:
    """Load a split ("train", "val" or "test") into memory.

    For "fake", `input_shape` (without batch, default [1, 28, 28]), `num_classes` (default 10),
    `size` and `seed` shape the data; they are ignored for real datasets.
    """
    name = name.lower()
    if split not in SPLITS:
        raise WorkbenchError(f"split should be one of {', '.join(SPLITS)} (got {split!r})")
    if name == "fake":
        return _fake(split, tuple(input_shape or (1, 28, 28)), num_classes or 10, size, seed)
    if name not in _FILES:
        raise WorkbenchError(f"unknown dataset {name!r} (have: {', '.join(NAMES)})")
    images, labels = _load_idx_set(name, "test" if split == "test" else "train")
    if split == "train":
        images, labels = images[:-VAL_SIZE], labels[:-VAL_SIZE]
    elif split == "val":
        images, labels = images[-VAL_SIZE:], labels[-VAL_SIZE:]
    mean, std = _STATS[name]
    x = ((images.float() / 255.0 - mean) / std).unsqueeze(1).contiguous()
    return Dataset(name, split, x, labels.clone(), list(_CLASSES[name]), mean, std, raw=images)


_FAKE_SIZES = {"train": 512, "val": 128, "test": 128}


def _fake(split: str, shape: tuple, num_classes: int, size: int | None, seed: int) -> Dataset:
    n = size or _FAKE_SIZES[split]
    # the class patterns depend only on the seed, so every split shares them
    g = torch.Generator().manual_seed(seed)
    protos = torch.randn((num_classes, *shape), generator=g)
    g.manual_seed(seed * 1000 + 1 + SPLITS.index(split))
    y = torch.randint(0, num_classes, (n,), generator=g)
    x = torch.randn((n, *shape), generator=g) + protos[y]
    return Dataset("fake", split, x.float(), y, [str(i) for i in range(num_classes)])


def sample(name: str = "mnist", index: int = 0, split: str = "test", **fake_opts) -> Sample:
    """One example as model input plus its label and displayable pixels."""
    ds = get_dataset(name, split, **fake_opts)
    if not -len(ds) <= index < len(ds):
        raise WorkbenchError(f"{name} {split} has {len(ds)} examples; index {index} is out of range")
    index %= len(ds)
    label = int(ds.y[index])
    pixels = ds.raw[index].tolist() if ds.raw is not None else None
    return Sample(ds.name, split, index, ds.x[index].clone(), label, ds.classes[label], pixels)
