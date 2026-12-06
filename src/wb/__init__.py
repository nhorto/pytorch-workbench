"""PyTorch workbench: your model.py, made visible.

The .py file is the source of truth. This package reads it (layers, shapes, line
numbers) and makes small, exact edits to it (set an argument, add/remove/rename a
layer) with the knock-on changes (the "ripple") written for you.
"""
import importlib

# Everything is imported on first use, so `import wb` (and the CLI) don't pay for torch up front.
_EXPORTS = {
    "describe": ".describe",
    "build_graph": ".graph",
    "EditResult": ".edits", "Note": ".edits", "insert_layer": ".edits", "remove_layer": ".edits",
    "rename_layer": ".edits", "set_arg": ".edits", "move_layer": ".edits",
    "Parsed": ".source", "WorkbenchError": ".errors",
    "trace": ".trace",
    "get_dataset": ".data", "sample": ".data",
    "Run": ".runs", "RunStore": ".runs", "finish": ".runs", "init": ".runs", "log": ".runs",
    "TrainConfig": ".train", "train": ".train",
    "probe": ".probe",
}
__all__ = list(_EXPORTS)
__version__ = "0.0.1"


def __getattr__(name):
    mod = _EXPORTS.get(name)
    if mod is None:
        raise AttributeError(f"module 'wb' has no attribute {name!r}")
    value = getattr(importlib.import_module(mod, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(list(globals()) + __all__)
