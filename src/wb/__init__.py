"""PyTorch workbench: your model.py, made visible.

The .py file is the source of truth. This package reads it (layers, shapes, line
numbers) and makes small, exact edits to it (set an argument, add/remove/rename a
layer) with the knock-on changes (the "ripple") written for you.
"""
from .describe import describe
from .edits import EditResult, Note, insert_layer, remove_layer, rename_layer, set_arg
from .source import Parsed, WorkbenchError
from .trace import trace
from .data import get_dataset, sample
from .runs import Run, RunStore, finish, init, log
from .train import TrainConfig, train

__all__ = ["describe", "set_arg", "insert_layer", "remove_layer", "rename_layer", "EditResult",
           "Note", "Parsed", "WorkbenchError", "trace",
           "get_dataset", "sample", "Run", "RunStore", "init", "log", "finish", "TrainConfig", "train"]
__version__ = "0.0.1"
