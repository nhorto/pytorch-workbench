"""PyTorch workbench: your model.py, made visible.

The .py file is the source of truth. This package reads it (layers, shapes, line
numbers) and makes small, exact edits to it (set an argument, add/remove/rename a
layer) with the knock-on changes (the "ripple") written for you.
"""
from .describe import describe
from .edits import EditResult, Note, insert_layer, remove_layer, rename_layer, set_arg
from .source import Parsed, WorkbenchError
from .trace import trace

__all__ = ["describe", "set_arg", "insert_layer", "remove_layer", "rename_layer", "EditResult",
           "Note", "Parsed", "WorkbenchError", "trace"]
__version__ = "0.0.1"
