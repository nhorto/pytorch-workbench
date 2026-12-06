"""Errors the user can act on. Kept dependency-free so the CLI starts fast."""


class WorkbenchError(Exception):
    """A problem the user can act on: unknown layer, bad value, unreadable file."""
