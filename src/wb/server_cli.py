"""`wb serve` argument parsing, kept apart from server.py so the CLI starts without torch."""
from __future__ import annotations


def register(subparsers, common_parent):
    parser = subparsers.add_parser("serve", parents=[common_parent], help="serve the workbench API")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--open", action="store_true", help="open the front end in a browser")
    parser.add_argument("--static", metavar="DIR", help="serve a front end from this folder")
    parser.add_argument("--no-token", action="store_true", help="allow writes and live access without a token")
    parser.set_defaults(func=_serve)


def _serve(args):
    from .server import serve  # imports the engine (torch, libcst) only when actually serving

    return serve(args)
