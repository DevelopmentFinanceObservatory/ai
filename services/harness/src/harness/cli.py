"""The `harness-server` console script.

Import `harness.server` only inside `main`. A process `multiprocessing` spawns, such as
presentation-mcp's chart worker, runs the parent's `__main__` again, and a top-level import would
load the whole harness into it.
"""

from __future__ import annotations


def main() -> None:
    from harness.server import main as serve  # noqa: PLC0415 - kept out of spawned workers

    serve()
