"""Loaders of the planner-entry eval modules under `evals/planner_entry`."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

EVAL_DIR = Path(__file__).resolve().parents[4] / "evals" / "planner_entry"


def load(name: str) -> ModuleType:
    # Another test file may have loaded the module already; a second copy would hold
    # classes its own annotations do not name.
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, EVAL_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


# `entry` imports these by name, so they load first.
load("attribution")
load("cells")
load("live_surface")
load("score_result")
load("house_policy")
entry = load("entry")


validate = load("validate")
