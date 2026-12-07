"""The ids a call hands later calls, read from machine handles before text.

Each tool's handles come from `_meta`: `get_data`'s frame pair
(`FRAME_REF_META_KEY`), each `run_steps` step's handle (`STEPS_META_KEY`) and a chart's
`{component_id, revision}` (`COMPONENT_META_KEY`). The public `search` loses its envelope
at the parent, so its `spec_` ids come from the digest text, and a chart's write token,
which no `_meta` key carries to a client, from the first line of its answer.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from common.mcp.meta_keys import COMPONENT_META_KEY, FRAME_REF_META_KEY, STEPS_META_KEY
from data_mcp.definitions.writes import SPEC_ID_PATTERN

from evals.model_view.record import Call, IdCheck
from evals.model_view.views import content_text

_SPEC_ID = re.compile(SPEC_ID_PATTERN.removeprefix("^").removesuffix("$"))
# A chart's answer names its write token on its first line, as `write_token=cmw_...`.
_WRITE_TOKEN = re.compile(r"\bwrite_token=(?P<token>cmw_[A-Za-z0-9_-]{1,64})")

# The handles a model must copy into a later call, checked against the text it reads.
COPIED = frozenset(
    {"spec_id", "spec_ids", "content_version", "frames", "component_id", "write_token"}
)

type Handles = dict[str, tuple[Any, str]]


def handles(call: Call) -> Handles:
    """Each handle `call`'s result offers, as `(value, source)`. A refusal offers none."""
    if call.status != "ok":
        return {}
    reader = _READERS.get(call.tool)
    return reader(call) if reader is not None else {}


def id_checks(call: Call) -> list[IdCheck]:
    """Whether each copied handle of `call` appears verbatim in its text blocks."""
    text = content_text(call)
    return [
        IdCheck(key=path, value=value, source=call.handle_sources[key], in_text=value in text)
        for key, handle in call.handles.items()
        if key in COPIED
        for path, value in _leaves(key, handle)
    ]


def _leaves(path: str, value: Any) -> list[tuple[str, str]]:
    """Each string inside `value`, with its dotted path from `path`; a list's items
    keep the path of the list."""
    if isinstance(value, Mapping):
        return [leaf for key, item in value.items() for leaf in _leaves(f"{path}.{key}", item)]
    if isinstance(value, list):
        return [leaf for item in value for leaf in _leaves(path, item)]
    return [(path, str(value))]


def _search(call: Call) -> Handles:
    ids = list(dict.fromkeys(_SPEC_ID.findall(content_text(call))))
    if not ids:
        return {}
    return {"spec_id": (ids[0], "text"), "spec_ids": (ids, "text")}


def _get_data(call: Call) -> Handles:
    frame = (call.meta or {}).get(FRAME_REF_META_KEY)
    if not isinstance(frame, Mapping):
        return {}
    spec_id, content_version = frame.get("spec_id"), frame.get("content_version")
    if not isinstance(spec_id, str) or not isinstance(content_version, str):
        return {}
    frame_ref = {"spec_id": spec_id, "content_version": content_version}
    return {
        "spec_id": (frame_ref["spec_id"], "meta"),
        "content_version": (frame_ref["content_version"], "meta"),
        "frame": (frame_ref, "meta"),
    }


def _run_steps(call: Call) -> Handles:
    found: Handles = {}
    steps = (call.meta or {}).get(STEPS_META_KEY)
    if not isinstance(steps, list):
        return found
    found["steps"] = (steps, "meta")
    handles_ = [
        (step["id"], step["handle"])
        for step in steps
        if isinstance(step, Mapping) and isinstance(step.get("handle"), Mapping)
    ]
    frames = {id_: dict(handle) for id_, handle in handles_ if "spec_id" in handle}
    if frames:
        found["frames"] = (frames, "meta")
    components = [handle for _, handle in handles_ if "component_id" in handle]
    if components:
        found["component_id"] = (components[-1]["component_id"], "meta")
    found.update(_write_token(call))
    return found


def _component(call: Call) -> Handles:
    found: Handles = {}
    component = (call.meta or {}).get(COMPONENT_META_KEY)
    if isinstance(component, Mapping) and isinstance(component.get("component_id"), str):
        found["component_id"] = (component["component_id"], "meta")
    found.update(_write_token(call))
    return found


def _write_token(call: Call) -> Handles:
    match = _WRITE_TOKEN.search(content_text(call))
    return {"write_token": (match["token"], "text")} if match else {}


_READERS: dict[str, Callable[[Call], Handles]] = {
    "search": _search,
    "get_data": _get_data,
    "run_steps": _run_steps,
    "chart": _component,
}
