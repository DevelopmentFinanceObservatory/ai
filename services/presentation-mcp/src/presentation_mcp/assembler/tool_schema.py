"""The published tool schemas, assembled from the platform's release document. The platform defines
what a partial patch may look like, so nothing is derived here.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from common.apis.components import COMPONENT_ID_RE

_INTENT_DESCRIPTION = (
    "Omit component_id to create a new component: intent must then be a complete "
    "member. line_chart, stat_card, bar_chart, and table require type, frame_ref, "
    "and select, with optional window or title. note_narration requires type and "
    "text. source_card requires type and frame_ref, not select. "
    "Pass component_id to edit that component: intent is then a partial patch, "
    "holding only the fields being changed. Each top-level field the patch names "
    "replaces the stored one whole, objects and arrays included, and setting a "
    "field to null clears it. fact_summary.change in the reply populates only for a stat_card "
    "intent that authors a change object with a basis. line_chart, bar_chart, "
    "table, note_narration, and source_card carry no change property, whatever "
    "the intent sends."
)

_COMPONENT_ID_DESCRIPTION = (
    "Omit to create a new component. Pass the id a previous write_component "
    "reply returned to edit that component. The id is the only way back to a component: keep it, and reuse it to revise or "
    "describe the component."
)

_INCLUDE_PROJECTION_DESCRIPTION = (
    "Whether the reply leads with a summary of the component's values. "
    "auto sends it on a create and on an edit, except an edit whose patch "
    "changes only title, scale, or range, which gets one line naming what "
    "changed. full sends what auto sends. none leaves it out, and withholds "
    "the chart image from a client that cannot draw the view."
)

_FRAME_REF_DESCRIPTION = (
    "A frame_ref is the spec_id and content_version pair a data tool's reply "
    "returned. Do not invent one. Any caller holding a frame_ref can use it, "
    "whichever caller minted it. A frame_ref whose spec_id starts with ops_ "
    "and whose content_version starts with ocv_ names an Analysis Toolkit "
    "result, and is presentable like any other frame_ref."
)

# Added only where `content_version` is optional.
_BARE_SPEC_ID_SENTENCE = "Leave content_version out to pass a spec_id and have the server fetch it."

# The public server forces it on. The harness leaves it unset, so that a lost frame reaches it as
# `frame_unavailable`, which its replay answers.
REBUILD_LOST_FRAMES = "rebuild_lost_frames"
_REBUILD_LOST_FRAMES_DESCRIPTION = (
    "True rebuilds a lost frame: spec_ at its current version in the same rendering, "
    "ops_ from its recipe."
)

_DESCRIBE_COMPONENT_ID_DESCRIPTION = (
    "The id a previous write_component reply returned. The id is the only way back to a component."
)

_DESCRIBE_REVISION_DESCRIPTION = (
    "The revision count a previous write_component reply returned. Omit for the current revision."
)

_NATIVE_KIND_DESCRIPTION = (
    "What the component is. A citation makes the dataset version it cites permanent, and "
    "deleting the citation does not undo that."
)

_DESCRIBE_INCLUDE_PROJECTION_DESCRIPTION = (
    "Whether the reply leads with a summary of the component's values. "
    "auto and full send it; none leaves it out."
)

_DESCRIBE_ATTACH_IMAGE_DESCRIPTION = (
    "Whether a client that does not draw views also gets the chart as a PNG, as a "
    "write_component reply does."
)

# The tool argument of each query parameter sent to dfo-apis, so that a problem names the argument a
# caller corrects. Every parameter a call sends must have a row.
ARGUMENT_OF_PARAMETER: Mapping[str, str] = MappingProxyType(
    {"dimension": "dimension", "q": "query", "revision": "revision"}
)

# Keep in step with apis' presentation path-parameter checks.
COMPONENT_ID_REGEX = r"^cmp_[A-Za-z0-9_-]{1,64}$"
WRITE_TOKEN_REGEX = r"^cmw_[A-Za-z0-9_-]{1,64}$"
SPEC_ID_REGEX = r"^(?:spec|ops)_[a-z0-9]{1,64}$"
CONTENT_VERSION_REGEX = r"^(?:cv|ocv)_[a-z0-9]{1,64}$"

_MEMBER_HOUSEKEEPING = ("$defs", "$schema", "$id")


def _shared_defs(members: Mapping[str, Mapping[str, Any]]) -> Mapping[str, Any]:
    """The one `$defs` map every member schema has. Raises `ValueError` when two differ, since the
    copies must be identical.
    """
    names = iter(members)
    first_name = next(names)
    first_defs = members[first_name]["$defs"]
    for name in names:
        defs = members[name]["$defs"]
        if defs != first_defs:
            msg = f"$defs for {name!r} differs from {first_name!r}; the release document is inconsistent"
            raise ValueError(msg)
    return first_defs


def _strip_member(schema: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in schema.items() if k not in _MEMBER_HOUSEKEEPING}


def _collect_refs(node: Any, defs: Mapping[str, Any], collected: set[str]) -> None:
    """Add every `#/$defs/<name>` reachable from `node` to `collected`, through the defs themselves
    too.
    """
    if isinstance(node, Mapping):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            name = ref.removeprefix("#/$defs/")
            if name not in collected:
                collected.add(name)
                _collect_refs(defs[name], defs, collected)
        for value in node.values():
            _collect_refs(value, defs, collected)
    elif isinstance(node, list):
        for item in node:
            _collect_refs(item, defs, collected)


def _reachable_defs(branches: list[dict[str, Any]], defs: Mapping[str, Any]) -> dict[str, Any]:
    reachable: set[str] = set()
    for branch in branches:
        _collect_refs(branch, defs, reachable)
    return {name: defs[name] for name in sorted(reachable)}


_COMPONENT_PATTERN = f"^(?:{COMPONENT_ID_REGEX[1:-1]}|{COMPONENT_ID_RE})$"


def write_component_schema(*, release: Mapping[str, Any]) -> dict[str, Any]:
    members = release["intent_schemas_tolerant"]
    defs = _shared_defs(members)
    branches = [_strip_member(schema) for schema in members.values()]
    reachable_defs = _reachable_defs(branches, defs)
    if "frame_ref" in reachable_defs:
        reachable_defs["frame_ref"] = {
            **reachable_defs["frame_ref"],
            "description": f"{_FRAME_REF_DESCRIPTION} {_BARE_SPEC_ID_SENTENCE}",
            "required": ["spec_id"],
        }
    branches.append(
        {
            "type": "object",
            "properties": {
                "kind": {
                    "description": _NATIVE_KIND_DESCRIPTION,
                    "enum": [
                        "line",
                        "bar",
                        "table",
                        "key_number",
                        "note",
                        "source",
                        "page",
                        "citation",
                    ],
                },
                "source": {"type": "object"},
                "title": {"type": ["string", "null"], "maxLength": 120},
                "text": {"type": ["string", "null"], "maxLength": 1000},
                "select": {"type": "object"},
                "items": {"type": "array", "maxItems": 24},
                "published": {"type": "boolean"},
                "fix": {"const": True},
            },
            "additionalProperties": False,
        }
    )
    return {
        "type": "object",
        "properties": {
            "intent": {
                "description": f"{_INTENT_DESCRIPTION} A native component uses kind and source. Native edits "
                "use the active owner credential.",
                "anyOf": branches,
            },
            "component_id": {
                "type": "string",
                "minLength": 1,
                "pattern": _COMPONENT_PATTERN,
                "description": _COMPONENT_ID_DESCRIPTION,
            },
            "write_token": {
                "type": "string",
                "pattern": WRITE_TOKEN_REGEX,
                "description": "The token required for an edit of a legacy cmp_ component.",
            },
            "include_projection": {
                "type": "string",
                "enum": ["auto", "full", "none"],
                "default": "auto",
                "description": _INCLUDE_PROJECTION_DESCRIPTION,
            },
            REBUILD_LOST_FRAMES: {
                "type": "boolean",
                "default": False,
                "description": f"{_REBUILD_LOST_FRAMES_DESCRIPTION} An edit ignores it.",
            },
        },
        "required": ["intent"],
        "additionalProperties": False,
        "$defs": reachable_defs,
    }


def describe_frame_schema(*, release: Mapping[str, Any]) -> dict[str, Any]:
    """Only `spec_id` is required in `frame_ref`, since a `spec_` id alone reads the frame's newest
    version.
    """
    defs = _shared_defs(release["intent_schemas_tolerant"])
    frame_ref = dict(defs["frame_ref"])
    properties = frame_ref["properties"]
    frame_ref["properties"] = {
        **properties,
        "spec_id": {**properties["spec_id"], "pattern": SPEC_ID_REGEX},
        "content_version": {
            **properties["content_version"],
            "pattern": CONTENT_VERSION_REGEX,
        },
    }
    frame_ref["description"] = f"{_FRAME_REF_DESCRIPTION} {_BARE_SPEC_ID_SENTENCE}"
    frame_ref["required"] = ["spec_id"]
    return {
        "type": "object",
        "properties": {
            "frame_ref": frame_ref,
            "dimension": {
                "type": "string",
                "description": "Narrow the view to this one dimension's values.",
            },
            "query": {
                "type": "string",
                "description": "Keep only dimension values containing this text.",
            },
            REBUILD_LOST_FRAMES: {
                "type": "boolean",
                "default": False,
                "description": _REBUILD_LOST_FRAMES_DESCRIPTION,
            },
        },
        "required": ["frame_ref"],
        "additionalProperties": False,
    }


def describe_component_schema() -> dict[str, Any]:
    """The bounds here only document: FastMCP parses arguments against the tool's permissive
    signature, and the client refuses a bad component id.
    """
    return {
        "type": "object",
        "properties": {
            "component_id": {
                "type": "string",
                "minLength": 1,
                "pattern": _COMPONENT_PATTERN,
                "description": _DESCRIBE_COMPONENT_ID_DESCRIPTION,
            },
            "revision": {
                "type": "integer",
                "minimum": 1,
                "description": _DESCRIBE_REVISION_DESCRIPTION,
            },
            "include_projection": {
                "type": "string",
                "enum": ["auto", "full", "none"],
                "default": "auto",
                "description": _DESCRIBE_INCLUDE_PROJECTION_DESCRIPTION,
            },
            "attach_image": {
                "type": "boolean",
                "default": False,
                "description": _DESCRIBE_ATTACH_IMAGE_DESCRIPTION,
            },
        },
        "required": ["component_id"],
        "additionalProperties": False,
    }
