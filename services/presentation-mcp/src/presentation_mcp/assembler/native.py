"""Lossless translation of catalogue charts to the native component contract, for a create
(`chart_create`) and for a revise (`component_patch`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import httpx2
from common.apis.components import COMPONENT_ID, DATASET_ID, VERSION_ID, chart_projection

from presentation_mcp.assembler.errors import PlatformError

CHART_KINDS = {
    "line_chart": "line",
    "bar_chart": "bar",
    "table": "table",
    "stat_card": "key_number",
}


# The catalogue member each native kind draws, by the kind.
_CATALOGUE_TYPES = {
    **{kind: member for member, kind in CHART_KINDS.items()},
    "note": "note_narration",
    "source": "source_card",
}

# The members of the contract's `ComponentPatch`, which a patch may set beside a chart's
# intent fields. `select` names both the native selection and the chart's own, told apart
# by `_native_selection`.
_PATCH_MEMBERS = frozenset(
    {
        "kind",
        "view",
        "title",
        "text",
        "source",
        "items",
        "layout",
        "published",
        "listed",
        "fix",
        "require_snapshot",
    }
)
# The members of `ComponentPatch` null clears. The contract takes null for no other.
_CLEARABLE_MEMBERS = frozenset({"view", "title", "text", "layout"})
_SELECT_MEMBERS = frozenset({"series", "limit", "intent"})


def _without_nulls(fields: Mapping[str, Any]) -> dict[str, Any]:
    """`fields` less those set to null, which an intent states as no field."""
    return {key: value for key, value in fields.items() if value is not None}


def native_create(body: Mapping[str, Any]) -> dict[str, Any]:
    """A native component's create `body` as `POST /v2/components` takes it: a member set to
    null is left out, as a cleared field is."""
    return _without_nulls(body)


def _native_selection(select: object) -> bool:
    """Whether `select` is the contract's `ComponentSelect`, not a chart's own selection,
    which maps the frame's dimensions to values."""
    return isinstance(select, Mapping) and bool(select) and select.keys() <= _SELECT_MEMBERS


def _patch_refused(detail: str, pointer: str) -> PlatformError:
    return PlatformError(
        status=400,
        code="request_invalid",
        retryable=False,
        detail=detail,
        pointer=pointer,
        retry_mode="correct_and_retry",
    )


# The members of the contract's `ComponentLayoutCardRequest`. A read may state more.
_LAYOUT_MEMBERS = frozenset(
    {"place", "width", "height", "plot_ratio", "bar_pitch", "rows_shown", "spare_height"}
)
_LAYOUT_PLACES = frozenset({"new_line", "beside", "below"})


def carried_layout(
    component: Mapping[str, Any], items: Sequence[object]
) -> list[dict[str, Any]] | None:
    """The layout of the page `component` for its new `items`, `None` when it has none.

    The platform removes a page's layout when a patch changes its items and states no
    layout, so the patch carries the stored one. A card the page keeps keeps its size, and
    its place while it follows the card it followed before. Any other card starts a line,
    and a new card is as wide as the page's widest.
    """
    layout, stored = component.get("layout"), component.get("items")
    if not layout or not stored or len(layout) != len(stored):
        return None
    ids = [item["id"] if isinstance(item, Mapping) else item for item in stored]
    cards = {
        item: ({k: v for k, v in card.items() if k in _LAYOUT_MEMBERS}, before)
        for item, card, before in zip(ids, layout, [None, *ids], strict=False)
    }
    new_card = {"width": max(card["width"] for card in layout)}
    carried = []
    for item, before in zip(items, [None, *items], strict=False):
        card, followed = cards.get(item, (new_card, None))
        stands = before == followed and card.get("place") in _LAYOUT_PLACES
        carried.append({**card, "place": card["place"] if stands else "new_line"})
    return carried


def page_unread(exc: PlatformError) -> PlatformError:
    """The refusal of a change to a page's items when its read failed with `exc`, which
    another attempt may pass."""
    return PlatformError(
        status=exc.status,
        code=None,
        retryable=True,
        detail=(
            "Nothing was changed. The page could not be read, and changing its items "
            "without that read would remove the layout its author gave it. Asking again "
            "may work."
        ),
        retry_after_s=exc.retry_after_s,
    )


def changes_intent(patch: Mapping[str, Any]) -> bool:
    """Whether `patch` changes a field of a chart's stored intent, which it merges into
    (`component_patch`). A title, a text, a member of `ComponentPatch` and a whole native
    `select` alone replace what is stored, so they need no read of it."""
    fields = patch.keys() - _PATCH_MEMBERS - {"type", "frame_ref"}
    return bool(fields) and not (fields == {"select"} and _native_selection(patch["select"]))


def component_patch(
    patch: Mapping[str, Any], *, kind: object, stored: Mapping[str, Any] | None
) -> dict[str, Any]:
    """`patch` as the contract's `ComponentPatch` for a component of `kind`.

    The members of `ComponentPatch` go as given, less each null the contract does not take
    (`_CLEARABLE_MEMBERS`), which changes nothing. A chart's intent fields, every other
    field, merge into `stored`, the chart's stored intent, and go as a whole
    `select.intent`, since the platform replaces the prior one; a field set to null leaves
    the intent. `select` is sent only when the patch changes it. `stored` is `None` for a
    component that draws no catalogue chart, which takes no intent field, and for a patch
    that changes none (`changes_intent`). `kind` is `None` for a component that could not be
    read, whose type goes unchecked: no patch sends one.

    Raises:
        PlatformError: `request_invalid`, for a patch that moves the source frame or the
            component's type, or that sets an intent field the component has no intent for.
    """
    if "frame_ref" in patch:
        raise _patch_refused("An edit keeps the component's source frame.", "/frame_ref")
    if kind is not None and "type" in patch and patch["type"] != _CATALOGUE_TYPES.get(str(kind)):
        raise _patch_refused("An edit keeps the component's type.", "/type")
    fields = {key: value for key, value in patch.items() if key != "type"}
    result = {
        key: _without_nulls(value) if key == "source" and isinstance(value, Mapping) else value
        for key, value in fields.items()
        if key in _PATCH_MEMBERS and (value is not None or key in _CLEARABLE_MEMBERS)
    }
    changes = {key: value for key, value in fields.items() if key not in _PATCH_MEMBERS}
    base = stored
    if _native_selection(changes.get("select")):
        select = _without_nulls(changes.pop("select"))
        if not changes:
            return {**result, "select": select} if select else result
        if select:
            # A whole native intent with chart fields beside it: the fields change that intent.
            base = select.get("intent")
    if stored is None and changes.get("select", ...) is None:
        # With no chart drawn, `select` is the contract's member, which takes no null.
        del changes["select"]
    if not changes:
        return result
    if not isinstance(base, Mapping):
        raise _patch_refused(
            "This component holds no chart to change these fields of.",
            "/" + min(changes),
        )
    kept = {key: value for key, value in base.items() if key not in {"type", "frame_ref", "title"}}
    return {**result, "select": {"intent": _without_nulls({**kept, **changes})}}


def chart_create(intent: Mapping[str, Any]) -> dict[str, Any] | None:
    """Build the v2 request when the source has a representable dataset and version."""
    intent = _without_nulls(intent)
    kind = intent.get("type")
    frame = intent.get("frame_ref")
    if (
        kind == "note_narration"
        and len(intent) == 2
        and isinstance(text := intent.get("text"), str)
    ):
        return {"kind": "note", "text": text}
    if not isinstance(kind, str) or not isinstance(frame, Mapping):
        return None
    if kind not in CHART_KINDS and not (kind == "source_card" and len(intent) == 2):
        return None
    if (source := _dataset_source(frame)) is None:
        return None
    if kind == "source_card":
        return {"kind": "source", "source": source}
    authored = {
        key: value for key, value in intent.items() if key not in {"type", "frame_ref", "title"}
    }
    body: dict[str, Any] = {
        "kind": CHART_KINDS[kind],
        "source": source,
        "select": {"intent": authored},
    }
    if "title" in intent:
        body["title"] = intent["title"]
    return body


def _dataset_source(frame: Mapping[str, Any]) -> dict[str, str] | None:
    if frame.keys() - {"spec_id", "content_version"}:
        return None
    dataset, version = frame.get("spec_id"), frame.get("content_version")
    if not isinstance(dataset, str) or not DATASET_ID.fullmatch(dataset):
        return None
    source = {"dataset": dataset}
    if version is not None:
        if not isinstance(version, str) or not VERSION_ID.fullmatch(version):
            return None
        source["version"] = version
    return source


def response_object(response: httpx2.Response) -> dict[str, Any]:
    """Read an object without converting malformed successful replies into writes."""
    try:
        body = response.json()
    except ValueError:
        raise invalid_response() from None
    if not isinstance(body, dict):
        raise invalid_response()
    return body


def invalid_response() -> PlatformError:
    return PlatformError(
        status=502,
        code="response_invalid",
        retryable=False,
        detail="The platform returned an invalid component or dataset response.",
    )


def _caller_text(body: Mapping[str, Any], chart: Mapping[str, Any] | None) -> dict[str, Any]:
    intent = chart.get("stored_intent") if chart is not None else body
    if not isinstance(intent, Mapping):
        return {}
    result = {}
    for key in ("title", "text"):
        value = intent.get(key)
        if isinstance(value, dict):
            value = value.get("text")
        if isinstance(value, str):
            result[key] = {"origin": "caller", "text": value}
    return result


def presentation_body(
    body: dict[str, Any], *, requested_id: str | None = None, required: bool = False
) -> dict[str, Any]:
    """Keep the stored chart's renderer and metadata while carrying native handles.

    A drawn chart's `description` is carried as the platform gives it, and the member is
    absent where the platform gives none."""
    component_id = body.get("id")
    revision = body.get("revision")
    if (
        not isinstance(component_id, str)
        or not COMPONENT_ID.fullmatch(component_id)
        or (requested_id is not None and component_id != requested_id)
        or type(revision) is not int
        or revision < 1
    ):
        raise invalid_response()
    chart = chart_projection(body)
    if required and chart is None:
        raise invalid_response()
    caller_text = _caller_text(body, chart) or None
    if chart is not None:
        description = body.get("description")
        return {
            **chart,
            "component_id": component_id,
            "revision": revision,
            "warnings": body.get("warnings"),
            "caller_text": caller_text,
            **({} if description is None else {"description": description}),
        }
    return {
        "component_id": component_id,
        "revision": revision,
        "native_component": body,
        "warnings": body.get("warnings"),
        "caller_text": caller_text,
    }
