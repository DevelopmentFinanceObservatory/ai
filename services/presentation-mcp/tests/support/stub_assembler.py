"""An in-memory `Assembler` validated against a release document's `intent_schemas_tolerant` and
`minimal_intents`.

It refuses as the platform does an unknown write token (`write_refused`) and an incomplete intent. A
content-keyed create of a stored intent returns that component at revision 1, and one whose
`frame_ref` is not a whole pair is refused `frame_ref_incomplete`. It checks no binding against the
frame. A revision's envelope has its type's fixture data, whatever the intent selects.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common.mcp.refusal import RetryMode
from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match
from presentation_mcp.assembler.contract import Caller, Refusal, WriteReply
from presentation_mcp.assembler.refusals import frame_pair_required

_FIXTURES = Path(__file__).parent.parent / "fixtures"


def resolved_revision(member: str) -> dict[str, Any]:
    """A catalogue member's resolved envelope, copied verbatim from dfo-spec-kit's
    `catalogue/fixtures/<member>/` into `fixtures/resolved_revision/`.

    `<member>_composed_unit` is its `payload_composed_unit.json`. `source_card_description` is
    `source_card` with lineage alone in its provenance, the `description-source-card` vector as its
    `description`, and that description's source refs.
    """
    path = _FIXTURES / "resolved_revision" / f"{member}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_release() -> dict[str, Any]:
    return json.loads((_FIXTURES / "release.json").read_text(encoding="utf-8"))


# No schema can express this rule: a patch may not name these fields at all, same value or not. A
# different chart type or frame is a new component.
_UNEDITABLE_FIELDS = ("type", "frame_ref")

_FRAME: dict[str, Any] = {
    "spec_id": "spec_7c2f91",
    "content_version": "cv_4a91e2",
    "dimensions": {
        "statvar": ["health_oda"],
        "recipient": [
            "country/COD",
            "country/ETH",
            "country/GHA",
            "country/KEN",
            "country/MOZ",
            "country/NGA",
            "country/TZA",
            "country/UGA",
        ],
        "prices": ["constant", "current"],
    },
    "periods": ["2015", "2016", "2017", "2019", "2020", "2021", "2022", "2023", "2024"],
}


def _merge_patch(target: Any, patch: Any) -> Any:
    if not isinstance(patch, Mapping):
        return patch
    merged = dict(target) if isinstance(target, Mapping) else {}
    for field, value in patch.items():
        if value is None:
            merged.pop(field, None)
        else:
            merged[field] = _merge_patch(merged.get(field), value)
    return merged


def _not_found(missing: str) -> Refusal:
    return Refusal(
        error="not_found",
        retry=RetryMode.CORRECT_AND_RETRY,
        detail=f"{missing} is not held by this assembler.",
        fix="Use an id a previous reply returned.",
    )


@dataclass(frozen=True, kw_only=True)
class _Revision:
    revision: int
    intent: Mapping[str, Any]
    resolved_payload: Mapping[str, Any]


class StubAssembler:
    """A process-local `Assembler`. Ids and write tokens are counters, and `caller` is ignored. The
    methods never await, so no lock is needed.
    """

    def __init__(self, *, release: Mapping[str, Any] | None = None) -> None:
        self._release = dict(release) if release is not None else load_release()
        self._components: dict[str, list[_Revision]] = {}
        self._write_tokens: dict[str, str] = {}
        self._keyed: dict[str, str] = {}
        self._minted_components = 0

    async def aclose(self) -> None:
        """Does nothing."""

    def _revision(
        self, *, component_id: str, revision: int, intent: Mapping[str, Any]
    ) -> _Revision:
        frame_ref = intent.get("frame_ref")
        envelope = resolved_revision(intent["type"])
        envelope["catalog_version"] = self._release["catalog_version"]
        envelope["component_id"] = component_id
        envelope["revision"] = revision
        envelope["provenance"]["inputs"] = [dict(frame_ref)] if frame_ref else []
        if isinstance(intent.get("title"), str) and "title" in envelope["component"]:
            envelope["component"]["title"]["text"] = intent["title"]
        return _Revision(revision=revision, intent=dict(intent), resolved_payload=envelope)

    def _validate_create(self, intent: Mapping[str, Any]) -> Refusal | None:
        component_type = intent.get("type")
        minimal_intents = self._release["minimal_intents"]
        minimal = minimal_intents.get(component_type)
        if minimal is None:
            return Refusal(
                error="schema_invalid",
                retry=RetryMode.CORRECT_AND_RETRY,
                detail=f"{component_type!r} is not a known component type.",
                pointer="/type",
            )
        missing = [key for key in minimal if key not in intent]
        if missing:
            return Refusal(
                error="schema_invalid",
                retry=RetryMode.CORRECT_AND_RETRY,
                detail=f"missing {', '.join(missing)}. A minimal {component_type} looks like {minimal!r}.",
                pointer=f"/{missing[0]}",
            )
        return self._validate_bounds(component_type, intent)

    def _validate_bounds(self, component_type: str, intent: Mapping[str, Any]) -> Refusal | None:
        schema = self._release["intent_schemas_tolerant"][component_type]
        validator = Draft202012Validator(schema)
        error = best_match(validator.iter_errors(intent))
        if error is None:
            return None
        pointer = "/" + "/".join(str(part) for part in error.absolute_path)
        return Refusal(
            error="schema_invalid",
            retry=RetryMode.CORRECT_AND_RETRY,
            detail=error.message,
            pointer=pointer if pointer != "/" else None,
        )

    async def create_component(
        self,
        *,
        intent: Mapping[str, Any],
        caller: Caller,
        rebuild_lost_frames: bool = False,
        content_keyed: bool = False,
    ) -> WriteReply | Refusal:
        """The stub has every frame, so `rebuild_lost_frames` changes nothing."""
        key = None
        if content_keyed:
            frame_ref = intent.get("frame_ref")
            spec_id = frame_ref.get("spec_id") if isinstance(frame_ref, Mapping) else None
            if not (
                isinstance(frame_ref, Mapping)
                and isinstance(spec_id, str)
                and isinstance(frame_ref.get("content_version"), str)
            ):
                return frame_pair_required(spec_id if isinstance(spec_id, str) else None)
            key = json.dumps(intent, sort_keys=True, separators=(",", ":"))
            if (stored_id := self._keyed.get(key)) is not None:
                first = self._components[stored_id][0]
                return WriteReply(
                    component_id=stored_id,
                    revision=1,
                    fact_summary={},
                    resolved_payload=copy.deepcopy(first.resolved_payload),
                    write_token=self._write_tokens[stored_id],
                )
        refusal = self._validate_create(intent)
        if refusal is not None:
            return refusal
        self._minted_components += 1
        component_id = f"cmp_{self._minted_components}"
        stored = self._revision(component_id=component_id, revision=1, intent=intent)
        self._components[component_id] = [stored]
        write_token = f"cmw_{self._minted_components}"
        self._write_tokens[component_id] = write_token
        if key is not None:
            self._keyed[key] = component_id
        return WriteReply(
            component_id=component_id,
            revision=1,
            fact_summary={},
            resolved_payload=copy.deepcopy(stored.resolved_payload),
            write_token=write_token,
        )

    async def revise_component(
        self,
        *,
        component_id: str,
        patch: Mapping[str, Any],
        write_token: str,
        caller: Caller,
    ) -> WriteReply | Refusal:
        """On any refusal nothing is stored."""
        revisions = self._components.get(component_id)
        if revisions is None:
            return _not_found(f"Component {component_id!r}")
        if write_token != self._write_tokens[component_id]:
            return Refusal(
                error="write_refused",
                retry=RetryMode.DO_NOT_RETRY,
                detail="This write token does not grant writes to this component.",
                fix="Create a new component, starting from describe_component's intent.",
            )
        # Checked on the patch's keys before merging, since the merged result is legal either way.
        touched = [field for field in _UNEDITABLE_FIELDS if field in patch]
        if touched:
            return Refusal(
                error="constraint_violation",
                retry=RetryMode.CORRECT_AND_RETRY,
                detail=f"{', '.join(touched)} cannot be edited.",
                fix=(
                    "Drop the field from the patch. A different component type, "
                    "or the same component over different data, is a new component."
                ),
                pointer=f"/{touched[0]}",
            )
        current = revisions[-1]
        merged = _merge_patch(current.intent, patch)
        refusal = self._validate_bounds(merged["type"], merged)
        if refusal is not None:
            return refusal
        revision = current.revision + 1
        stored = self._revision(component_id=component_id, revision=revision, intent=merged)
        revisions.append(stored)
        changed = tuple({"field": field} for field in patch)
        return WriteReply(
            component_id=component_id,
            revision=revision,
            fact_summary={},
            changed=changed,
            resolved_payload=copy.deepcopy(stored.resolved_payload),
        )

    async def get_frame_view(
        self,
        *,
        frame_ref: Mapping[str, Any],
        dimension: str | None = None,
        query: str | None = None,
        rebuild_lost_frames: bool = False,
    ) -> Mapping[str, Any] | Refusal:
        return copy.deepcopy(_FRAME)

    async def get_component(
        self,
        *,
        component_id: str,
        revision: int | None = None,
    ) -> Mapping[str, Any] | Refusal:
        revisions = self._components.get(component_id)
        if revisions is None:
            return _not_found(f"Component {component_id!r}")
        stored = (
            revisions[-1]
            if revision is None
            else next((r for r in revisions if r.revision == revision), None)
        )
        if stored is None:
            return _not_found(f"Revision {revision} of {component_id!r}")
        return {
            "component_id": component_id,
            "revision": stored.revision,
            # A deep copy, so a caller mutating the reply cannot corrupt the history.
            "intent": copy.deepcopy(stored.intent),
            "resolved_payload": copy.deepcopy(stored.resolved_payload),
        }

    async def release(self) -> Mapping[str, Any]:
        return dict(self._release)
