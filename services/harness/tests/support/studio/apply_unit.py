"""Builders for the Studio apply-unit tests: search stand-ins, changers and request bodies."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from common.apis.errors import LiveApisError
from common.mcp.meta_keys import SEARCH_ENVELOPE_META_KEY
from common.telemetry.mcp_middleware import WRITE_TOKEN_KEY
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.definitions.writes import unit_identity
from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES
from harness.cards.frames.provenance import CARD_LINEAGE_KEY, CardLineage, ProvenanceInput
from harness.cards.units import card as card_unit
from harness.cards.units.card import UnitCard
from harness.cards.units.moves import ChangeMove
from harness.pipeline.surface.tool_surface import ProgressCallback, ToolCallResult
from harness.turn.slots.frames import frame_id_for
from harness.wire.units import (
    CardChanges,
    PlaceOption,
    PlacesOffer,
    WindowChange,
    WindowOffer,
)
from testkit.harness.scripted_genai import text_part
from testkit.harness.scripted_tools import chart, fetch_call, make_charts_call, search_call
from testkit.harness.turn_driver import CONVERSATION

from ..resolved_revision import resolved_revision
from .studio_app import COMPONENT, VIEW, france_kenya_converted

ENVELOPE = france_kenya_converted()


SPEC = ENVELOPE["parts"][0]["spec"]["spec_id"]


REF = {"spec_id": SPEC, "content_version": "cv_" + "4" * 32}


SUMMED = {"format": "parquet", "bundle": False, "layout": "frame"} | {
    "groupby": {"by": ["time_period"], "op": "sum"}
}


CONSTANT_2023 = {"currency": "USD", "prices": "constant", "base_year": 2023}


TITLE = "France's aid to Kenya, current US dollars"


def _component(
    component_id: str,
    ref: Mapping[str, str],
    title: str,
    window: tuple[int, int] = (2015, 2023),
) -> dict[str, Any]:
    """The platform's card `component_id` on frame `ref`, titled `title`,
    drawing the years `window`."""
    component = copy.deepcopy(COMPONENT)
    component["component_id"] = component_id
    component["payload"] = resolved_revision(
        "stat_card", component_id=component_id, revision=1, frame_ref=dict(ref), title=title
    )
    component["fact_summary"]["component_id"] = component_id
    component["fact_summary"]["window"] = {"start": str(window[0]), "end": str(window[1])}
    # A stat card draws the last year of its window, as the platform's
    # assembler draws one.
    component["payload"]["component"]["period"] = str(window[1])
    component["provenance"]["inputs"] = [dict(ref)]
    return component


# The coverage entries of a France to Kenya retrieval.
RECIPIENTS = {
    "label": "financingRecipient",
    "count": 1,
    "axis": "destination",
    "noun": {"singular": "recipient country", "plural": "recipient countries"},
}


_PROVIDERS = {"label": "financingProvider", "count": 1, "axis": "origin"}


def written_component(
    component_id: str,
    ref: Mapping[str, str],
    title: str,
    window: tuple[int, int] = (2015, 2023),
    identity: Mapping[str, Any] | None = None,
    entity_labels: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """A `write_component` outcome for that card, with the lineage of the one
    `get_data` retrieval it draws, which summed the spec's StatVars and
    served `identity` when given. Its coverage names the recipients' noun
    and no provider's."""
    definition: dict[str, Any] = {"spec_id": ref["spec_id"]}
    if identity is not None:
        definition["identity"] = dict(identity)
    manifest = {
        **({"entity_labels": dict(entity_labels)} if entity_labels is not None else {}),
        "definition": definition,
        "content_version": ref["content_version"],
        "artifacts": [{"rendering": SUMMED}],
        "coverage": {"dimensions": [RECIPIENTS, _PROVIDERS]},
    }
    lineage = CardLineage(
        component_id=component_id,
        frame=(ref["spec_id"], ref["content_version"]),
        lineage=(ProvenanceInput(ref["spec_id"], ref["content_version"], manifest),),
    )
    return {
        "outcome": "ok",
        "frame_refs": [],
        "component": _component(component_id, ref, title, window),
        CARD_LINEAGE_KEY: lineage,
        WRITE_TOKEN_KEY: "cmw_" + "t" * 22,
    }


# The type of the cards these tests draw: a chart over a range of years.
TYPE = "line_chart"


def described_component(
    component_id: str, ref: Mapping[str, str], title: str, type_: str = TYPE
) -> dict[str, Any]:
    return {
        "outcome": "ok",
        "frame_refs": [],
        "component_body": {
            "component_id": component_id,
            "revision": 1,
            "stored_intent": {
                "type": type_,
                "title": title,
                "select": {"stat_var": "dcid:Aid"},
                "frame_ref": dict(ref),
            },
        },
    }


# The name of each place the fakes serve, by ref.
_PLACE_NAMES = {
    "country/KEN": "Kenya",
    "country/UGA": "Uganda",
    "country/FRA": "France",
    "country/DEU": "Germany",
}


def _part_for(identity: Mapping[str, Any], spec_id: str) -> dict[str, Any]:
    """The France to Kenya part under `identity` and `spec_id`, its places
    renamed to the ones `identity` binds on each side where it binds one other
    place, so its text and refs name the places it is asked for."""
    part = copy.deepcopy(ENVELOPE["parts"][0])
    said = json.dumps(part)
    base = {"destination": "country/KEN", "origin": "country/FRA"}
    for key, refs in (identity.get("entities") or {}).items():
        old = base.get(IDENTITY_KEY_AXES.get(key, key))
        if old is None or len(refs) != 1 or refs[0] == old or refs[0] not in _PLACE_NAMES:
            continue
        said = said.replace(old, refs[0]).replace(_PLACE_NAMES[old], _PLACE_NAMES[refs[0]])
    part = json.loads(said)
    part["spec"]["spec_id"] = spec_id
    part["spec"]["definition"] = {"schema_version": 1, "spec_id": spec_id, "identity": identity}
    return part


class Search:
    """Search's resolve: the France to Kenya part again, under the identity it
    is posted and that identity's spec_id, naming the places it binds
    (`_part_for`)."""

    def __init__(self) -> None:
        self.posted: list[dict[str, Any]] = []

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Any, on_progress: ProgressCallback | None = None
    ) -> ToolCallResult:
        del op, on_progress
        self.posted.append(dict(arguments))
        part = _part_for(arguments["identity"], arguments["spec_id"])
        envelope = {**ENVELOPE, "parts": [part]}
        return ToolCallResult(is_error=False, meta={SEARCH_ENVELOPE_META_KEY: envelope})


def first_turn() -> tuple[Any, ...]:
    return (
        search_call("aid from France to Kenya"),
        fetch_call(SPEC, stat_vars="sum"),
        make_charts_call(chart(frame_id_for(REF), type_=TYPE, title=TITLE)),
        text_part("Here is the card."),
    )


def apply_body(component_id: str, spec_id: str, unit: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": "turn.request",
        "schema_version": 1,
        "conversation_id": CONVERSATION,
        # The client's own count; the route reads no turn from it.
        "apply_unit": {"component_id": component_id, "spec_id": spec_id, "turn": 7, "unit": unit},
    }


def first_turn_results() -> list[dict[str, Any]]:
    return [
        {"outcome": "ok", "frame_refs": [REF], "summary": "fetched"},
        VIEW,
        written_component("cmp_01unit0001", REF, TITLE),
    ]


def change_body(component_id: str, spec_id: str, change: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": "turn.request",
        "schema_version": 1,
        "conversation_id": CONVERSATION,
        "apply_change": {"component_id": component_id, "spec_id": spec_id, "change": dict(change)},
    }


YEARS = {"kind": "window", "start_year": 2010, "end_year": 2024}


def _served_identity(
    identity: Mapping[str, Any], scope: Mapping[str, Any] | None
) -> dict[str, Any]:
    """The identity data-mcp serves a `get_data` of `identity`'s spec over
    `scope` under, as a recorded mint manifest states it in
    `definition.identity` (`fixtures/studio/mint_manifest_recent_years.json`): the
    spec's identity with the scope's places, window and facets bound, its
    places keyed by the frame column each role is served in. With no scope
    it is the spec's own identity."""
    served = copy.deepcopy(dict(identity))
    if not scope:
        return served
    entities = scope.get("entities") or served.get("entities") or {}
    served["entities"] = {
        card_unit.role_column(role): [ref.removeprefix("dcid:") for ref in refs]
        for role, refs in entities.items()
    }
    if "window" in scope:
        served["requested_window"] = dict(scope["window"])
    for axis, binding in (scope.get("facets") or {}).items():
        served.setdefault("facets", {})[axis] = {"state": "value", **binding}
    return served


class Changer:
    """The executor of a chain of changes on one card: each reads the card it
    is asked of, fetches a frame for each `get_data` call, and redraws the card
    as the next id, drawing the years the fetch's scope names, else the years
    the card drew.

    A fetch of a spec whose identity it knows (the first card's, or one
    `search` was posted) is served under that identity with the fetch's scope
    bound (`_served_identity`), whose spec_id it hashes to, as a recorded mint
    manifest's does, and the redrawn card's lineage states that identity. A
    fetch of any other spec is served under a spec_id of its own, with no
    identity. A fetch of a spec in `stale` is refused once as a definition
    data-mcp does not hold."""

    def __init__(self, *, rows: int = 12, search: Search | None = None) -> None:
        self.stale: set[str] = set()
        self.calls: list[dict[str, Any]] = []
        self.rows = rows
        self.drawn = 1
        self.title = TITLE
        self.type = TYPE
        self.window = (2015, 2023)
        self.search = search
        # The identity each served spec_id hashes from, by spec_id.
        self.served: dict[str, dict[str, Any]] = {}
        # The spec_id of each frame a card was redrawn on, in order.
        self.redrawn: list[str] = []

    def _identity(self, spec_id: str) -> Mapping[str, Any] | None:
        if spec_id == SPEC:
            return BASE_IDENTITY
        posted = [p for p in (self.search.posted if self.search else ()) if p["spec_id"] == spec_id]
        return posted[-1]["identity"] if posted else None

    async def __call__(self, *, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.calls.append({"tool": tool, "args": args})
        if tool == "describe_component":
            return described_component(args["component_id"], REF, self.title, self.type)
        if tool == "describe_frame":
            return VIEW
        if tool == "get_data" and args["spec_id"] in self.stale:
            self.stale.discard(args["spec_id"])
            return {
                "outcome": "refused",
                "refusal": {"code": "definition_not_held", "message": "not held"},
            }
        if tool == "get_data":
            window = (args.get("scope") or {}).get("window")
            if window is not None:
                self.window = (window["start_year"], window["end_year"])
            known = self._identity(args["spec_id"])
            if known is not None:
                served = _served_identity(known, args.get("scope"))
                spec_id = spec_id_for(canonicalize(served))
                self.served[spec_id] = served
            else:
                digest = hashlib.sha1(json.dumps(args, sort_keys=True).encode()).hexdigest()
                spec_id = "spec_" + digest[:32]
            ref = {"spec_id": spec_id, "content_version": "cv_" + "5" * 32}
            return {"outcome": "ok", "frame_refs": [ref], "summary": "ok", "rows": self.rows}
        assert tool == "write_component"
        self.drawn += 1
        self.title = args["intent"]["title"]
        frame_ref = args["intent"]["frame_ref"]
        self.redrawn.append(frame_ref["spec_id"])
        return written_component(
            f"cmp_01unit{self.drawn:04d}",
            frame_ref,
            self.title,
            self.window,
            identity=self.served.get(frame_ref["spec_id"]),
        )

    def fetched(self) -> list[dict[str, Any]]:
        return [call["args"] for call in self.calls if call["tool"] == "get_data"]


def change_move(title: str, change: Any) -> ChangeMove:
    """A change of France's aid to Kenya, drawn 2015 to 2023, titled `title`."""
    block = ENVELOPE["parts"][0]["spec"]
    shown = {"destination": ["country/KEN"], "origin": ["country/FRA"]}
    card = UnitCard(spec_id=SPEC, args={"stat_vars": "sum"}, roles={"destination": False})
    offer = CardChanges(
        spec_id=SPEC,
        window=WindowOffer(start_year=2015, end_year=2023, first_year=1978, last_year=2024),
        places=[
            PlacesOffer(
                role="destination",
                multiple=False,
                chosen=[PlaceOption(id="country/KEN", label="Kenya")],
            )
        ],
    )
    if isinstance(change, WindowChange):
        scope: dict[str, Any] = {
            "window": {
                "kind": "range",
                "start_year": change.start_year,
                "end_year": change.end_year,
            }
        }
        old: tuple[str, ...] = ()
        new: tuple[str, ...] = ()
    else:
        shown["destination"] = list(change.entities)
        scope = {"entities": {role: [f"dcid:{r}" for r in refs] for role, refs in shown.items()}}
        card = replace(card, labels={"country/UGA": "Uganda"})
        old, new = ("Kenya",), ("Uganda",)
    return ChangeMove(
        "cmp_01unit0001", title, card, change, scope, "", offer, block, old=old, new=new
    )


class Places:
    """Search's options door: the places of the kind each role binds, a
    failure when `down`, or a refusal of the posted places when `refuses`."""

    def __init__(self, *, down: bool = False, refuses: bool = False) -> None:
        self.asked: list[str] = []
        self.down = down
        self.refuses = refuses

    async def __call__(
        self, *, identity: Mapping[str, Any], role: str
    ) -> tuple[tuple[tuple[str, str], ...], bool]:
        del identity
        self.asked.append(role)
        if self.down:
            raise LiveApisError(status=503, code=None, retryable=True)
        if self.refuses:
            raise LiveApisError(status=400, code="unsupported_peers_anchor_type", retryable=False)
        listed = {
            "destination": (("country/KEN", "Kenya"), ("country/UGA", "Uganda")),
            "origin": (("country/FRA", "France"), ("country/DEU", "Germany")),
        }
        return listed[role], False


UGANDA = {"kind": "places", "role": "destination", "entities": ["country/UGA"]}


BASE_IDENTITY = ENVELOPE["parts"][0]["spec"]["definition"]["identity"]


def default_series(facets: Mapping[str, Any] | None = None) -> str:
    """The series a trend fetch of the France to Kenya part over `facets`
    serves it through in constant 2023 US dollars, the default: the part's identity
    with `facets` in place of its own and the unit stated."""
    identity = dict(ENVELOPE["parts"][0]["spec"]["definition"]["identity"])
    if facets is not None:
        identity["facets"] = {
            axis: {"state": "value", "ref": facet["ref"] if isinstance(facet, Mapping) else facet}
            for axis, facet in facets.items()
        }
    series, _ = unit_identity(identity, CONSTANT_2023)
    return series
