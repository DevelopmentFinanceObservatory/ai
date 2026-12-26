"""Builders for the Studio apply-unit tests: search stand-ins, changers and request bodies."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, override

import httpx2
from common.apis.edit import DatasetEdit
from common.apis.errors import LiveApisError
from common.telemetry.mcp_middleware import WRITE_TOKEN_KEY
from data_mcp.definitions.identity import canonicalize, spec_id_for
from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES
from harness.cards.frames.provenance import CARD_LINEAGE_KEY, CardLineage, ProvenanceInput
from harness.cards.units import card as card_unit
from harness.cards.units.card import UnitCard
from harness.cards.units.moves import ChangeMove
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.surface.tool_surface import ProgressCallback, ToolCallResult
from harness.plan.search.answer import spec_block_view
from harness.plan.search.dataset_definition import definition_role
from harness.plan.state.plan_slots import requested_window
from harness.turn.slots.frames import frame_id_for
from harness.wire.units import (
    CardChanges,
    PlaceOption,
    PlacesOffer,
    WindowChange,
    WindowOffer,
)
from testkit.harness.data_mcp_definitions import (
    ANSWER_PATH,
    RELEASE,
    DataMcpDefinitions,
    SearchStub,
    StubDataset,
    described_part,
    price_edit,
    recorded_import,
)
from testkit.harness.scripted_genai import text_part
from testkit.harness.scripted_tools import chart, fetch_call, make_charts_call, search_call
from testkit.harness.turn_driver import CONVERSATION
from testkit.v2_contract import dataset, dataset_created, problem_response, search_answer

from ..graph.orchestrate_ask import FK_DEFINITION
from ..pipeline.version_results import version_facts, version_result
from ..resolved_revision import resolved_revision
from .studio_app import COMPONENT, VIEW, france_kenya_converted

# The version 1 search envelope for France's aid to Kenya, which
# `tests/studio/test_full_history.py` still answers its first turn with.
ENVELOPE = france_kenya_converted()


# The identity data-mcp serves a `get_data` of France's gross disbursements to Kenya
# for bilateral ODA under, as a mint manifest states it in `definition.identity`
# (`fixtures/studio/mint_manifest_recent_years.json`).
SERVED_IDENTITY: dict[str, Any] = {
    "identity_version": "spec1",
    "shape": {
        "kind": "statvar_schema",
        "population_type": "FinancialFlow",
        "measured_property": "amount",
        "stat_type": "measuredValue",
        "measurement_qualifier": "Nominal",
    },
    "slots": [
        {"property": "dac2aAidType", "binding": {"state": "value", "ref": "DAC2aAidType206"}},
        {"property": "dacTypeOfFinance", "binding": {"state": "unbound"}},
        {"property": "financialFlowType", "binding": {"state": "value", "ref": "Disbursement"}},
        {"property": "nettingBasis", "binding": {"state": "value", "ref": "Gross"}},
    ],
    "entities": {"destination": ["country/KEN"], "origin": ["country/FRA"]},
    "requested_window": {"kind": "all"},
}


# The dataset France's aid to Kenya is: the id of the identity it is served under.
SPEC = spec_id_for(canonicalize(SERVED_IDENTITY))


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
    `get_data` retrieval it draws: a version of `ref`'s dataset, whose dimensions name
    the recipients' noun and no provider's. `identity` is the identity a scoped read
    served under, which a version result does not state, so it is not read."""
    del identity
    dimensions = [{"name": d["label"], **d} for d in (RECIPIENTS, _PROVIDERS)]
    manifest = version_result(
        version_facts(
            dataset=ref["spec_id"], version=ref["content_version"], dimensions=dimensions
        ),
        role_keys=("recipient", "donor"),
        entity_labels=entity_labels,
    )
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
    "country/TGO": "Togo",
    "country/KEN": "Kenya",
    "country/UGA": "Uganda",
    "country/FRA": "France",
    "country/DEU": "Germany",
}


# The identity key of each side the France to Kenya identity binds, by the role noun a
# route 5 `set.roles` names it with (`harness.cards.units.card.definition_role`).
_ROLE_KEYS = {"provider": "origin", "recipient": "destination"}


# The side of the flow each frame column a served identity keys its places by
# (`harness.cards.units.card.role_column`) stands for.
_COLUMN_SIDES = {card_unit.role_column(side): side for side in ("origin", "destination")}


_CURRENT_USD = {"currency": "USD", "prices": "current"}


# The units France's aid to Kenya is listed in on its unit axis, as the recorded
# answer's unit conversion serves it: current US dollars, and constant US dollars at
# base years 2000 to 2023.
_UNITS = (
    _CURRENT_USD,
    {"currency": "USD", "prices": "constant", "base_year": 2000},
    {"currency": "USD", "prices": "constant", "base_year": 2023},
)


def _unit_label(unit: Mapping[str, Any]) -> str:
    """`unit`, in US dollars, as dfo-apis labels a unit option."""
    if unit.get("prices") == "constant":
        return f"Constant {unit['base_year']} US dollars"
    return "Current US dollars"


def _unit_node(unit: Mapping[str, Any]) -> str:
    """The unit node a `/v2` part names for `unit`, a route 5 `set.unit`."""
    if unit.get("prices") == "constant":
        return f"Constant{unit['currency']}_{unit['base_year']}"
    return f"Currency{unit['currency']}"


def _edited_identity(identity: Mapping[str, Any], body: Mapping[str, Any]) -> dict[str, Any]:
    """`identity` with what the route 5 edit `body` sets on it: the unit it requests,
    and the places each role noun binds on that side."""
    edited = copy.deepcopy(dict(identity))
    edit_set = body.get("set") or {}
    if isinstance(unit := edit_set.get("unit"), Mapping):
        edited["facets"] = {
            **(edited.get("facets") or {}),
            "unit": {"state": "value", "request": dict(unit)},
        }
    for noun, refs in (edit_set.get("roles") or {}).items():
        edited.setdefault("entities", {})[_ROLE_KEYS.get(noun, noun)] = list(refs)
    return edited


# The years Search serves France's aid to Kenya, `SPEC`, over.
_SPEC_YEARS = (1978, 2024)


# The measure France's aid to Kenya serves, as the part's measure name labels it.
MEASURE = "Gross disbursements"


def _part_for(
    identity: Mapping[str, Any],
    dataset_id: str,
    years: tuple[int, int] = (2010, 2024),
    measure: str = MEASURE,
) -> dict[str, Any]:
    """The route 4 part describing `dataset_id` as France's aid to Kenya over `years`,
    one row a year, measuring `measure`, its places renamed to the ones `identity`
    binds on each side where it binds one other place, in the unit `identity` requests,
    else current US dollars, listing each other unit of `_UNITS` with the ready route 5
    edit storing `dataset_id` in it."""
    places = {"origin": "country/FRA", "destination": "country/KEN"}
    for key, refs in (identity.get("entities") or {}).items():
        side = IDENTITY_KEY_AXES.get(key) or _COLUMN_SIDES.get(key, key)
        named = [ref for ref in (str(r).removeprefix("dcid:") for r in refs) if ref in _PLACE_NAMES]
        if side in places and len(refs) == len(named) == 1:
            places[side] = named[0]
    provider, recipient = (_PLACE_NAMES[places[side]] for side in ("origin", "destination"))
    request = ((identity.get("facets") or {}).get("unit") or {}).get("request")
    served = dict(request) if isinstance(request, Mapping) else _CURRENT_USD
    unit = _unit_node(served)
    part = described_part(
        dataset_id,
        f"Aid from {provider} to {recipient}",
        rows=years[1] - years[0] + 1,
        years=years,
    )
    # dfo-apis names the recipient before the provider here, as its answer for
    # Nigeria's education and health aid does.
    part["names"] = [
        {"kind": "measure", "label": measure, "node": "amount", "origin": "asked"},
        {
            "kind": "recipient",
            "label": recipient,
            "node": places["destination"],
            "origin": "asked",
            "about": "destination:",
        },
        {
            "kind": "provider",
            "label": provider,
            "node": places["origin"],
            "origin": "asked",
            "about": "origin:",
        },
        {"kind": "unit", "label": _unit_label(served), "node": unit, "origin": "asked"},
    ]
    part["alternatives"] = [
        {
            "relation": "scope",
            "axis": "unit",
            "label": _unit_label(served),
            "active": True,
            "available": True,
            "params": {"unit": {**served, "noun": "US dollars"}},
        },
        *(
            {
                "relation": "scope",
                "axis": "unit",
                "label": _unit_label(other),
                "active": False,
                "available": True,
                "edit": {"base": dataset_id, "set": {"unit": dict(other)}},
                "params": {"unit": {**other, "noun": "US dollars"}},
            }
            for other in _UNITS
            if other != served
        ),
    ]
    return part


def in_units(part: Mapping[str, Any]) -> dict[str, Any]:
    """`part`, a route 4 part, served in current US dollars and listing each other unit
    of `_UNITS` with the ready route 5 edit storing its dataset in it, as `_part_for`
    lists them."""
    dataset = str(part["dataset"]["id"])
    units = _part_for({}, dataset)
    served = copy.deepcopy(dict(part))
    served["names"] = [
        *(name for name in served.get("names") or () if name.get("kind") != "unit"),
        *(name for name in units["names"] if name["kind"] == "unit"),
    ]
    served["alternatives"] = [
        *(one for one in served.get("alternatives") or () if one.get("axis") != "unit"),
        *units["alternatives"],
    ]
    return served


def usd_currency(dataset_id: str, base_years: tuple[int, int] | None = None) -> dict[str, Any]:
    """Route 7's `axis=currency` item for US dollars of `dataset_id`, served in current US
    dollars: current prices active with no edit, and constant prices over `base_years`,
    by default the base years `_UNITS` spans, completing an unnamed one to the latest,
    with its edit."""
    if base_years is None:
        years = [unit["base_year"] for unit in _UNITS if unit["prices"] == "constant"]
        base_years = (min(years), max(years))
    constant = {"currency": "USD", "prices": "constant", "base_year": base_years[1]}
    return {
        "id": "USD",
        "label": "US dollars",
        "current": {"coverage": {"from": 2010, "to": 2024}, "active": True},
        "constant": {
            "coverage": {"from": 2010, "to": 2024},
            "base_years": [{"from": base_years[0], "to": base_years[1]}],
            "base_year": base_years[1],
            "active": False,
        },
        "edits": [price_edit("constant", {"base": dataset_id, "set": {"unit": constant}})],
    }


# The identity each retrieval a `Changer` served a fetch under stands for, by its
# spec_id, a hash of that identity, which every `Search` describes as a dataset of its
# own, as dfo-apis describes a retrieval a mint stored.
_SERVED: dict[str, dict[str, Any]] = {}


class _ServingStub(SearchStub):
    """`SearchStub`, holding each retrieval a `Changer` served (`_SERVED`) the first time
    route 4 is asked to describe it, as `describe` describes it."""

    def __init__(
        self,
        *,
        edits: Callable[[Mapping[str, Any]], StubDataset | None],
        describe: Callable[[Mapping[str, Any], str], dict[str, Any]],
        imports: Mapping[str, StubDataset | Mapping[str, Any]] | None = None,
    ) -> None:
        super().__init__(edits=edits, imports=imports)
        self._describe_served = describe

    @override
    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST" and request.url.path == ANSWER_PATH:
            base = json.loads(request.content).get("base")
            if base in _SERVED and base not in self.datasets:
                part = self._describe_served(_SERVED[base], base)
                self.hold(StubDataset(part=part, definition={"base": base}))
        return await super().__call__(request)


def stored_id(body: Mapping[str, Any]) -> str:
    """The id `Search`'s route 5 stores the edit `body` under: a hash of the body."""
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return f"spec_{digest[:32]}"


class Search:
    """data-mcp's `resolve_definition` run in process (`DataMcpDefinitions`) over dfo-apis'
    `/v2` routes (`SearchStub`), holding France's aid to Kenya, `SPEC`.

    Route 5 stores each edit of a held dataset as a dataset of its own, under an id
    hashing the body (`stored`): France's aid to Kenya in the unit its `set.unit` names,
    with the places its `set.roles` binds by role noun (`_part_for`). `posted` holds each
    route 5 body, in order, and `identity` the identity each dataset stands for: the
    France to Kenya identity with each edit's unit and places set on it
    (`_edited_identity`). `currencies` names the route 7 items each stored dataset lists,
    by its id, read where the process's dfo-apis client is `search`
    (`testkit.harness.data_mcp_definitions.serving_apis`)."""

    def __init__(
        self, currencies: Callable[[str], tuple[Mapping[str, Any], ...]] | None = None
    ) -> None:
        self._currencies = currencies
        self.identities: dict[str, dict[str, Any]] = {SPEC: copy.deepcopy(dict(SERVED_IDENTITY))}
        self.definitions: dict[str, dict[str, Any]] = {SPEC: copy.deepcopy(DEFINITION)}
        self.search = _ServingStub(
            edits=self._edit, describe=self.part_for, imports=self._imports()
        )
        self._surface = DataMcpDefinitions(search=self.search)
        self.search.hold(
            StubDataset(
                part=_part_for(SERVED_IDENTITY, SPEC, _SPEC_YEARS),
                definition=DEFINITION,
                currencies=currencies(SPEC) if currencies is not None else (),
            )
        )

    def _imports(self) -> dict[str, StubDataset]:
        """Route 5's import of France's aid to Kenya: the dataset dfo-apis' recorded
        answer imports it to (`recorded_import`), standing for the France to Kenya
        identity as `SPEC` does, so route 5 stores its edits too, and listing on route 7
        the currencies `currencies` names for it."""
        imported = recorded_import(SERVED_IDENTITY)
        assert isinstance(imported, StubDataset)
        self.identities[imported.id] = copy.deepcopy(dict(SERVED_IDENTITY))
        self.definitions[imported.id] = copy.deepcopy(DEFINITION)
        if self._currencies is not None:
            imported = replace(imported, currencies=self._currencies(imported.id))
        return {SPEC: imported}

    @property
    def posted(self) -> list[dict[str, Any]]:
        return self.search.edited()

    def stored(self, body: Mapping[str, Any]) -> str:
        """The id route 5 stored the edit `body` under."""
        return stored_id(body)

    def definition(self, spec_id: str) -> Mapping[str, Any] | None:
        """The `/v2` definition route 6 stores for the dataset `spec_id`. It is
        `DEFINITION` (France's aid to Kenya) under each edit that stored it (`_edited`),
        and `None` for a dataset it does not hold."""
        return self.definitions.get(spec_id)

    def identity(self, spec_id: str) -> Mapping[str, Any] | None:
        """The identity the dataset `spec_id` stands for, a retrieval a `Changer` served
        included; `None` for one it does not hold."""
        return self.identities.get(spec_id) or _SERVED.get(spec_id)

    def part_for(self, identity: Mapping[str, Any], dataset_id: str) -> dict[str, Any]:
        """The route 4 part describing `dataset_id`, which stands for `identity`
        (`_part_for`)."""
        return _part_for(identity, dataset_id)

    def _edit(self, body: Mapping[str, Any]) -> StubDataset | None:
        base = self.identity(str(body.get("base")))
        if base is None:
            return None
        stored = self.stored(body)
        self.identities[stored] = _edited_identity(base, body)
        if (held := self.definitions.get(str(body.get("base")))) is not None:
            self.definitions[stored] = _edited(body, held)
        part = self.part_for(self.identities[stored], stored)
        return StubDataset(
            part=part,
            definition=self.definitions.get(stored) or {"base": stored},
            made_by=(dict(body),),
            currencies=self._currencies(stored) if self._currencies is not None else (),
        )

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Any, on_progress: ProgressCallback | None = None
    ) -> ToolCallResult:
        return await self._surface.call_tool(op=op, arguments=arguments, on_progress=on_progress)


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

    A fetch of a copy `WindowCopies` stored is served under the copy's own spec_id,
    as a fetch of the dataset it copies over the scope its edit set
    (`WINDOW_COPIES`, `asked`). A fetch of a
    spec whose identity it knows (the first card's, or a dataset
    `search` stores) is served under that identity with the fetch's scope
    bound (`_served_identity`), whose spec_id it hashes to, as a recorded mint
    manifest's does, and every `Search` describes it as a dataset of its own
    (`_SERVED`); the redrawn card's lineage states that identity. A
    fetch of any other spec is served under a spec_id of its own, with no
    identity. A fetch of a spec in `stale`, or of a copy of one, is refused once as a definition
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
            return SERVED_IDENTITY
        return self.search.identity(spec_id) if self.search is not None else _SERVED.get(spec_id)

    async def __call__(self, *, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.calls.append({"tool": tool, "args": args})
        if tool == "describe_component":
            return described_component(args["component_id"], REF, self.title, self.type)
        if tool == "describe_frame":
            return VIEW
        if tool == "get_data" and (asked := as_asked(args)["spec_id"]) in self.stale:
            self.stale.discard(asked)
            return {
                "outcome": "refused",
                "refusal": {"code": "definition_not_held", "message": "not held"},
            }
        if tool == "get_data":
            copied = args["spec_id"] if args["spec_id"] in WINDOW_COPIES else None
            args = as_asked(args)
            window = (args.get("scope") or {}).get("window")
            if window is not None and "start_year" in window:
                self.window = (window["start_year"], window["end_year"])
            known = self._identity(args["spec_id"])
            if known is not None:
                served = _served_identity(known, args.get("scope"))
                spec_id = copied or spec_id_for(canonicalize(served))
                self.served[spec_id] = served
                _SERVED[spec_id] = served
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

    def asked(self) -> list[dict[str, Any]]:
        """Each `get_data` call's arguments, a copy over a window named as the dataset
        it copies with that window in its scope (`as_asked`)."""
        return [as_asked(args) for args in self.fetched()]


def change_move(title: str, change: Any) -> ChangeMove:
    """A change of France's aid to Kenya, drawn 2015 to 2023, titled `title`."""
    block = spec_block()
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
    places: dict[str, list[str]] | None = None
    if isinstance(change, WindowChange):
        edit_set: dict[str, Any] = {
            "window": {"kind": "range", "from": change.start_year, "to": change.end_year}
        }
        old: tuple[str, ...] = ()
        new: tuple[str, ...] = ()
    else:
        shown["destination"] = list(change.entities)
        places = shown
        edit_set = {"roles": {"recipient": list(change.entities)}}
        card = replace(card, labels={"country/UGA": "Uganda"})
        old, new = ("Kenya",), ("Uganda",)
    edit = DatasetEdit.model_validate({"base": SPEC, "set": edit_set})
    return ChangeMove(
        "cmp_01unit0001", title, card, change, edit, places, "", offer, block, old=old, new=new
    )


class Places:
    """Route 7's places. It lists the places of the kind each role binds, fails when
    `down`, and refuses the dataset and role when `refuses`, as `refusal` where given."""

    def __init__(
        self, *, down: bool = False, refuses: bool = False, refusal: LiveApisError | None = None
    ) -> None:
        self.asked: list[str] = []
        # The dataset each read listed places for, in order.
        self.datasets: list[str] = []
        self.down = down
        self.refuses = refuses
        self.refusal = refusal

    async def __call__(
        self, *, dataset_id: str, role: str
    ) -> tuple[tuple[tuple[str, str, dict[str, Any]], ...], bool]:
        self.asked.append(role)
        self.datasets.append(dataset_id)
        if self.down:
            raise LiveApisError(status=503, code=None, retryable=True)
        if self.refuses:
            raise LiveApisError(status=400, code="request_invalid", retryable=False)
        if self.refusal is not None:
            raise self.refusal
        listed = {
            "destination": (("country/KEN", "Kenya"), ("country/UGA", "Uganda")),
            "origin": (("country/FRA", "France"), ("country/DEU", "Germany")),
        }
        noun = definition_role(role)
        return tuple(
            (ref, label, {"base": dataset_id, "set": {"roles": {noun: [ref]}}})
            for ref, label in listed[role]
        ), False


UGANDA = {"kind": "places", "role": "destination", "entities": ["country/UGA"]}


def default_series(facets: Mapping[str, Any] | None = None) -> str:
    """The series a trend fetch of the France to Kenya part over `facets`
    serves it through in constant 2023 US dollars, the default: the dataset route 5
    stores for the edit of `SPEC` setting that unit and `facets`, each bound to its
    ref."""
    edit_set: dict[str, Any] = {"unit": CONSTANT_2023}
    if facets is not None:
        edit_set["facets"] = {
            axis: facet["ref"] if isinstance(facet, Mapping) else facet
            for axis, facet in facets.items()
        }
    return stored_id({"base": SPEC, "set": edit_set})


# The definition dfo-apis stores for `SPEC` (route 6): France's gross disbursements to
# Kenya for bilateral ODA, over every year it holds.
DEFINITION: dict[str, Any] = {**FK_DEFINITION, "window": {"kind": "all"}}


def answer(
    part: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Route 4's answer to "aid from France to Kenya": one `definite` part, `part`, by
    default the one describing `SPEC` in current US dollars over the years Search serves
    it (`_part_for`)."""
    described = dict(part) if part is not None else _part_for(SERVED_IDENTITY, SPEC, _SPEC_YEARS)
    return {"status": "definite", "release": RELEASE, "parts": [{**described, "index": 0}]}


class Answers:
    """A resolver answering each search with the next of `answers`, `/v2` answers (by
    default `answer()`), digested as `harness.studio.clients.resolver.McpResolver`
    digests one, with the definition route 6 stores for each part's dataset and the
    currencies route 7 lists for it, as `search` holds them where given, else `SPEC`'s
    `DEFINITION` and no currencies, each part's rows bound for the entity rows the call's
    `parts` sent. `calls` records each call's arguments."""

    def __init__(self, *answers: Mapping[str, Any], search: Search | None = None) -> None:
        self._answers = [dict(one) for one in answers] or [answer()]
        self._search = search
        self.calls: list[dict[str, Any]] = []

    def _records(
        self, parts: list[Mapping[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
        definitions: dict[str, Any] = {}
        listed: dict[str, list[dict[str, Any]]] = {}
        for part in parts:
            dataset = str(part["dataset"]["id"])
            held = self._search.search.datasets.get(dataset) if self._search else None
            if held is None:
                if dataset == SPEC:
                    definitions[dataset] = dict(DEFINITION)
                continue
            definitions[dataset] = dict(held.definition)
            if held.currencies:
                listed[dataset] = [dict(item) for item in held.currencies]
        return definitions, listed

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if not self._answers:
            raise AssertionError("no further search answer was scripted")
        answered = self._answers.pop(0)
        definitions, listed = self._records(list(answered["parts"]))
        return answer_digest(
            answered,
            skill_descriptions={},
            request_parts=kwargs.get("parts"),
            definitions=definitions,
            currencies=listed,
        )


def spec_part(
    unit: Mapping[str, Any] | None = None, *, converts: bool = True, measure: str = MEASURE
) -> dict[str, Any]:
    """`SPEC`'s route 4 part over the years Search serves it, measuring `measure`, in
    `unit`, by default current US dollars, listing each other unit of `_UNITS` with its
    ready route 5 edit where it `converts`, else the unit it is served in alone."""
    identity: dict[str, Any] = copy.deepcopy(dict(SERVED_IDENTITY))
    if unit is not None:
        identity["facets"] = {"unit": {"state": "value", "request": dict(unit)}}
    part = _part_for(identity, SPEC, _SPEC_YEARS, measure)
    if not converts:
        part["alternatives"] = [
            one for one in part["alternatives"] if one.get("axis") != "unit" or one["active"]
        ]
    return part


def spec_block(
    unit: Mapping[str, Any] | None = None, *, converts: bool = True, measure: str = MEASURE
) -> dict[str, Any]:
    """`SPEC`'s block as a search keeps it (`spec_block_view`) of its part `spec_part`."""
    part = spec_part(unit, converts=converts, measure=measure)
    return spec_block_view(part)


# Each copy over a window `WindowCopies` stored, by id: the dataset it copies and the
# window, as a `get_data` scope states one.
WINDOW_COPIES: dict[str, tuple[str, dict[str, Any]]] = {}

# The role key a `get_data` scope names each `/v2` definition role noun's places under.
_SCOPE_ROLES = {"provider": "origin", "recipient": "destination", "place": "observationAbout"}


def as_asked(args: Mapping[str, Any]) -> dict[str, Any]:
    """`args`, a `get_data` call's arguments, where it reads a copy `WindowCopies`
    stored, as the read of the dataset it copies under the scope the copy's edit set;
    else `args` as they stand."""
    copied = WINDOW_COPIES.get(str(args.get("spec_id")))
    if copied is None:
        return dict(args)
    base, scope = copied
    # A copy of a copy reads its base's scope with its own members over it.
    under = as_asked({"spec_id": base})
    held = {**(under.get("scope") or {}), **(args.get("scope") or {})}
    for member, value in scope.items():
        held[member] = (
            {**(held.get(member) or {}), **value} if member in ("entities", "facets") else value
        )
    return {**args, "spec_id": under["spec_id"], "scope": held}


def _edit_scope(edit_set: Mapping[str, Any]) -> dict[str, Any]:
    """The `get_data` scope a route 5 `set` stands for, with its roles as `entities` under
    their scope role keys, `dcid:`-marked, its facets by ref and its window as a
    requested window."""
    scope: dict[str, Any] = {}
    if roles := edit_set.get("roles"):
        scope["entities"] = {
            _SCOPE_ROLES.get(role, role): [f"dcid:{ref}" for ref in refs]
            for role, refs in roles.items()
        }
    if facets := edit_set.get("facets"):
        scope["facets"] = {axis: {"ref": node} for axis, node in facets.items()}
    if (window := edit_set.get("window")) is not None:
        scope["window"] = requested_window(window) or {}
    return scope


def _edited(edit: Mapping[str, Any], base: Mapping[str, Any] = DEFINITION) -> dict[str, Any]:
    """`base`, a `/v2` definition, by default `DEFINITION`, under the route 5 `edit`,
    with `set` merging roles and facets by key and replacing the window and unit, a unit
    dropping `facets.unit`, and `clear` returning the paths it names to unstated."""
    definition = copy.deepcopy(dict(base))
    edit_set = edit.get("set") or {}
    for member in ("roles", "facets"):
        if member in edit_set:
            definition[member] = {**(definition.get(member) or {}), **edit_set[member]}
    if "window" in edit_set:
        definition["window"] = dict(edit_set["window"])
    if "unit" in edit_set:
        definition["unit"] = dict(edit_set["unit"])
        (definition.get("facets") or {}).pop("unit", None)
    for path in edit.get("clear") or ():
        member, key = path.split(".", 1)
        if member == "open_roles":
            definition["open_roles"] = [r for r in definition.get("open_roles") or () if r != key]
        else:
            (definition.get(member) or {}).pop(key, None)
    return definition


class WindowCopies:
    """dfo-apis' `/v2` routes a Studio change of years or places reads
    (`harness.pipeline.window_copy.read_as_stored`): route 6 serves `DEFINITION`, over
    every year, for each dataset but a copy; route 5 stores an edit setting `roles`,
    `facets` or `window`, with any `clear`, as a copy under an id hashing the body
    (`WINDOW_COPIES`), which route 6 serves `DEFINITION` under that edit for and route
    4 describes as France's aid to the places it binds over its years (`_part_for`).
    Any other edit answers 422. `posted` holds each route 5 body, in order.
    `definitions`, where given, is route 6's definition of each dataset it holds, which
    route 6 serves in place of `DEFINITION` and route 5 copies from (`Search.definition`).
    `described`, where given, changes each part route 4 describes a copy with, in place.
    """

    def __init__(
        self,
        definitions: Callable[[str], Mapping[str, Any] | None] | None = None,
        *,
        described: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._described = described
        self.posted: list[dict[str, Any]] = []
        self._edits: dict[str, dict[str, Any]] = {}
        self._definitions = definitions

    def _held(self, dataset: str) -> Mapping[str, Any]:
        """Route 6's definition of `dataset`, which is a copy's under its edit, else the
        one `definitions` holds, else `DEFINITION`."""
        if (edit := self._edits.get(dataset)) is not None:
            return _edited(edit, self._held(str(edit["base"])))
        held = self._definitions(dataset) if self._definitions is not None else None
        return held if held is not None else DEFINITION

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if request.method == "POST" and path == "/v2/datasets":
            body = json.loads(request.content)
            edit_set = body.get("set") or {}
            if (
                "base" not in body
                or not set(body) <= {"base", "set", "clear"}
                or not set(edit_set) <= {"roles", "facets", "window"}
            ):
                return problem_response("placement_error")
            self.posted.append(body)
            digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            copied = "spec_" + digest[:32]
            self._edits[copied] = body
            WINDOW_COPIES[copied] = (str(body["base"]), _edit_scope(edit_set))
            return dataset_created(copied)
        if request.method == "POST" and path == ANSWER_PATH:
            copied = str(json.loads(request.content).get("base"))
            if copied not in self._edits:
                return problem_response("dataset_unknown")
            definition = self._held(copied)
            window = definition["window"]
            years = (window.get("from") or 2010, window.get("to") or 2024)
            identity = {**SERVED_IDENTITY, **_edit_scope({"roles": definition.get("roles") or {}})}
            part = _part_for(identity, copied, years)
            if self._described is not None:
                self._described(part)
            described = search_answer({**part, "index": 0}, release=RELEASE)
            return httpx2.Response(200, json=described)
        if request.method == "GET" and path.startswith("/v2/datasets/"):
            # Route 7 lists US dollars for each dataset.
            asked = path.removeprefix("/v2/datasets/").removesuffix("/options")
            served = (
                {"items": [{"kind": "currency", **usd_currency(asked)}], "partial": False}
                if path.endswith("/options")
                else dataset(asked, definition=dict(self._held(asked)))
            )
            return httpx2.Response(200, json=served)
        return problem_response("not_found")
