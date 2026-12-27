"""Whether a card's unit, years or places can change, and the pieces that change it.

A card can change when it draws the frame of one `get_data` retrieval: its
frame is that retrieval's own, not a frame an analysis step derived from it.
The card's `provenance.inputs[0]` names the spec the retrieval served. A
retrieval that read the dataset route 5 stores for an edit of the spec Search
answered draws that copy (`UnitCard.dataset_id`), and the card reads the Search
block of the spec it copies, with the places the copy binds
(`UnitCard.places`), read back from the copy's definition (`unit_card`).

The unit can change when the part the spec's block keeps lists other units
(`harness.cards.units.offer.unit_offer`). The years can change when the card
draws more than one and the spec holds data over more than one
(`card_changes`). The places of a role can change when the role binds places;
the places it can change to are read from Search only when asked
(`harness.cards.units.place_options`).

A unit change resubmits the spec in the new unit
(`harness.cards.units.switch.resubmit_unit`). A change of years or places is a route
5 edit of the dataset the card draws (`harness.cards.units.moves.ChangeMove.edit`).
Either fetches with the arguments that shaped the card's frame and redraws the card
on the new frame in its slot (`harness.studio.edit.change.change_events`).
Those arguments are read off the retrieval's version result (`retrieval_arguments`):
a plain read, with the places' types when its frame carries them. A stored lineage
holds version results only (`harness.turn.conversation.store.convert`), and one that
does not is a defect the read raises on.

A card on a derived frame can change its years and places when the frame is
one sum of one retrieval by year: its lineage is that one retrieval, and the
recipe dfo-apis' analysis runner stored with the frame is one `aggregate` node
with `aggregation` `sum` over that retrieval's frame, no rolling anchor, the
period among its `group_by` columns, and no parameter outside those the
verb takes (`summed_frame`, read when the card is drawn by
`read_summed_frame`). Recognition reads only that lineage and recipe. A change
fetches the retrieval over the new scope, calls `aggregate` again with the
parameters the recipe recorded and the new frame, and redraws the card on the
sum (`harness.studio.edit.change.change_events`). Its unit cannot change. A role whose
frame column the sum keeps (`group_by`) changes as a plain card's does. A
role whose column the sum adds up changes only while the card shows one place
for it, one place at a time, so the sum still runs over that one place; with
several places shown it offers no change, since other places would give
another sum under the same title. A role the sum leaves a member out of offers
none either, since the place picked could be the one left out. Every other derived frame offers no change.

`UnitCard` is what the conversation keeps with such a card, under
`CARD_UNIT_KEY` on its stored entry: the spec_id whose Search block it reads, those
arguments and the dataset it draws. Each change edits the dataset the card draws,
so a change of one axis keeps what an earlier change set on another. No model reads
it. A card on a sum is stored with its `get_data` arguments under `summed`, beside
the sum it replays, so a release that reads no sum finds no arguments and offers the
card no change. Any other card drawing a copy is stored with its arguments under
`scoped` for the same reason: a release that reads no copy would fetch a unit change
of the spec as stored. `UnitCard.from_json` also reads a record whose arguments sit
at the top level. A version 1 record's `scope` is rewritten by the conversion
(`harness.turn.conversation.store.convert`), and no reader here reads one.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

from analysis_mcp.opspec.identity import OP_SPEC_HASH_PREFIX
from analysis_mcp.opspec.models import tool_arguments
from analysis_mcp.runner.derived import DerivedUnread
from common.apis.errors import ApisCallError
from common.apis.frame_reference import certified_saved_frame, read_saved_frame
from common.apis.identity_view import identity_window, is_version_2
from common.materialisation.frame_ref import FrameRef
from common.reading.periods import period_year
from data_mcp.upstream.holder import get_client as data_client
from dfo_analysis_engine.vocabulary.place_type import (
    FLOW_ROLE_COLUMNS,
    IDENTITY_KEY_AXES,
    PLACE_ROLE,
)
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN

from harness.cards.charts import limits as model_facing_limits
from harness.cards.charts.binding import chart_draws, window_period_bound
from harness.cards.frames.provenance import CardLineage, ProvenanceInput
from harness.cards.frames.readers import derived_recipe
from harness.pipeline.surface.retrieved import Retrieved, parse_retrieved
from harness.pipeline.window_copy import EDIT_ARG
from harness.plan.search.dataset_definition import DEFINITION_ROLES, definition_role
from harness.plan.search.part_reads import served_places
from harness.plan.state.plan_slots import definition_unit_request

# The key of a stored component entry holding its `UnitCard` as JSON. No
# digest, listing or recall states it.
CARD_UNIT_KEY = "unit_card"

logger = logging.getLogger(__name__)


# The parameters `aggregate` takes besides its frame
# (`analysis_mcp.opspec.models.AggregateOpSpec`). A recorded step naming another is
# one this module cannot call again as recorded.
_AGGREGATE_PARAMETERS = frozenset(
    {"aggregation", "group_by", "unit", "allow_sparse_breakdowns", "leave_out"}
)

# The members of a root's recorded mint scope a change's `get_data` scope
# states again (`data_mcp.get_data.models.GetDataScope`).
_ROOT_SCOPE_MEMBERS = frozenset({"entities", "window", "facets"})


@dataclass(frozen=True)
class SummedFrame:
    """The one `aggregate` call a card's derived frame was computed by, as
    dfo-apis' analysis runner recorded it in the frame's recipe: the frame it
    gave (`frame`), the retrieval frame it read, as the runner recorded it
    (`root`), and the pair the data API serves that retrieval under
    (`served`), each as `(spec_id, content_version)`, and the parameters it
    was called with besides the frame, as recorded (`summed_frame`). For a
    frame minted with extra columns, `root`, the served pair and the frame
    key the card's lineage holds the retrieval under all differ. Only the
    served pair names the retrieval on both sides, and only it can be
    described (`ProvenanceInput.served_ref`). `parameters` are the arguments the
    tool takes (`analysis_mcp.opspec.models.tool_arguments`), without what
    dfo-apis filled in on the recorded ones."""

    frame: tuple[str, str]
    root: tuple[str, str]
    served: tuple[str, str]
    parameters: dict[str, Any]

    @property
    def group_by(self) -> tuple[str, ...]:
        """The frame columns the sum keeps apart."""
        return tuple(self.parameters.get("group_by") or ())

    @property
    def left_out_columns(self) -> frozenset[str]:
        """The frame columns the sum leaves a member out of."""
        return frozenset(one["column"] for one in self.parameters.get("leave_out") or ())

    def as_json(self) -> dict[str, Any]:
        return {
            "frame": list(self.frame),
            "root": list(self.root),
            "served": list(self.served),
            "parameters": dict(self.parameters),
        }

    @classmethod
    def from_json(cls, stored: Any) -> SummedFrame | None:
        """The `SummedFrame` `as_json` wrote, or `None` for anything else."""
        if not isinstance(stored, Mapping):
            return None
        frame, root = _pair(stored.get("frame")), _pair(stored.get("root"))
        served, parameters = _pair(stored.get("served")), stored.get("parameters")
        if frame is None or root is None or served is None or not isinstance(parameters, Mapping):
            return None
        return cls(frame=frame, root=root, served=served, parameters=dict(parameters))


def _pair(value: Any) -> tuple[str, str] | None:
    """`value` as a `(spec_id, content_version)` pair: a two-item list or a
    `{spec_id, content_version}` mapping of non-empty strings."""
    if isinstance(value, Mapping):
        value = [value.get("spec_id"), value.get("content_version")]
    if isinstance(value, list | tuple) and len(value) == 2:
        spec_id, content_version = value
        if isinstance(spec_id, str) and isinstance(content_version, str):
            return (spec_id, content_version) if spec_id and content_version else None
    return None


def summed_frame(  # noqa: PLR0911 -- one `None` per way a recipe is not one sum by year
    recipe: Mapping[str, Any], frame: tuple[str, str]
) -> SummedFrame | None:
    """The sum `recipe`, the recipe dfo-apis' analysis runner stored for the
    derived frame `frame` (`harness.cards.frames.legacy.derived.derived_recipe`), records:
    `None` unless its tree is one `aggregate` node with `aggregation` `sum`
    whose one input is the root node of its one root (`{"frame", "root"}` in
    `common.apis.recipe`), its `group_by` keeps the period, it names no parameter
    `aggregate` does not take, it pins no unit but by ref (a change binds the
    pinned unit on its refetch, `root_facets`), it has no rolling anchor, and
    its root was minted with no scope member a `get_data` scope does not
    state, under a stored pair (`frame`) and a served one (`dataset`)."""
    tree, roots = recipe.get("tree"), recipe.get("roots")
    if recipe.get("anchor") is not None or not isinstance(tree, Mapping):
        return None
    if not isinstance(roots, list) or len(roots) != 1 or not isinstance(roots[0], Mapping):
        return None
    op_spec, inputs = tree.get("op_spec"), tree.get("inputs")
    if not isinstance(op_spec, Mapping) or op_spec.get("verb") != "aggregate":
        return None
    if not isinstance(inputs, Mapping) or set(inputs) != {"frame_ref"}:
        return None
    read = inputs["frame_ref"]
    if not isinstance(read, Mapping) or set(read) - {"frame"} != {"root"} or read["root"] != 0:
        return None
    parameters = op_spec.get("parameters")
    if not isinstance(parameters, Mapping) or set(parameters) - _AGGREGATE_PARAMETERS:
        return None
    group_by = parameters.get("group_by")
    if (
        parameters.get("aggregation") != "sum"
        or not isinstance(parameters.get("unit"), str | None)
        or not isinstance(group_by, list)
        or not all(isinstance(column, str) for column in group_by)
        or TIME_PERIOD_COLUMN not in group_by
    ):
        return None
    (root,) = roots
    scope = root.get("scope") or {}
    pair, served = _pair(root.get("frame")), _pair(root.get("dataset"))
    if pair is None or served is None or ("frame" in read and _pair(read["frame"]) != pair):
        return None
    if not isinstance(scope, Mapping) or set(scope) - _ROOT_SCOPE_MEMBERS:
        return None
    return SummedFrame(
        frame=frame, root=pair, served=served, parameters=tool_arguments("aggregate", parameters)
    )


async def read_summed_frame(lineage: CardLineage | None) -> SummedFrame | None:
    """The sum a card drawn from `lineage` shows (`summed_frame`), read from
    the recipe dfo-apis' analysis runner stored with its frame: one read, made
    only for a derived (`ops_`) frame resting on one retrieval, which must be
    the sum's root. The two are matched by the pair the data API serves the
    retrieval under (`SummedFrame.served`), since the runner records the
    frame it read under a pair of its own, which differs from the lineage's
    frame key and from the store's pair. `None` for any other card, and when the
    recipe cannot be read, so such a card offers no change."""
    if lineage is None or len(lineage.lineage) != 1:
        return None
    frame = _pair(list(lineage.frame))
    if (
        frame is None
        or (original := await _sum_recipe_pair(frame, _pair(lineage.requested))) is None
    ):
        return None
    try:
        recipe = await derived_recipe(FrameRef(spec_id=original[0], content_version=original[1]))
    except DerivedUnread as exc:
        logger.info("the recipe of %s was not read, so its card offers no change: %s", frame, exc)
        return None
    if recipe is None:
        return None
    summed = summed_frame(recipe, frame)
    (member,) = lineage.lineage
    if summed is None or summed.served != _pair(member.served_ref):
        return None
    return summed


async def _sum_recipe_pair(
    frame: tuple[str, str], requested: tuple[str, str] | None
) -> tuple[str, str] | None:
    if frame[0].startswith(OP_SPEC_HASH_PREFIX):
        return frame
    if requested is None or not requested[0].startswith(OP_SPEC_HASH_PREFIX):
        return None
    client = data_client()
    if not client.api_readers.native:
        return None
    try:
        ref = FrameRef(spec_id=requested[0], content_version=requested[1])
        canonical = certified_saved_frame(*requested) or await read_saved_frame(client, ref)
    except (ApisCallError, ValueError) as exc:
        logger.info(
            "the requested pair %s could not be certified for %s: %s", requested, frame, exc
        )
        return None
    return requested if (canonical.spec_id, canonical.content_version) == frame else None


def role_column(role: str) -> str:
    """The frame column the places of an identity's `role` are served in: a
    flow axis's party column, the place column, or the role's own name."""
    axis = IDENTITY_KEY_AXES.get(role)
    if axis == "place":
        return PLACE_ROLE
    return FLOW_ROLE_COLUMNS[axis] if axis is not None else role


@dataclass(frozen=True)
class UnitCard:
    """A card that can change: the spec_id its Search block answers, the
    `get_data` arguments, `spec_id` aside, that shaped its frame, the dataset it
    draws where that is route 5's copy of the spec and not the spec itself
    (`dataset_id`, `None` for the spec), the places that copy binds by the card's
    role keys, refs bare, where they are not the block's (`places`), and the label
    of each place a change of places set (`labels`, by ref), which the spec's Search
    block does not name.

    `spec_id` stays beside `dataset_id` because it names the base Search block a
    change is admitted against (`apply_change` matches it), while `dataset_id` names
    the dataset the card draws.

    `single`, `drawn_year`, `roles`, `shown`, `facets` and `cut` are the
    card's encoding, fixed when the card is drawn (`encoded`): whether it
    shows one value per series, so its years change one at a time, and the
    one year such a card draws, as the platform's drawn payload states it;
    the roles whose places it can change, each with whether it takes
    several, and the most places each can draw (`most`, the chart's own
    limit, `harness.cards.charts.binding.chart_draws`); the places each role
    draws, by ref, which can be fewer than its frame holds (`drawn_places`); the
    facet each of `FACET_AXES` the drawn series share, by axis, which a change of
    years or places binds so the data API elects none again (`drawn_facets`); and
    whether its members are the largest ones `make_charts` ranked at one period, so
    neither its years nor its places can change, since another year or place has
    other largest members. A card whose record lacks them has `roles`, `shown` and
    `facets` `None` and `cut` false, and offers no years or places
    (`card_changes`), since whether it was cut cannot be read.

    `years` are the first and last year, and the years between with no
    figures, that the card's spec holds over the places its copy binds,
    read from Search after a change of places (`ScopeYears`). The Search
    block states the years of its own places only, so a card whose copy
    binds other places offers years only from `years`, and only while they
    describe its spec and places.

    `nouns` is what the card's served data calls each role's places, by
    role: `singular`, `plural` or both, as its retrieval's version dimensions
    state them (`role_nouns`); `None` where it states none.

    `total` is the sum the card's frame is, for a card on a sum of its one
    retrieval (`SummedFrame`), `None` for a card on the retrieval's own
    frame.

    `left_out` is who the sum leaves out, as the card's title says it
    (`harness.tools.charts.left_out_cards`), which a title built again states.
    A card on a sum that leaves someone out and holds no such words offers no
    change (`card_changes`).

    `facets_unread` marks a card whose fact summary listed only some of its
    series when it was drawn, so the facets it was counted in are not known
    (`drawn_facets`). A card on the retrieval's own frame then offers no
    change of years or places, since nothing would keep a change on those
    facets. A card on a sum reads them from its retrieval's frame when it
    changes (`harness.studio.edit.change`)."""

    spec_id: str
    args: dict[str, Any]
    dataset_id: str | None = None
    places: dict[str, list[str]] | None = None
    labels: dict[str, str] | None = None
    single: bool = False
    drawn_year: int | None = None
    roles: dict[str, bool] | None = None
    cut: bool = False
    shown: dict[str, list[str]] | None = None
    facets: dict[str, str] | None = None
    years: ScopeYears | None = None
    most: dict[str, int] | None = None
    nouns: dict[str, dict[str, str]] | None = None
    total: SummedFrame | None = None
    left_out: str | None = None
    facets_unread: bool = False

    def as_json(self) -> dict[str, Any]:
        stored: dict[str, Any] = {"spec_id": self.spec_id, "args": dict(self.args)}
        if self.dataset_id:
            stored["dataset_id"] = self.dataset_id
        if self.places:
            stored["places"] = {role: list(refs) for role, refs in self.places.items()}
        if self.labels:
            stored["labels"] = dict(self.labels)
        if self.single:
            stored["single"] = True
        if self.drawn_year is not None:
            stored["drawn_year"] = self.drawn_year
        if self.roles is not None:
            stored["roles"] = dict(self.roles)
        if self.cut:
            stored["cut"] = True
        if self.shown is not None:
            stored["shown"] = {role: list(refs) for role, refs in self.shown.items()}
        if self.facets:
            stored["facets"] = dict(self.facets)
        if self.years is not None:
            stored["years"] = self.years.as_json()
        if self.most is not None:
            stored["most"] = dict(self.most)
        if self.nouns:
            stored["nouns"] = {role: dict(forms) for role, forms in self.nouns.items()}
        if self.left_out:
            stored["left_out"] = self.left_out
        if self.facets_unread:
            stored["facets_unread"] = True
        if self.total is not None:
            stored["summed"] = {"args": stored.pop("args"), **self.total.as_json()}
        elif self.dataset_id:
            stored["scoped"] = {"args": stored.pop("args")}
        return stored

    @classmethod
    def from_json(cls, stored: Any) -> UnitCard | None:
        """The `UnitCard` `as_json` wrote, or `None` for anything else."""
        if not isinstance(stored, Mapping):
            return None
        spec_id, args = stored.get("spec_id"), stored.get("args")
        summed = stored.get("summed")
        total = SummedFrame.from_json(summed)
        if summed is not None:
            args = summed.get("args") if total is not None else None
        elif isinstance(scoped := stored.get("scoped"), Mapping):
            args = scoped.get("args")
        if not isinstance(spec_id, str) or not spec_id or not isinstance(args, Mapping):
            return None
        dataset_id, places = stored.get("dataset_id"), stored.get("places")
        labels, roles = stored.get("labels"), stored.get("roles")
        shown, facets, most = stored.get("shown"), stored.get("facets"), stored.get("most")
        return cls(
            spec_id=spec_id,
            args=dict(args),
            dataset_id=dataset_id if isinstance(dataset_id, str) and dataset_id else None,
            places=_read_places(places),
            labels={str(k): str(v) for k, v in labels.items()}
            if isinstance(labels, Mapping) and labels
            else None,
            single=stored.get("single") is True,
            drawn_year=stored["drawn_year"] if type(stored.get("drawn_year")) is int else None,
            cut=stored.get("cut") is True,
            roles={str(k): v is True for k, v in roles.items()}
            if isinstance(roles, Mapping)
            else None,
            shown={
                str(role): [str(ref) for ref in refs]
                for role, refs in shown.items()
                if isinstance(refs, list)
            }
            if isinstance(shown, Mapping)
            else None,
            facets={str(k): v for k, v in facets.items() if isinstance(v, str)}
            if isinstance(facets, Mapping) and facets
            else None,
            years=ScopeYears.from_json(stored.get("years")),
            most={str(k): v for k, v in most.items() if type(v) is int and v >= 1}
            if isinstance(most, Mapping)
            else None,
            nouns=_read_nouns(stored.get("nouns")),
            total=total,
            left_out=stored["left_out"] if isinstance(stored.get("left_out"), str) else None,
            facets_unread=stored.get("facets_unread") is True,
        )

    @property
    def drawn(self) -> str:
        """The dataset the card draws: its copy (`dataset_id`), else its spec."""
        return self.dataset_id or self.spec_id

    def fetch_args(self, spec_id: str, *, edit: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The `get_data` arguments that fetch `spec_id` as this card's frame
        was fetched, under `edit`, route 5's `set` and `clear` of it (`EDIT_ARG`),
        when given."""
        return {"spec_id": spec_id, **self.args, **({EDIT_ARG: dict(edit)} if edit else {})}


def _read_places(stored: Any) -> dict[str, list[str]] | None:
    """The `UnitCard.places` `as_json` wrote, `None` for anything else."""
    if not isinstance(stored, Mapping) or not stored:
        return None
    return {
        str(role): [str(ref) for ref in refs]
        for role, refs in stored.items()
        if isinstance(refs, list)
    }


@dataclass(frozen=True)
class ScopeYears:
    """The years a spec holds over the places a card's copy binds, as Search
    stated them (`harness.cards.units.switch.scope_years`): the first and last year
    with data, the years between with none, and the spec and places they
    describe (`entities`, by role, refs without the `dcid:` mark)."""

    spec_id: str
    entities: dict[str, list[str]]
    first: int
    last: int
    gaps: tuple[int, ...] = ()

    def as_json(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "entities": {role: list(refs) for role, refs in self.entities.items()},
            "first": self.first,
            "last": self.last,
            **({"gaps": list(self.gaps)} if self.gaps else {}),
        }

    @classmethod
    def from_json(cls, stored: Any) -> ScopeYears | None:
        """The `ScopeYears` `as_json` wrote, or `None` for anything else."""
        if not isinstance(stored, Mapping):
            return None
        spec_id, entities = stored.get("spec_id"), stored.get("entities")
        first, last = stored.get("first"), stored.get("last")
        if (
            not isinstance(spec_id, str)
            or not isinstance(entities, Mapping)
            or type(first) is not int
            or type(last) is not int
        ):
            return None
        return cls(
            spec_id=spec_id,
            entities={
                str(role): [str(ref) for ref in refs]
                for role, refs in entities.items()
                if isinstance(refs, list)
            },
            first=first,
            last=last,
            gaps=tuple(year for year in stored.get("gaps") or () if type(year) is int),
        )


# The facet axes a frame carries a column for and a `get_data` scope binds
# (`data_mcp.get_data.models.GetDataScope.facets`).
FACET_AXES = ("provenance", "measurementMethod", "unit")

# The contract's facet key (`common.apis.edit.EditFacets`) of each frame column of
# `FACET_AXES`.
FACET_KEYS: Final = {
    "provenance": "provenance",
    "measurementMethod": "measurement_method",
    "unit": "unit",
}


# A converted unit's coordinate text, `currency/prices[/base_year][/deflation_basis]`, as
# dfo-apis' assembler writes a frame's converted `unit` cell
# (`analysis_mcp.opspec.units.coordinate_text`). It names a conversion route 5 states
# as `set.unit`, and no graph node a facet can bind.
_CONVERTED_UNIT = re.compile(
    r"(?P<currency>[A-Z]{3})/(?:current|constant/(?P<base_year>\d{4}))(?:/[a-z_]+)?"
)


def converted_unit(ref: object) -> dict[str, Any] | None:
    """The route 5 unit (`common.apis.edit.EditUnit`) the unit coordinate `ref` names
    when it is a converted unit's text (`_CONVERTED_UNIT`), `{"currency": "USD",
    "prices": "constant", "base_year": 2024}`; `None` for a unit node or anything
    else."""
    if not isinstance(ref, str):
        return None
    match = _CONVERTED_UNIT.fullmatch(ref.removeprefix("dcid:"))
    if match is None:
        return None
    if match["base_year"] is None:
        return {"currency": match["currency"], "prices": "current"}
    return {
        "currency": match["currency"],
        "prices": "constant",
        "base_year": int(match["base_year"]),
    }


def drawn_unit(card: UnitCard, definition: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The converted unit `card` was drawn in (`converted_unit` of its unit facet), which
    route 5 states as `set.unit`, where `definition`, the `/v2` definition on record for
    the dataset it draws, requests no unit of its own; `None` otherwise."""
    if definition_unit_request(definition) is not None:
        return None
    return converted_unit((card.facets or {}).get("unit"))


def bound_facets(card: UnitCard, definition: Mapping[str, Any] | None) -> dict[str, str] | None:
    """The facets a change of `card` binds on the dataset it draws, by the contract's
    facet keys (`FACET_KEYS`), each to one node, so the data API serves the facets the
    card was drawn with (`UnitCard.facets`) and elects none again: each axis
    `definition`, the `/v2` definition on record for that dataset, binds, by the node it
    binds, and each other drawn facet by its ref. A dataset whose definition requests a
    unit, as one in constant prices does, binds none here, and its redraw is checked
    instead (`strayed_facets`). A converted unit is no node, so it binds no facet: route 5
    states it as `set.unit` (`drawn_unit`). `None` when nothing is bound.

    This is the one place a frame's facet columns (`FACET_AXES`) meet a definition's
    facet keys."""
    if definition_unit_request(definition) is not None:
        return None
    own = _ref_facets((definition or {}).get("facets"))
    if own is None:
        return None
    drawn = {
        FACET_KEYS[axis]: ref.removeprefix("dcid:")
        for axis, ref in (card.facets or {}).items()
        if axis in FACET_KEYS and not (axis == "unit" and converted_unit(ref) is not None)
    }
    return {**drawn, **own} or None


def drawn_facets(fact_summary: Mapping[str, Any] | None) -> dict[str, str]:
    """The facet each of `FACET_AXES` every series `fact_summary` lists shares,
    as the series' coordinates name it, by axis: the facets the data API
    elected for the card. An axis the series name more than one value of, as
    a series continuing across methods does, and one they name none of, is
    left out, since binding it would drop part of what the card draws. A
    summary that lists only some series (`series_truncated`) gives none,
    since a series it leaves out may name another facet."""
    if (fact_summary or {}).get("series_truncated"):
        return {}
    series = [s for s in (fact_summary or {}).get("series") or () if isinstance(s, Mapping)]
    found: dict[str, str] = {}
    for axis in FACET_AXES:
        values = {(s.get("coordinates") or {}).get(axis) for s in series if isinstance(s, Mapping)}
        if len(values) == 1 and isinstance(ref := next(iter(values)), str) and ref:
            found[axis] = ref
    return found


def facet_values(view: Mapping[str, Any]) -> dict[str, list[str]]:
    """The values a frame view (`describe_frame`) lists on each axis of
    `FACET_AXES` it states, by axis, refs without the `dcid:` mark, with an
    empty value for each one its `total_count` counts beyond those listed."""
    held: dict[str, list[str]] = {}
    for dimension in view.get("dimensions") or ():
        if isinstance(dimension, Mapping) and dimension.get("name") in FACET_AXES:
            values = [str(v).removeprefix("dcid:") for v in dimension.get("values") or ()]
            count = dimension.get("total_count")
            if type(count) is int and count > len(values):
                values += [""] * (count - len(values))
            held[str(dimension["name"])] = values
    return held


def _pinned_unit(card: UnitCard) -> str | None:
    """The unit ref the sum under `card` pins, without the `dcid:` mark;
    `None` for no pin, and for a converted or composed unit, which binds by
    no ref."""
    pinned = card.total.parameters.get("unit") if card.total is not None else None
    return pinned.removeprefix("dcid:") if isinstance(pinned, str) else None


def root_facets(card: UnitCard, view: Mapping[str, Any]) -> dict[str, str] | None:
    """The facets `card`, a card on a sum, binds on a change: the one value
    each facet axis of its retrieval's frame view (`view`) holds, the unit
    the sum pins (`aggregate` sums that unit's rows alone, so its retrieval
    may hold others), and the facets the card drew. It returns `None` when
    two of these name different values on an axis. `aggregate` refuses a
    retrieval holding several values of any other axis, so a recorded sum's
    retrieval holds one on each."""
    found = {
        axis: values[0]
        for axis, values in facet_values(view).items()
        if len(set(values)) == 1 and values[0]
    }
    if (pinned := _pinned_unit(card)) is not None:
        if found.get("unit", pinned) != pinned:
            return None
        found["unit"] = pinned
    drawn = {axis: ref.removeprefix("dcid:") for axis, ref in (card.facets or {}).items()}
    if any(axis in found and found[axis] != ref for axis, ref in drawn.items()):
        return None
    return {**found, **(card.facets or {})}


def unlike_series(card: UnitCard, view: Mapping[str, Any]) -> str | None:
    """Why the retrieval whose frame view is `view` cannot be summed as the
    card on a sum `card` was: `"mixed"` when an axis of `FACET_AXES` holds
    more than one value, so the sum would add unlike figures; `"other"` when
    it holds one value other than the one `card` was drawn with on that axis
    (`UnitCard.facets`), or than the unit the recorded sum pins, so the sum
    would carry another label. `None` when every axis holds at most one value
    and each is the card's. An axis the view lists no value of passes, and
    `aggregate` still refuses several units it was given no pin for."""
    held = facet_values(view)
    if any(len(set(values)) > 1 for values in held.values()):
        return "mixed"
    expected = {axis: ref.removeprefix("dcid:") for axis, ref in (card.facets or {}).items()}
    if (pinned := _pinned_unit(card)) is not None:
        expected.setdefault("unit", pinned)
    for axis, values in held.items():
        if values and axis in expected and values[0] != expected[axis]:
            return "other"
    return None


def strayed_facets(card: UnitCard, fact_summary: Mapping[str, Any] | None) -> list[str]:
    """The axes of `card`'s bound facets on which a series `fact_summary`
    lists names another facet: what a redraw fetched with the facets bound
    must never show."""
    series = [s for s in (fact_summary or {}).get("series") or () if isinstance(s, Mapping)]
    return [
        axis
        for axis, ref in (card.facets or {}).items()
        if any(
            (named := (s.get("coordinates") or {}).get(axis)) is not None and named != ref
            for s in series
        )
    ]


def one_value(intent: Mapping[str, Any] | None, component: Mapping[str, Any] | None = None) -> bool:
    """Whether a card drawn from `intent` as `component`, the written card, shows
    one value per series, so it draws one period: a stat card, or a bar chart drawn
    one bar per member (`_bar_mode`), whether its select lists the members or leaves
    their dimension unbound. A bar chart of one series draws a bar per period, and a
    line chart and a table draw every period of any number of series. A bar chart
    whose payload states no mode is read from its select, which draws a bar per
    member where it lists a dimension."""
    if (mode := _bar_mode(component)) is not None:
        return mode == "entity"
    if not isinstance(intent, Mapping):
        return False
    select = intent.get("select")
    return intent.get("type") == "stat_card" or (
        intent.get("type") == "bar_chart"
        and isinstance(select, Mapping)
        and any(isinstance(value, list) for value in select.values())
    )


def _naming(select: Mapping[str, Any], refs: Sequence[str]) -> set[str]:
    """The `select` entries naming any of `refs`, `dcid:`-marked or not."""
    shown = set(refs)
    return {
        name
        for name, value in select.items()
        if any(
            isinstance(v, str) and v.removeprefix("dcid:") in shown
            for v in (value if isinstance(value, list) else [value])
        )
    }


def select_entry(select: Mapping[str, Any], role: str) -> str | None:
    """The key of `select`, a chart's select, that names `role`'s places. A
    select is keyed by the frame's dimensions, so the key is the frame column
    the role is served in (`role_column`), else the role's own name. It
    returns `None` when the select names neither."""
    for key in dict.fromkeys((role_column(role), role)):
        if key in select:
            return key
    return None


def _role_entries(select: Mapping[str, Any], role: str | None, refs: Sequence[str]) -> set[str]:
    """The `select` entries naming a role's places: the role's own entry
    (`select_entry`), none where the select leaves its column unbound, and,
    for a role not named, every entry naming any of `refs`."""
    if role is None:
        return _naming(select, refs)
    key = select_entry(select, role)
    return {key} if key is not None else set()


def takes_several(
    intent: Mapping[str, Any] | None,
    refs: Sequence[str],
    others: Sequence[Sequence[str]] = (),
    *,
    role: str | None = None,
    other_roles: Sequence[str] = (),
) -> bool:
    """Whether a role showing places `refs` on the card drawn from `intent`
    can show several, each drawn as its own series, as dfo-apis' assembler
    draws a select (dfo-data-tools' `assembler/resolve.py` and
    `pipeline/candidate.py`). A select entry naming a role's places as a list
    draws one series per place, and so does a place column the select leaves
    unbound. A stat card draws one value, and a table draws any select. A line
    chart takes several unless its select lists another dimension (beside a
    role it leaves unbound, a list of two or more values), since the
    platform refuses a line or bar chart listing two, or another place role
    (`others`, the places each shows) already draws several series, being
    unbound or listed over several places. A bar chart takes several only
    where its listed dimension is the role's, one bar per place. A bar chart
    of one series draws its periods, and a second place would turn it into
    one bar per place at one period."""
    if not isinstance(intent, Mapping):
        return True
    kind = intent.get("type")
    if kind == "stat_card":
        return False
    if kind == "table":
        return True
    select = intent.get("select")
    select = select if isinstance(select, Mapping) else {}
    naming = _role_entries(select, role, refs)
    # The platform binds a list of one value as a listed dimension
    # (`harness.cards.charts.binding.select_binding_ok`), which refuses a second
    # list beside a role's own entry, written as a list once it names several
    # places. A role the select leaves unbound is written no entry
    # (`harness.studio.edit.gate.redrawn_intent`), so beside it a list of one
    # value draws one series per place.
    listed = {
        name
        for name, value in select.items()
        if isinstance(value, list) and (naming or len(value) > 1)
    }
    for index, other in enumerate(others):
        named = _role_entries(
            select, other_roles[index] if index < len(other_roles) else None, other
        )
        if len(other) > 1 and (not named or named & listed):
            return False
    if kind == "bar_chart":
        return bool(listed) and listed <= naming
    return listed <= naming


def _drawn_component(component: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """The platform's drawn payload of the written card `component`, empty for none."""
    drawn = ((component or {}).get("payload") or {}).get("component")
    return drawn if isinstance(drawn, Mapping) else {}


def _bar_mode(component: Mapping[str, Any] | None) -> str | None:
    """What each bar of the written bar chart `component` stands for
    (`category_axis.mode`): `entity`, a member at one period, or `period`. `None` for
    any other card."""
    drawn = _drawn_component(component)
    axis = drawn.get("category_axis")
    if drawn.get("type") != "bar_chart" or not isinstance(axis, Mapping):
        return None
    mode = axis.get("mode")
    return mode if isinstance(mode, str) else None


def drawn_year(component: Mapping[str, Any] | None) -> int | None:
    """The one year a card showing one value per series draws, as the
    platform's drawn payload states it: a stat card's `period`, and the
    `period` of a bar chart drawn one bar per member (`category_axis.mode`
    `entity`). `None` for any other card, or a period that is no year. The
    card's fact summary states no window for such a card."""
    drawn = _drawn_component(component)
    if drawn.get("type") == "stat_card":
        return year(drawn.get("period"))
    return year(drawn["category_axis"].get("period")) if _bar_mode(component) == "entity" else None


def encoded(
    card: UnitCard,
    block: Mapping[str, Any] | None,
    *,
    intent: Mapping[str, Any] | None,
    cut: bool | None = None,
    component: Mapping[str, Any] | None = None,
) -> UnitCard:
    """`card` with its encoding as the card drawn from `intent` fixes it:
    `single` when it shows one value per series (`one_value`), and as `roles`
    each role whose places it shows, the ones `card` already kept, else
    those `block` and its copy bind, each marked with whether it can show
    several places (`takes_several`). `cut` says whether `make_charts` cut
    the card to its largest members; `None` keeps the card's own. A card
    showing one value per series reads the year it draws off `component`,
    the written card (`drawn_year`), else keeps its own. The places each role
    draws are the ones `intent`'s `select` names of its frame's places, else
    all of them (`drawn_places`), and the facets are the ones `component`'s
    fact summary shows (`drawn_facets`), else the card's own."""
    held = chosen_places(card, block) if block is not None else {}
    if block is None:
        shown = dict(card.shown or {})
    elif intent is not None:
        shown = _selected_places(held, intent)
    else:
        shown = drawn_places(card, block)
    if card.roles is not None:
        bound: list[str] = list(card.roles)
    else:
        bound = [role for role, refs in shown.items() if refs]
    # A role the card's sum adds up draws no series of its own.
    drawing = {
        other: refs
        for other, refs in shown.items()
        if refs and (card.total is None or role_column(other) in card.total.group_by)
    }
    roles = {
        role: takes_several(
            intent,
            shown.get(role) or (),
            [refs for other, refs in drawing.items() if other != role],
            role=role,
            other_roles=[other for other in drawing if other != role],
        )
        for role in bound
    }
    single = one_value(intent, component)
    year = (drawn_year(component) if component is not None else card.drawn_year) if single else None
    summary = (component or {}).get("fact_summary") or {}
    facets = {
        **(card.facets or {}),
        **(drawn_facets(summary) if component is not None else {}),
    }
    unread = bool(summary.get("series_truncated")) if component is not None else card.facets_unread
    most = card.most
    if intent is not None:
        type_ = str(intent.get("type") or "")
        view = _drawn_view(component)
        # A table draws rows at each period, so one whose periods cannot be
        # counted states no limit for a role that takes several places. The
        # card's frame is not read, so a day table's periods are the most its
        # window can draw, any day the calendar lacks held, as `decide` sizes
        # a cap before a read (`window_period_bound`).
        draws = (
            None
            if view is None and type_ == "table"
            else chart_draws(
                type_=type_,
                periods=window_period_bound(None, view or {}),
                limits=model_facing_limits.limits(),
            )
        )
        most = {
            role: draws if several else 1
            for role, several in roles.items()
            if draws is not None or not several
        }
    return replace(
        card,
        single=single,
        drawn_year=year,
        roles=roles,
        cut=card.cut if cut is None else cut,
        shown=shown if block is not None else card.shown,
        facets=facets or None,
        most=most,
        facets_unread=unread,
    )


# A period `harness.cards.charts.binding.window_period_bound` counts: a year, a month or a day.
_COUNTED_PERIOD = re.compile(r"\d{4}(?:-\d{2}(?:-\d{2})?)?")


def _drawn_view(component: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The part of a frame view `window_period_bound` reads, for the card `component`
    draws: the first and last period its fact summary states, whole, which a
    table draws rows at, months and days counted as such. It is empty when
    the summary states none, and `None` when it states periods
    `window_period_bound` cannot count, such as quarters, or two of different
    grains."""
    window = ((component or {}).get("fact_summary") or {}).get("window") or {}
    start, end = window.get("start"), window.get("end")
    if not isinstance(start, str) or not isinstance(end, str):
        return {}
    if (
        _COUNTED_PERIOD.fullmatch(start)
        and _COUNTED_PERIOD.fullmatch(end)
        and len(start) == len(end)
    ):
        return {"coverage": [start, end]}
    return None


def _selected_places(
    held: Mapping[str, list[str]], intent: Mapping[str, Any] | None
) -> dict[str, list[str]]:
    """The places each role of `held`, the card's frame places by role, draws
    on the card drawn from `intent`: the ones its `select` entry for the role
    names, in the entry's order, else every place the frame holds."""
    select = (intent or {}).get("select")
    select = select if isinstance(select, Mapping) else {}
    shown: dict[str, list[str]] = {}
    for role, refs in held.items():
        key = select_entry(select, role)
        value = select.get(key) if key is not None else None
        named = [
            v.removeprefix("dcid:")
            for v in (value if isinstance(value, list) else [value])
            if isinstance(v, str)
        ]
        picked = [ref for ref in dict.fromkeys(named) if ref in refs]
        shown[role] = picked or list(refs)
    return shown


def unit_card(
    component: Mapping[str, Any],
    lineage: CardLineage | None,
    blocks: ConversationBlocks | None = None,
    *,
    total: SummedFrame | None = None,
) -> UnitCard | None:
    """The `UnitCard` of `component`, a written card, drawn from `lineage`;
    `None` when the card does not draw one retrieval's own frame, or the sum
    `total` of it (`read_summed_frame`), or its arguments cannot be read. A
    card on the sum reads the retrieval under it as a card on the
    retrieval's own frame does, and keeps the sum (`UnitCard.total`).

    The card reads the served spec when `blocks`, the Search blocks the
    conversation keeps by spec_id (`ConversationBlocks`), hold one for it.
    Otherwise it reads the spec the retrieval asked for
    (`ProvenanceInput.requested_spec_id`) when the definition the retrieval
    was served under differs from the `/v2` definition on record for that
    spec's dataset (`ConversationBlocks.definition`) only in what an edit of its
    places, years and the card's facets sets: the card draws the served dataset
    (`UnitCard.dataset_id`), with the places the served definition binds
    (`_places_over`) under the block's own roles, labelled by the names the
    retrieval resolved them by (`get_data`'s `entity_labels`). A served
    definition equal to the requested spec's draws the spec itself, as a
    converted card's stored version 1 version does: its dataset has no block,
    and its definition is the `/v2` one it was imported to. A retrieval
    recorded without the requested spec reads the one block that
    matches so; with several, or none, it reads its own spec and offers no
    change. A served definition that differs in anything else offers no
    change, facets the card was not drawn with among them."""
    if lineage is None or len(lineage.lineage) != 1:
        return None
    (member,) = lineage.lineage
    served = member.served_ref
    own = lineage.frame in {
        (member.spec_id, member.content_version),
        (served["spec_id"], served["content_version"]),
    }
    summed = (
        total is not None
        and total.frame == lineage.frame
        and total.served == (served["spec_id"], served["content_version"])
    )
    if not own and not summed:
        return None
    inputs = (component.get("provenance") or {}).get("inputs") or []
    spec_id = served["spec_id"]
    drawn = spec_id if own else lineage.frame[0]
    if len(inputs) != 1 or not spec_id or inputs[0].get("spec_id") != drawn:
        return None
    card = _retrieval_card(member, spec_id, blocks, fact_summary=component.get("fact_summary"))
    return replace(card, total=total) if card is not None and not own else card


def _retrieval_card(
    member: ProvenanceInput,
    spec_id: str,
    blocks: ConversationBlocks | None,
    *,
    fact_summary: Mapping[str, Any] | None,
) -> UnitCard | None:
    """The `UnitCard` of a card reading retrieval `member`, served under
    `spec_id`, as `unit_card` reads it. `fact_summary` is the written card's,
    whose drawn facets (`drawn_facets`) every later fetch of the card binds
    (`bound_facets`). The served definition is the `/v2` definition on record for the
    version's dataset (`ConversationBlocks.definition`).

    Raises:
        RetrievedError: If `member`'s manifest is not a version result.
    """
    retrieved = parse_retrieved(member.manifest)
    args = retrieval_arguments(retrieved)
    nouns = role_nouns(retrieved)
    if blocks is None or blocks.get(spec_id) is not None:
        return UnitCard(spec_id=spec_id, args=args, nouns=nouns)
    served_definition = blocks.definition(retrieved.version.dataset.id)
    drawn = drawn_facets(fact_summary) or None

    def places_of(base_id: str, block: Mapping[str, Any] | None) -> dict[str, list[str]] | None:
        if block is None:
            return None
        return _places_over(
            blocks.definition(base_id),
            served_definition,
            bound=drawn or {},
            roles=_block_roles(block),
        )

    requested = member.requested_spec_id
    if requested is not None:
        places = places_of(requested, blocks.get(requested))
        matched = [(requested, places)] if places is not None else []
    else:
        matched = [
            (base_id, places)
            for base_id, block in blocks.items()
            if (places := places_of(base_id, block)) is not None
        ]
    if len(matched) != 1:
        return UnitCard(spec_id=spec_id, args=args, nouns=nouns)
    ((base_id, places),) = matched
    named = retrieved.entity_labels
    labels = {
        ref: str(named[ref])
        for refs in places.values()
        for ref in refs
        if isinstance(named.get(ref), str) and named[ref]
    }
    return UnitCard(
        spec_id=base_id,
        args=args,
        dataset_id=spec_id if spec_id != base_id else None,
        places=places or None,
        labels=labels or None,
        nouns=nouns,
    )


def retrieval_arguments(retrieved: Retrieved) -> dict[str, Any]:
    """The `get_data` arguments, `spec_id` aside, that read `retrieved`:
    `place_types` when its frame carries the places' types, else none."""
    return {"place_types": True} if retrieved.place_types else {}


def role_nouns(retrieved: Retrieved) -> dict[str, dict[str, str]] | None:
    """What a retrieval's served data calls each role's places, by role, from
    its version's `dimensions`: each entry's `noun`, keyed by the flow axis it
    sits on (`axis`, `origin` or `destination`, the role a block names) and by
    its own column `name`, keeping the forms it states as non-empty strings.
    `None` where no entry states one."""
    nouns: dict[str, dict[str, str]] = {}
    for dimension in retrieved.version.dimensions:
        forms = _read_forms(dimension.noun)
        if forms is None:
            continue
        for key in (dimension.name, dimension.axis):
            if key:
                nouns[key] = forms
    return nouns or None


def _read_forms(noun: Any) -> dict[str, str] | None:
    """The `singular` and `plural` of `noun` that are non-empty strings, `None`
    for neither."""
    if not isinstance(noun, Mapping):
        return None
    forms = {
        form: noun[form]
        for form in ("singular", "plural")
        if isinstance(noun.get(form), str) and noun[form].strip()
    }
    return forms or None


def _read_nouns(stored: Any) -> dict[str, dict[str, str]] | None:
    """The `UnitCard.nouns` `as_json` wrote, `None` for anything else."""
    if not isinstance(stored, Mapping):
        return None
    nouns = {str(role): forms for role, noun in stored.items() if (forms := _read_forms(noun))}
    return nouns or None


def _ref_facets(facets: Any) -> dict[str, str] | None:
    """The ref each axis of a `/v2` definition's `facets` binds, by axis, `{}`
    for none; `None` when one binds no ref."""
    if facets is None:
        return {}
    if not isinstance(facets, Mapping):
        return None
    refs: dict[str, str] = {}
    for axis, ref in facets.items():
        if not isinstance(ref, str) or not ref:
            return None
        refs[str(axis)] = ref
    return refs


# The members of a `/v2` definition a change of a card's places or years sets: the
# places on each role (`roles`), the years (`window`), and the roles left open, which
# places on a role close (`open_roles`).
_SCOPE_MEMBERS = frozenset({"roles", "window", "open_roles"})


# The role a block keys the places of each `/v2` definition role noun under where the
# block binds no place on that role, the inverse of `definition_role`.
_NOUN_ROLES = {noun: role for role, noun in DEFINITION_ROLES.items()}


def roles_left_open(open_roles: Iterable[str], places: Mapping[str, Any]) -> list[str]:
    """`open_roles`, the roles a `/v2` definition leaves open, less each one `places`,
    its places by role noun, binds, a role named by its noun or by a role key on
    its axis (`definition_role`), as the data API closes them."""
    return [
        role for role in open_roles if role not in places and definition_role(role) not in places
    ]


def _block_roles(block: Mapping[str, Any]) -> dict[str, str]:
    """The role `block` keys the places of each `/v2` definition role noun under
    (`definition_role`), by noun."""
    return {definition_role(role): role for role in block_places(block)}


def _places_over(
    base: Any, served: Any, *, bound: Mapping[str, str], roles: Mapping[str, str]
) -> dict[str, list[str]] | None:
    """The places the `/v2` definition `served`, route 5's copy of the `/v2` definition
    `base`, binds where they differ from `base`'s, keyed by the role a card names them
    under, `roles`'s for each noun and the axis's own name for any other
    (`_NOUN_ROLES`), refs bare; `{}` where they do not differ; `None` where the two
    differ in anything an edit of places, years and the card's facets does not set
    (`_differ_by_scope`)."""
    if not _differ_by_scope(base, served, bound=bound):
        return None
    places = served.get("roles")
    if places == base.get("roles") or not isinstance(places, Mapping):
        return {}
    return {
        roles.get(noun) or _NOUN_ROLES.get(noun, noun): [str(ref) for ref in refs]
        for noun, refs in places.items()
    }


def _differ_by_scope(base: Any, served: Any, *, bound: Mapping[str, str]) -> bool:
    """Whether `served` and `base`, two `/v2` definitions, differ only as a route 5 edit
    of `base`'s places, years and facets makes them differ: in their places (`roles`, a
    mapping), their years (`window`, one `identity_window` reads, so no window reads as
    every year), and the roles they leave open, which places on a role close, so
    `served` leaves open the roles `base` does less each one its places bind
    (`roles_left_open`).

    Facets may differ only as a fetch binding the card's drawn facets does
    (`bound_facets`), so each facet `base` binds, `served` binds alike, and each
    other one `served` binds, `bound` binds to the same ref, where `bound` is the
    drawn facets a later fetch of the card binds, by frame column (`FACET_KEYS` maps
    each to its definition key). Every later fetch of the card binds its drawn facets
    again, and a unit change binds a unit of its own. A facet the drawn facets leave
    out would go unbound on that fetch, and the data API could elect another source,
    so such a served definition matches no block."""
    if not (isinstance(base, Mapping) and isinstance(served, Mapping)):
        return False
    if not is_version_2(base) or not is_version_2(served):
        return False
    places = served.get("roles")
    moved = places != base.get("roles")
    own_open = base.get("open_roles") or []
    left = roles_left_open(own_open, places) if moved and isinstance(places, Mapping) else own_open
    refs, own = _ref_facets(served.get("facets")), _ref_facets(base.get("facets"))
    keyed = {FACET_KEYS.get(axis, axis): ref for axis, ref in bound.items()}
    return (
        all(
            base.get(member) == served.get(member)
            for member in (set(base) | set(served)) - _SCOPE_MEMBERS - {"facets"}
        )
        and (not moved or isinstance(places, Mapping))
        and list(served.get("open_roles") or []) == left
        and identity_window(served) is not None
        and refs is not None
        and own is not None
        and all(refs.get(axis) == ref for axis, ref in own.items())
        and all(
            str(keyed.get(axis, "")).removeprefix("dcid:") == ref.removeprefix("dcid:")
            for axis, ref in refs.items()
            if axis not in own
        )
    )


class ConversationBlocks(Mapping[str, Mapping[str, Any]]):
    """Every Search block the conversation keeps, by spec_id, with `extra`
    over them: the open turn's (`turn_specs`), else the newest an earlier
    turn's record kept, as `stored_block` reads one. A lookup reads the one
    block asked for; only iterating reads them all. `definitions` looks up the
    `/v2` definition on record for a dataset
    (`harness.turn.conversation.state.ConversationState.held_definition`), which
    no block holds (`definition`)."""

    def __init__(
        self,
        turn_specs: Mapping[str, Any],
        turns: list[dict[str, Any]],
        extra: Mapping[str, Any] | None = None,
        *,
        definitions: Callable[[str], Mapping[str, Any] | None] | None = None,
    ) -> None:
        self._turn_specs, self._turns, self._extra = turn_specs, turns, extra or {}
        self._definitions = definitions

    def definition(self, spec_id: str) -> Mapping[str, Any] | None:
        """The `/v2` definition on record for the dataset `spec_id`; `None` where
        none is, or the blocks were read with no lookup of definitions."""
        return self._definitions(spec_id) if self._definitions is not None else None

    def __getitem__(self, spec_id: str) -> Mapping[str, Any]:
        block = self._extra.get(spec_id)
        if not isinstance(block, Mapping):
            block = stored_block(self._turn_specs, self._turns, spec_id)
        if block is None:
            raise KeyError(spec_id)
        return block

    def _all(self) -> dict[str, Mapping[str, Any]]:
        blocks: dict[str, Mapping[str, Any]] = {}
        for turn in self._turns:
            blocks.update(
                {k: v for k, v in (turn.get("specs") or {}).items() if isinstance(v, Mapping)}
            )
        blocks.update({k: v for k, v in self._turn_specs.items() if isinstance(v, Mapping)})
        blocks.update({k: v for k, v in self._extra.items() if isinstance(v, Mapping)})
        return blocks

    def __iter__(self) -> Iterator[str]:
        return iter(self._all())

    def __len__(self) -> int:
        return len(self._all())


def year(value: Any) -> int | None:
    """The calendar year `value`, a fact summary's period, names: its first
    four digits when it opens on them, else `None`."""
    return period_year(str(value)) if isinstance(value, int | str) else None


def drawn_places(card: UnitCard, block: Mapping[str, Any]) -> dict[str, list[str]]:
    """The places each role of `card` draws, by ref: the ones kept when it was
    drawn (`UnitCard.shown`), else every place its frame holds
    (`chosen_places`)."""
    held = chosen_places(card, block)
    if card.shown is None:
        return held
    return {role: list(card.shown.get(role) or refs) for role, refs in held.items()}


def chosen_places(card: UnitCard, block: Mapping[str, Any]) -> dict[str, list[str]]:
    """The places each role of `card`'s frame holds, by ref: the ones the copy it
    draws binds (`UnitCard.places`), else its block's (`block_places`)."""
    if card.places is not None:
        return {role: list(refs) for role, refs in card.places.items()}
    return block_places(block)


def block_places(block: Mapping[str, Any]) -> dict[str, list[str]]:
    """The places `block` binds by role: the places the names of the part it keeps say
    the part serves (`served_places`), by the column each sits on."""
    places: dict[str, list[str]] = {}
    for entity in served_places(block):
        places.setdefault(entity.role, []).append(entity.ref)
    return places


def stored_block(
    turn_specs: Mapping[str, Any], turns: list[dict[str, Any]], spec_id: str
) -> dict[str, Any] | None:
    """The Search block of `spec_id`: the open turn's (`turn_specs`), else the
    newest one an earlier turn's record kept; `None` when none did."""
    block = turn_specs.get(spec_id)
    if isinstance(block, dict):
        return block
    for turn in reversed(turns):
        block = (turn.get("specs") or {}).get(spec_id)
        if isinstance(block, dict):
            return block
    return None
