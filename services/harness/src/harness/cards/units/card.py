"""Whether a card's unit, years or places can change, and the pieces that change it.

A card can change when it draws one `get_data` retrieval's frame, or one sum of it by year. Each
change edits the dataset the card draws, which can be route 5's copy of the spec Search answered, so
a change of one axis keeps what an earlier one set on another.

A card on a sum cannot change its unit. A role the sum adds up changes only while the card shows one
place for it, since other places would give another sum under the same title.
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

# No digest, listing or recall states it.
CARD_UNIT_KEY = "unit_card"

logger = logging.getLogger(__name__)


# The parameters `aggregate` takes besides its frame (`analysis_mcp.opspec.models.AggregateOpSpec`).
# A recorded step naming another cannot be called again.
_AGGREGATE_PARAMETERS = frozenset(
    {"aggregation", "group_by", "unit", "allow_sparse_breakdowns", "leave_out"}
)

# The members of a recorded mint scope that a change's `get_data` scope states again.
_ROOT_SCOPE_MEMBERS = frozenset({"entities", "window", "facets"})


@dataclass(frozen=True)
class SummedFrame:
    """The one `aggregate` call a card's derived frame was computed by.

    `root` is the retrieval frame as the runner recorded it, and `served` the pair the data API
    serves it under. They can differ from each other and from the lineage's key, and only `served`
    names the retrieval on both sides and can be described. `parameters` leave out what dfo-apis
    filled in.
    """

    frame: tuple[str, str]
    root: tuple[str, str]
    served: tuple[str, str]
    parameters: dict[str, Any]

    @property
    def group_by(self) -> tuple[str, ...]:
        return tuple(self.parameters.get("group_by") or ())

    @property
    def left_out_columns(self) -> frozenset[str]:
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
        if not isinstance(stored, Mapping):
            return None
        frame, root = _pair(stored.get("frame")), _pair(stored.get("root"))
        served, parameters = _pair(stored.get("served")), stored.get("parameters")
        if frame is None or root is None or served is None or not isinstance(parameters, Mapping):
            return None
        return cls(frame=frame, root=root, served=served, parameters=dict(parameters))


def _pair(value: Any) -> tuple[str, str] | None:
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
    """The sum `recipe` records, or `None` when it is not one sum by year of one retrieval that can
    be called again as recorded.
    """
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
    """The sum a card drawn from `lineage` shows, read from the stored recipe. `None` also when the
    recipe cannot be read, so such a card offers no change. The recipe's root and the lineage
    match only by the `served` pair, since each has the frame under another key.
    """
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
    """The frame column the places of `role` are served in."""
    axis = IDENTITY_KEY_AXES.get(role)
    if axis == "place":
        return PLACE_ROLE
    return FLOW_ROLE_COLUMNS[axis] if axis is not None else role


@dataclass(frozen=True)
class UnitCard:
    """A card that can change, with its encoding, fixed when it is drawn.

    `spec_id` names the Search block a change is admitted against, and `dataset_id` the dataset
    drawn where that is route 5's copy, with `places` and `years` for what the copy binds and the
    block does not state. `facets` are bound on a change, so the data API elects none again; with
    `facets_unread` a plain card offers no years or places, since nothing would keep them.

    `roles`, `shown` and `facets` are `None` on a record that lacks them, which offers no years or
    places. Nor does a card `cut` to its largest members, since another year or place has others, or
    a sum that leaves someone out with no `left_out` words.
    """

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
        return self.dataset_id or self.spec_id

    def fetch_args(self, spec_id: str, *, edit: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The `get_data` arguments that fetch `spec_id` as this card's frame was, under a route 5
        `edit`.
        """
        return {"spec_id": spec_id, **self.args, **({EDIT_ARG: dict(edit)} if edit else {})}


def _read_places(stored: Any) -> dict[str, list[str]] | None:
    if not isinstance(stored, Mapping) or not stored:
        return None
    return {
        str(role): [str(ref) for ref in refs]
        for role, refs in stored.items()
        if isinstance(refs, list)
    }


@dataclass(frozen=True)
class ScopeYears:
    """`entities` are refs without the `dcid:` mark."""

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


# The facet axes a frame has a column for and a `get_data` scope binds.
FACET_AXES = ("provenance", "measurementMethod", "unit")

# The contract's facet key (`common.apis.edit.EditFacets`) of each frame column.
FACET_KEYS: Final = {
    "provenance": "provenance",
    "measurementMethod": "measurement_method",
    "unit": "unit",
}


# Must match `analysis_mcp.opspec.units.coordinate_text`. It names a conversion route 5 states as
# `set.unit`, and no graph node a facet can bind.
_CONVERTED_UNIT = re.compile(
    r"(?P<currency>[A-Z]{3})/(?:current|constant/(?P<base_year>\d{4}))(?:/[a-z_]+)?"
)


def converted_unit(ref: object) -> dict[str, Any] | None:
    """The route 5 unit a converted unit's text names, `None` for a unit node."""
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
    """The converted unit `card` was drawn in, where the dataset's `definition` requests no unit."""
    if definition_unit_request(definition) is not None:
        return None
    return converted_unit((card.facets or {}).get("unit"))


def bound_facets(card: UnitCard, definition: Mapping[str, Any] | None) -> dict[str, str] | None:
    """A dataset whose definition requests a unit binds none here, and its redraw is checked instead
    (`strayed_facets`). A converted unit is no node, so it binds no facet.
    """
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
    """The facet of each axis every listed series shares. An axis with several values is left out,
    since binding it would drop part of what the card draws. A truncated summary gives none,
    since a series it leaves out may name another facet.
    """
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
    """Each value counted beyond those listed has an empty one."""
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
    """The unit ref the sum pins, `None` for a converted or composed unit, which binds by no ref."""
    pinned = card.total.parameters.get("unit") if card.total is not None else None
    return pinned.removeprefix("dcid:") if isinstance(pinned, str) else None


def root_facets(card: UnitCard, view: Mapping[str, Any]) -> dict[str, str] | None:
    """The facets a card on a sum binds on a change, `None` when two sources name different values
    on an axis. The pinned unit counts, since `aggregate` sums that unit's rows alone and its
    retrieval may have others.
    """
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
    """Why a retrieval cannot be summed as `card` was: `"mixed"` when an axis has several values, so
    the sum would add unlike figures, or `"other"` when its one value is not the card's. An axis
    with no listed value passes.
    """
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
    """The axes on which a redraw shows another facet than the card's, which it must never do."""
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
    """A stat card, or a bar chart of one bar per member. With no mode, the select is read."""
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
    """The key of `select` that names `role`'s places: its frame column, else its name."""
    for key in dict.fromkeys((role_column(role), role)):
        if key in select:
            return key
    return None


def _role_entries(select: Mapping[str, Any], role: str | None, refs: Sequence[str]) -> set[str]:
    """The `select` entries naming a role's places, or any of `refs` for a role not named."""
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
    """Whether a role showing places `refs` can show several, each as its series. It must follow how
    dfo-apis draws a select (`assembler/resolve.py` and `pipeline/candidate.py` in
    dfo-data-tools).

    A line or bar chart listing two dimensions is refused. A bar chart of one series draws its
    periods, and a second place would turn it into one bar per place at one period.
    """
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
    # The platform binds a list of one value as a listed dimension, which refuses a second list
    # beside it. A role the select leaves unbound is written no entry, so beside it a list of one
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
    drawn = ((component or {}).get("payload") or {}).get("component")
    return drawn if isinstance(drawn, Mapping) else {}


def _bar_mode(component: Mapping[str, Any] | None) -> str | None:
    """What each bar stands for: `entity`, a member at one period, or `period`."""
    drawn = _drawn_component(component)
    axis = drawn.get("category_axis")
    if drawn.get("type") != "bar_chart" or not isinstance(axis, Mapping):
        return None
    mode = axis.get("mode")
    return mode if isinstance(mode, str) else None


def drawn_year(component: Mapping[str, Any] | None) -> int | None:
    """Read from the drawn payload, since the card's fact summary states no window."""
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
    """`card` with its encoding as the card drawn from `intent` fixes it. `cut` says whether
    `make_charts` cut it to its largest members. `cut` of `None`, and anything `component` does
    not state, keep the card's.
    """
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
    # A role the card's sum adds up draws no series.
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
        # A table whose periods cannot be counted states no limit for a role. Its frame is not read,
        # so a day table counts the most periods its window can draw.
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


# A period `window_period_bound` counts: a year, a month or a day.
_COUNTED_PERIOD = re.compile(r"\d{4}(?:-\d{2}(?:-\d{2})?)?")


def _drawn_view(component: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The part of a frame view `window_period_bound` reads. Empty when the summary states no
    periods, and `None` when it states ones that cannot be counted, such as quarters.
    """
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
    """The places each role draws: those its `select` entry names, in order, else all its frame has."""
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
    """The `UnitCard` of a written card, `None` when it does not draw one retrieval's frame or the
    sum `total` of it.

    A served spec with no Search block is read as the requested spec when their definitions differ
    only in what an edit of places, years and the card's facets sets. A retrieval recorded without
    the requested spec reads the one block that matches so. Any other difference offers no change.
    """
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
    """Raises `RetrievedError` if the member's manifest is not a version result."""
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
    """`place_types` when the frame has the places' types, else none."""
    return {"place_types": True} if retrieved.place_types else {}


def role_nouns(retrieved: Retrieved) -> dict[str, dict[str, str]] | None:
    """What the served data calls each role's places, keyed by flow axis and by column."""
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
    if not isinstance(noun, Mapping):
        return None
    forms = {
        form: noun[form]
        for form in ("singular", "plural")
        if isinstance(noun.get(form), str) and noun[form].strip()
    }
    return forms or None


def _read_nouns(stored: Any) -> dict[str, dict[str, str]] | None:
    if not isinstance(stored, Mapping):
        return None
    nouns = {str(role): forms for role, noun in stored.items() if (forms := _read_forms(noun))}
    return nouns or None


def _ref_facets(facets: Any) -> dict[str, str] | None:
    """The ref each axis of `facets` binds, `None` when one binds no ref."""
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


# What a change of places or years sets. Places on a role close it, so `open_roles` changes too.
_SCOPE_MEMBERS = frozenset({"roles", "window", "open_roles"})


# For a role noun the block binds no place on.
_NOUN_ROLES = {noun: role for role, noun in DEFINITION_ROLES.items()}


def roles_left_open(open_roles: Iterable[str], places: Mapping[str, Any]) -> list[str]:
    """`open_roles` less each one `places` binds, as the data API closes them."""
    return [
        role for role in open_roles if role not in places and definition_role(role) not in places
    ]


def _block_roles(block: Mapping[str, Any]) -> dict[str, str]:
    return {definition_role(role): role for role in block_places(block)}


def _places_over(
    base: Any, served: Any, *, bound: Mapping[str, str], roles: Mapping[str, str]
) -> dict[str, list[str]] | None:
    """The places `served` binds where they differ from `base`'s, by the role a card names them
    under. `None` where the two differ in anything an edit of places, years and the card's facets
    does not set.
    """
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
    """Whether two definitions differ only as a route 5 edit of places, years and facets makes them.

    An extra facet has to be one of `bound`, the drawn facets every later fetch binds. Any other
    would go unbound on that fetch, and the data API could elect another source. An unreadable
    window is no match, so that none reads as every year.
    """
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
    """A lookup reads the one block asked for; only iterating reads them all."""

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
        """The `/v2` definition on record for the dataset `spec_id`, which no block has."""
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
    """The first four digits of a period that opens on them, else `None`."""
    return period_year(str(value)) if isinstance(value, int | str) else None


def drawn_places(card: UnitCard, block: Mapping[str, Any]) -> dict[str, list[str]]:
    """The places each role of `card` draws: those kept when it was drawn, else all its frame has."""
    held = chosen_places(card, block)
    if card.shown is None:
        return held
    return {role: list(card.shown.get(role) or refs) for role, refs in held.items()}


def chosen_places(card: UnitCard, block: Mapping[str, Any]) -> dict[str, list[str]]:
    """The places each role of the frame has: those the copy it draws binds, else its block's."""
    if card.places is not None:
        return {role: list(refs) for role, refs in card.places.items()}
    return block_places(block)


def block_places(block: Mapping[str, Any]) -> dict[str, list[str]]:
    places: dict[str, list[str]] = {}
    for entity in served_places(block):
        places.setdefault(entity.role, []).append(entity.ref)
    return places


def stored_block(
    turn_specs: Mapping[str, Any], turns: list[dict[str, Any]], spec_id: str
) -> dict[str, Any] | None:
    """The open turn's Search block of `spec_id`, else the newest an earlier turn kept."""
    block = turn_specs.get(spec_id)
    if isinstance(block, dict):
        return block
    for turn in reversed(turns):
        block = (turn.get("specs") or {}).get(spec_id)
        if isinstance(block, dict):
            return block
    return None
