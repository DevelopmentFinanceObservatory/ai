"""The vocabulary the harness reads a part's scope choices in, and the records it keeps of them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal, NamedTuple, get_args

from common.apis.composite import year_spans, years_of
from data_mcp.search.scope import ScopeAxis
from pydantic import Field

from harness.plan.search.answer import joined_sources, named_facet
from harness.plan.search.groups import ANSWER_ENTRY_KEY
from harness.plan.terms.records import StrictModel

PROVIDER_AXIS = "flow_scope"

# An option missing here is named by the label its provider choice gives it.
PROVIDER_OPTION_LABELS: Mapping[str, str] = {
    "flow_scope:bilateral": "bilateral aid only",
    "flow_scope:multilateral": "core contributions to multilateral agencies",
    "flow_scope:inclusive": "bilateral aid plus imputed multilateral aid",
    "flow_scope:contributions": "bilateral aid plus core contributions to multilateral agencies",
}

# Whose spending a provider option counts. `inclusive` adds imputed shares of multilateral spending,
# `contributions` core contributions to multilaterals, as DAC1's totals count them.
ProviderScope = Literal["bilateral", "inclusive", "contributions", "multilateral"]

# Core contributions count in the year a donor pays them, the imputed share as organisations spend.
ProviderStream = Literal["bilateral", "core_contributions", "imputed_multilateral"]

# The scopes do not nest by name: the multilateral scope has no bilateral flows.
PROVIDER_STREAMS: Mapping[ProviderScope, frozenset[ProviderStream]] = {
    "bilateral": frozenset({"bilateral"}),
    "inclusive": frozenset({"bilateral", "imputed_multilateral"}),
    "contributions": frozenset({"bilateral", "core_contributions"}),
    "multilateral": frozenset({"core_contributions"}),
}

# Core contributions and the imputed share are one money, as it is paid in and as it is spent.
# Neither contains the other, yet two figures counting one each count that money twice.
ProviderMoney = Literal["bilateral", "multilateral"]
_STREAM_MONEY: Mapping[ProviderStream, ProviderMoney] = {
    "bilateral": "bilateral",
    "core_contributions": "multilateral",
    "imputed_multilateral": "multilateral",
}


def holds_streams(scope: ProviderScope, other: ProviderScope) -> bool:
    """Whether a figure counted on `scope` has every stream one counted on `other` has."""
    return PROVIDER_STREAMS[other] <= PROVIDER_STREAMS[scope]


# The money a figure of reporters' own flows counts. It is bilateral, or either kind where the
# reporters may be multilateral organisations, since their outflows spend the core contributions
# their funders paid them.
BILATERAL_REPORTERS: frozenset[ProviderMoney] = frozenset({"bilateral"})
ANY_REPORTERS: frozenset[ProviderMoney] = frozenset(get_args(ProviderMoney))


def scope_money(
    scope: ProviderScope | None, *, own_flows: frozenset[ProviderMoney]
) -> frozenset[ProviderMoney]:
    """The money `scope` counts, its bilateral stream counting `own_flows`. `None` may count any.

    A multilateral's outflows count multilateral money.
    """
    if scope is None:
        return ANY_REPORTERS
    return frozenset(
        money
        for stream in PROVIDER_STREAMS[scope]
        for money in (own_flows if stream == "bilateral" else {_STREAM_MONEY[stream]})
    )


YearSpan = tuple[int, int]


class BlockDataset(NamedTuple):
    """The dataset a spec block counts from. One counting from several has a `title` but no `ref`."""

    ref: str | None
    title: str | None

    @property
    def name(self) -> str | None:
        """The title, else the last part of the ref (`OECDDAC1`)."""
        return self.title or (self.ref.rsplit("/", 1)[-1] if self.ref else None)


def block_dataset(block: Mapping[str, Any] | None) -> BlockDataset:
    part = (block or {}).get(ANSWER_ENTRY_KEY)
    if not isinstance(part, Mapping):
        return BlockDataset(None, None)
    source = named_facet(part, "source")
    if source is None:
        return BlockDataset(None, joined_sources(part))
    return BlockDataset(source["ref"], source["label"])


def option_axis(option_id: str) -> str:
    return option_id.split(":", 1)[0]


def in_compile_order(option_ids: Iterable[str]) -> tuple[str, ...]:
    """The order one compile moves a dataset onto the options: whose spending it counts goes last."""
    return tuple(sorted(option_ids, key=lambda o: (option_axis(o) == PROVIDER_AXIS, o)))


AXIS_ABSENT = "axis_absent"


def dropped_changed_nothing(cause: str, option_id: str, active: str | None) -> bool:
    """Whether an entry Search dropped has no axis on the part, or is the option the axis already
    has.
    """
    return cause == AXIS_ABSENT or active == option_id


class StatedDrop(NamedTuple):
    """An option a search's words state that the part did not apply.

    `served` is `None` where the part has no choice on the axis. `available` says a compile of the
    part can count the stated option.
    """

    axis: str
    requested: str
    served: str | None
    cause: str
    why: str | None
    available: bool


WholeAxis = Literal["flow_scope", "donor", "recipient"]


# The axes of a block the planner's words settled rather than the user's. The block is the one
# source of truth for them. A block Search answers afresh has none, so a switch drops the switched
# axis from it and keeps the others.
PLANNER_AXES_BLOCK_KEY = "_planner_axes"


def planner_axes(block: Mapping[str, Any] | None) -> frozenset[str]:
    return frozenset((block or {}).get(PLANNER_AXES_BLOCK_KEY) or ())


def mark_planner_axes(digest: dict[str, Any], axes: Iterable[str]) -> None:
    marked = sorted(set(axes))
    if not marked:
        return
    for holder in (digest, *(digest.get("part_digests") or ())):
        if isinstance(holder.get("spec_block"), Mapping):
            holder["spec_block"] = {**holder["spec_block"], PLANNER_AXES_BLOCK_KEY: marked}


class ServedRole(StrictModel):
    """The entities a served frame binds on one role: how many are members,
    which are the part's regional residual buckets, and whether the fetch
    `narrowed` the role to fewer members than the part's compiled identity
    binds (a fetch of one country of a region), when no option of the part
    describes what it served."""

    role: str
    members: int
    residuals: tuple[str, ...] = Field(default=(), exclude_if=lambda refs: not refs)
    narrowed: bool = Field(default=False, exclude_if=lambda narrowed: not narrowed)


class ServedComponent(StrictModel):
    """One series the served figures were drawn from, with the years its
    frame covers; `periods` is `None` when the manifest states no window."""

    role: str
    periods: tuple[YearSpan, ...] | None = None


class ServedScope(StrictModel):
    """How the figures one retrieval served were counted.

    `spec_id` is the definition the frame was minted for, which a fetch
    narrowed by places or period mints apart from the part's own.
    `measured_property` and `netting_basis` are the served identity's
    measure and netting slot, `None` when it binds none.
    """

    spec_id: str
    roles: tuple[ServedRole, ...]
    measured_property: str | None = None
    netting_basis: str | None = None
    components: tuple[ServedComponent, ...]

    def composite_clause(self) -> tuple[ScopeAxis, str] | None:
        """What a composite frame's components count, with the axis it speaks for, `None` for one
        served whole.

        For example "bilateral plus imputed multilateral" with its years, or "net to 2017, grant
        equivalents from 2018".
        """
        years = {served.role: years_of(served.periods or ()) for served in self.components}
        if years.keys() == {"bilateral", "imputed"}:
            held = sorted(years["bilateral"] | years["imputed"])
            served_years = f", {_years_text(held)}" if held else ""
            return PROVIDER_AXIS, f"bilateral plus imputed multilateral{served_years}"
        if years.keys() and years.keys() <= {"headline_net", "headline_ge"}:
            pieces = []
            if net := years.get("headline_net"):
                pieces.append(f"net to {max(net)}")
            if grant := years.get("headline_ge"):
                pieces.append(f"grant equivalents from {min(grant)}")
            return ("measure_basis", ", ".join(pieces)) if pieces else None
        return None


def _years_text(years: list[int]) -> str:
    """Sorted, distinct `years` as runs: "2011 to 2024", or "2005, 2011 to 2024"."""
    return ", ".join(
        str(first) if first == last else f"{first} to {last}" for first, last in year_spans(years)
    )
