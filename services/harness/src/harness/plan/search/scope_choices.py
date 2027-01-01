"""The scope vocabulary the harness reads a part's scope choices in, and the records it keeps of them.

A `/v2` part states how it was counted on each rule axis as its alternatives
(`harness.plan.search.alternatives`). This module holds what those readers share: whose
spending each provider option counts (`PROVIDER_STREAMS`, `scope_money`), the dataset a
spec block counts from (`block_dataset`), an option id's axis (`option_axis`), an option
a search's words stated that the part did not apply (`StatedDrop`), and the axes the
planner's own words settled on a pin (`PLANNER_AXES_BLOCK_KEY`).

`ServedScope` is how the figures a retrieval served were counted, as a stored search
reading's fetch keeps it from a v1 mint manifest: the entities bound on each role, the
measure basis and the components. A `/v2` version states none of these, so only a
stored record holds one. `harness.cards.records.chips.basis_line` reads its components
(`ServedScope.composite_clause`) in place of the choice they speak for.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal, NamedTuple, get_args

from common.apis.composite import year_spans, years_of
from data_mcp.search.scope import ScopeAxis
from pydantic import Field

from harness.plan.search.answer import joined_sources, named_facet
from harness.plan.search.groups import ANSWER_ENTRY_KEY
from harness.plan.terms.records import StrictModel

# The scope axis of whose spending a part counts.
PROVIDER_AXIS = "flow_scope"

# The words the plan card's provider rows name each provider option in
# (`harness.agents.planner.submit.chain._provider_line`), and the question about a stated choice
# Search left out names it in (`harness.pipeline.translation.stated_drop`). An option missing here is
# named by the label its provider choice gives it.
PROVIDER_OPTION_LABELS: Mapping[str, str] = {
    "flow_scope:bilateral": "bilateral aid only",
    "flow_scope:multilateral": "core contributions to multilateral agencies",
    "flow_scope:inclusive": "bilateral aid plus imputed multilateral aid",
    "flow_scope:contributions": "bilateral aid plus core contributions to multilateral agencies",
}

# Whose spending a provider option counts: bilateral flows alone, with imputed
# shares of multilateral spending, with core contributions to multilaterals as a
# published donor total such as DAC1's counts them, or the core contributions
# alone (`PROVIDER_STREAMS`).
ProviderScope = Literal["bilateral", "inclusive", "contributions", "multilateral"]

# A stream of a donor's aid a provider scope counts: its bilateral flows, its core
# contributions to multilateral organisations in the year it pays them, or its
# imputed share of what those organisations spend.
ProviderStream = Literal["bilateral", "core_contributions", "imputed_multilateral"]

# The streams each provider scope counts, the one statement of how scopes relate.
# The scopes do not nest by name. Bilateral flows sit in three scopes, and the
# multilateral scope holds none.
PROVIDER_STREAMS: Mapping[ProviderScope, frozenset[ProviderStream]] = {
    "bilateral": frozenset({"bilateral"}),
    "inclusive": frozenset({"bilateral", "imputed_multilateral"}),
    "contributions": frozenset({"bilateral", "core_contributions"}),
    "multilateral": frozenset({"core_contributions"}),
}

# The money each stream counts. Core contributions and the imputed share count one
# money, the donor's aid through multilaterals, as it is paid in and as the
# multilaterals spend it. They differ in timing and amount, so neither stream holds
# the other, yet two figures counting one each count that money twice.
ProviderMoney = Literal["bilateral", "multilateral"]
_STREAM_MONEY: Mapping[ProviderStream, ProviderMoney] = {
    "bilateral": "bilateral",
    "core_contributions": "multilateral",
    "imputed_multilateral": "multilateral",
}


def holds_streams(scope: ProviderScope, other: ProviderScope) -> bool:
    """Whether a figure counted on `scope` holds every stream one counted on `other`
    counts (`PROVIDER_STREAMS`), as the inclusive and contributions scopes hold the
    bilateral one and the contributions scope the multilateral one."""
    return PROVIDER_STREAMS[other] <= PROVIDER_STREAMS[scope]


# The money a reporter's own flows count, the bilateral stream of every scope: a
# country's bilateral aid, or either where the reporters may be multilateral
# organisations, whose outflows spend the core contributions their funders paid them.
BILATERAL_REPORTERS: frozenset[ProviderMoney] = frozenset({"bilateral"})
ANY_REPORTERS: frozenset[ProviderMoney] = frozenset(get_args(ProviderMoney))


def scope_money(
    scope: ProviderScope | None, *, own_flows: frozenset[ProviderMoney]
) -> frozenset[ProviderMoney]:
    """The money a figure counted on provider scope `scope` counts (`PROVIDER_STREAMS`,
    `_STREAM_MONEY`), its reporters' own flows, the bilateral stream, counting
    `own_flows`: a multilateral's outflows count multilateral money. A scope that is
    `None`, unstated, may count any money."""
    if scope is None:
        return ANY_REPORTERS
    return frozenset(
        money
        for stream in PROVIDER_STREAMS[scope]
        for money in (own_flows if stream == "bilateral" else {_STREAM_MONEY[stream]})
    )


YearSpan = tuple[int, int]


class BlockDataset(NamedTuple):
    """The dataset a spec block counts from (`block_dataset`): `ref`
    (`provenance/OECDDAC1`) and `title` ("OECD DAC1"), each `None` when unstated. A block
    that counts from several states no `ref`, and its `title` lists them."""

    ref: str | None
    title: str | None

    @property
    def name(self) -> str | None:
        """The dataset's name for a reader: its title, else the last part of its ref
        (`OECDDAC1`), `None` when the block states neither."""
        return self.title or (self.ref.rsplit("/", 1)[-1] if self.ref else None)


def block_dataset(block: Mapping[str, Any] | None) -> BlockDataset:
    """The dataset `block`, a spec block, counts from (`BlockDataset`): the source name
    of the `/v2` part it keeps under `ANSWER_ENTRY_KEY` (`named_facet`), by its node
    and label, neither where the block keeps no part or the part names no source. A part
    that serves several sources states their joined labels alone (`joined_sources`)."""
    part = (block or {}).get(ANSWER_ENTRY_KEY)
    if not isinstance(part, Mapping):
        return BlockDataset(None, None)
    source = named_facet(part, "source")
    if source is None:
        return BlockDataset(None, joined_sources(part))
    return BlockDataset(source["ref"], source["label"])


def option_axis(option_id: str) -> str:
    """The axis an `OptionId` names, the part before its colon (`flow_scope` of `flow_scope:inclusive`)."""
    return option_id.split(":", 1)[0]


def in_compile_order(option_ids: Iterable[str]) -> tuple[str, ...]:
    """`option_ids` in the order one compile moves a dataset onto them: whose spending it
    counts last, over the measure basis the calculation reads."""
    return tuple(sorted(option_ids, key=lambda o: (option_axis(o) == PROVIDER_AXIS, o)))


AXIS_ABSENT = "axis_absent"


def dropped_changed_nothing(cause: str, option_id: str, active: str | None) -> bool:
    """Whether an entry Search dropped (its departure's `cause`) changed nothing: the
    part has no choice on its axis (`axis_absent`), or the option that axis holds
    (`active`, `None` where it has no choice) is the entry's own (`option_id`)."""
    return cause == AXIS_ABSENT or active == option_id


class StatedDrop(NamedTuple):
    """An entry the words of a search state that Search left out of a part which
    counts another option on its axis (`harness.plan.search.alternatives.stated_drops`).

    `requested` is the option the words state, `served` the option the axis holds
    (`None` where the part has no choice on it), `cause` Search's cause for the drop,
    `why` the reason the stated option's availability names (`constant_prices` for an
    inclusive provider asked in constant prices), and `available` whether the part
    offers the stated option other than unavailable, so a compile of the part on it
    can count it.
    """

    axis: str
    requested: str
    served: str | None
    cause: str
    why: str | None
    available: bool


# The axes a share's whole can open, as Search's `whole` request names them: whose
# spending it counts, or the donor or recipient side of the flow.
WholeAxis = Literal["flow_scope", "donor", "recipient"]


# The key a spec block carries naming the scope axes whose entries the
# planner's own words settled, so they are the planner's. They are the
# measure basis or provider scope of a pin compiled to put a calculation's
# inputs on one basis or one provider scope
# (`harness.agents.planner.reads.source_reads.compile_on_basis`), and every axis an entry settled
# on a pin searched for an input the planner pinned no dataset for, posted
# with the planner's words and no message of the user's
# (`harness.agents.planner.reads.source_reads.pin_by_search`). The block is the one source of truth.
# `harness.pipeline.contracts.reading_facts` copies it to the stored reading
# (`harness.plan.search.scope_choices.planner_axes`), which
# `harness.plan.search.alternatives.carried_entries`' callers read; `harness.agents.planner.submit.alignment.bases.input_bases` and
# `harness.agents.planner.submit.chain.scope_choice_decisions` read it off the pin's block. A
# block Search answers afresh carries none, so a switch on the plan card
# drops the switched axis from it and keeps the others (`harness.graph.nodes.switch`).
PLANNER_AXES_BLOCK_KEY = "_planner_axes"


def planner_axes(block: Mapping[str, Any] | None) -> frozenset[str]:
    """The axes `block`, a spec block, marks as settled by the planner (`PLANNER_AXES_BLOCK_KEY`)."""
    return frozenset((block or {}).get(PLANNER_AXES_BLOCK_KEY) or ())


def mark_planner_axes(digest: dict[str, Any], axes: Iterable[str]) -> None:
    """Mark each spec block of `digest`, a `harness.pipeline.answer_digest.answer_digest`,
    as settled by the planner on `axes` (`PLANNER_AXES_BLOCK_KEY`); no axes marks nothing."""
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
        """What a composite frame's served components count, as one basis-line clause, with
        the axis whose choice it speaks for; `None` for figures served whole.

        Bilateral and imputed components stacked over the same years read "bilateral
        plus imputed multilateral" with the years served ("2011 to 2024"), on the
        provider axis. The OECD headline's net and grant-equivalent components read
        "net to 2017, grant equivalents from 2018", by the last year served net and the
        first served in grant equivalents, on the measure-basis axis.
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
