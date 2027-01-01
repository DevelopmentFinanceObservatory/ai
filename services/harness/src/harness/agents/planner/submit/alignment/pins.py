"""The pins a session records, and the reads and compiles a referral asks for."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final, NamedTuple, cast

from pydantic import Field

from harness.pipeline.results import ProblemCode
from harness.pipeline.translation.discovery.describe import requirement_revision
from harness.pipeline.translation.discovery.search import requirement_parties, search_part
from harness.plan.model.requirements import (
    ComparisonRequirement,
    DatasetRequirement,
    QuotientRequirement,
    ShareOfRequirement,
    SumOfRequirement,
)
from harness.plan.search.scope_choices import PROVIDER_AXIS, ProviderMoney
from harness.plan.state.plan_slots import (
    ALIGNED_PIN_WARNINGS_SLOT,
    ALIGNED_PINS_SLOT,
    AlignedPin,
    CompileWarnings,
    aligned_pins,
    minted_window_key,
)
from harness.plan.state.slot import SessionState, Slot, tuple_of_list
from harness.plan.state.standing import compile_warnings
from harness.plan.terms.records import StrictModel

# Mirrors the slots dfo-apis reads a part's shape from (`search.scope.basis.identity_part_shape`).
NARROWING_SLOTS = frozenset({"crsPurpose", "crsTypeOfFinance", "crsCooperationModality"})

BASIS_AXIS = "measure_basis"
MONEY_WORDS: Mapping[ProviderMoney, str] = {
    "bilateral": "the donor's bilateral flows",
    "multilateral": "the donor's aid through multilaterals",
}

# The axes inputs are counted on one option of, and what figures on different options of each mix.
ALIGNED_AXES = (BASIS_AXIS, PROVIDER_AXIS)
MIXED: dict[str | None, str] = {
    BASIS_AXIS: "counted on different measure bases",
    PROVIDER_AXIS: "counting different providers' spending",
    None: "counted on different measure bases or provider scopes",
}

PROVIDER_ALIGNED = (
    ComparisonRequirement,
    ShareOfRequirement,
    QuotientRequirement,
    SumOfRequirement,
)

SECTOR_AXIS = "sector"


def save_aligned_pin(state: SessionState, pin: AlignedPin, *, warnings: tuple[str, ...]) -> None:
    kept = [held for held in aligned_pins(state) if held.key != pin.key]
    ALIGNED_PINS_SLOT.write(state, (*kept, pin))
    recorded = {**compile_warnings(state), pin.key: warnings}
    ALIGNED_PIN_WARNINGS_SLOT.write(
        state,
        [
            CompileWarnings(
                origin=origin, option_ids=option_ids, whole_axis=whole_axis, warnings=codes
            ).model_dump(mode="json")
            for (origin, option_ids, whole_axis), codes in recorded.items()
        ],
    )


SEARCHED_PINS_STATE_KEY = "planner:searched_pins"
SEARCHED_PINS_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    SEARCHED_PINS_STATE_KEY, load=tuple_of_list
)


class SearchedPin(StrictModel):
    """Search's answer for a dataset requirement the planner pinned no dataset for.

    `requirement_key` is the requirement's searched content
    (`harness.pipeline.translation.discovery.describe.requirement_revision`), so a requirement restated
    with other words, parties or years is searched again. `spec_id` is the
    dataset Search settled on and `digest` its answer as a search's digest
    (`harness.pipeline.answer_digest.answer_digest`), which the planner adapter stores
    as a reading of the conversation; both are `None` when Search settled on
    no one dataset, and `aligned_bases` then refuses the plan. `status` is
    the status Search answered the part with (`definite`, `ambiguous`,
    `candidates`, `no_data`), `refused` for a refusal that cannot succeed
    later, `unreadable` for an answer holding no one part, or
    `stated_choice_not_applied` for a definite part that left out a choice the
    searched words state (`harness.pipeline.translation.stated_drop.stated_drop_answer`), which keeps
    its `spec_id` and `digest` and which `aligned_bases` refuses each time it is
    read until the user accepts the drop. `asked_roles` and `open_roles` are the parties the search named
    and held open. `answer` is the `/v2` part Search answered with when data-mcp's
    `search` reads the `/v2` answer, which the held search's readers read in place of
    the digest's block; `None` for an answer of the resolve route.
    """

    requirement_key: str
    status: str
    spec_id: str | None = None
    digest: dict[str, Any] | None = None
    answer: dict[str, Any] | None = Field(default=None, exclude_if=lambda answer: answer is None)
    asked_roles: tuple[str, ...] = ()
    open_roles: tuple[str, ...] = ()


def searched_pins(state: SessionState) -> tuple[SearchedPin, ...]:
    return tuple(SearchedPin.model_validate(raw) for raw in SEARCHED_PINS_SLOT.read(state))


def save_searched_pin(state: SessionState, pin: SearchedPin) -> None:
    """Store `pin`, in place of any search of the same requirement content."""
    kept = [held for held in searched_pins(state) if held.requirement_key != pin.requirement_key]
    SEARCHED_PINS_SLOT.write(state, [held.model_dump(mode="json") for held in (*kept, pin)])


class Unpinned(StrictModel):
    """One input of a calculation the planner pinned no dataset for, to search for in code.

    `requirement_id` is the dataset requirement and `step_id` the
    calculation whose inputs it joins. `requirement_key` is its searched
    content (`harness.pipeline.translation.discovery.describe.requirement_revision`), `part` the
    `search` part the translator's own discovery sends for it
    (`harness.pipeline.translation.discovery.search.search_part`), and `asked_roles` and `open_roles`
    the parties that part names and holds open.
    """

    requirement_id: str
    step_id: str
    requirement_key: str
    part: dict[str, Any]
    asked_roles: tuple[str, ...]
    open_roles: tuple[str, ...]


def unpinned(requirement: DatasetRequirement, step_id: str) -> Unpinned:
    asked_roles, open_roles = requirement_parties(requirement)
    return Unpinned(
        requirement_id=requirement.id,
        step_id=step_id,
        requirement_key=requirement_revision(requirement),
        part=search_part(requirement, requirement.measure),
        asked_roles=asked_roles,
        open_roles=open_roles,
    )


def unpinned_wanted(result: Mapping[str, object]) -> list[Unpinned]:
    if result.get("code") != ProblemCode.BASIS_UNKNOWN.value:
        return []
    detail = cast("Mapping[str, Any]", result.get("detail") or {})
    return [Unpinned.model_validate(entry) for entry in detail.get("search") or ()]


class ScopeRead(NamedTuple):
    """One input pinned to a candidate whose scope choices Search has not stated, or to a dataset
    with no definition on record while the user's prices are in force. `step_id` is the
    calculation that aligns it, or the slot of the prices decision it may read.
    """

    spec_id: str
    requirement_id: str
    step_id: str


def scopes_wanted(result: Mapping[str, object]) -> list[ScopeRead]:
    if result.get("code") != ProblemCode.SCOPE_UNREAD.value:
        return []
    detail = cast("Mapping[str, Any]", result.get("detail") or {})
    return [
        ScopeRead(
            spec_id=entry["spec_id"],
            requirement_id=entry["requirement_id"],
            step_id=entry["step_id"],
        )
        for entry in detail.get("read") or ()
    ]


class WindowWanted(NamedTuple):
    """A copy of the dataset `spec_id` over `window` that a requirement reads over its period.

    `party_totals` is `left_out` where a step ranks or aggregates a dataset that keeps group totals.
    `open_roles` has every role the copy opens, where a step names members of a side the dataset
    does not open. `None` and empty keep the dataset's.
    """

    spec_id: str
    requirement_id: str
    window: dict[str, Any]
    party_totals: str | None = None
    open_roles: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return minted_window_key(
            self.spec_id,
            self.window,
            party_totals=self.party_totals,
            open_roles=self.open_roles,
        )

    def detail(self) -> dict[str, Any]:
        stated: dict[str, Any] = {**self._asdict(), "open_roles": list(self.open_roles)}
        if not self.open_roles:
            del stated["open_roles"]
        return stated


class WindowsUnminted(Exception):  # noqa: N818 -- a request for reads, not a fault
    """Admission needs dfo-apis' copy for each of `wanted` before it can pin the plan's requirements
    to their periods.
    """

    def __init__(self, wanted: Sequence[WindowWanted]) -> None:
        super().__init__(f"{len(wanted)} window copies wanted")
        self.wanted = tuple(wanted)


def windows_wanted(result: Mapping[str, object]) -> list[WindowWanted]:
    if result.get("code") != ProblemCode.WINDOW_UNMINTED.value:
        return []
    detail = cast("Mapping[str, Any]", result.get("detail") or {})
    return [
        WindowWanted(
            spec_id=entry["spec_id"],
            requirement_id=entry["requirement_id"],
            window=dict(entry["window"]),
            party_totals=entry.get("party_totals"),
            open_roles=tuple(entry.get("open_roles") or ()),
        )
        for entry in detail.get("window") or ()
    ]


class Realignment(NamedTuple):
    """One input a calculation needs compiled on another measure basis, provider scope, or both.

    `option_ids` are sorted, so one set of options has one form. `step_id` is the calculation that
    wants the first option, or the requirement itself where its declared provider option is the one
    move. With `whole_axis` set the input is a declared whole: `spec_id` is its part's pin, and both
    ids name the whole.
    """

    spec_id: str
    option_ids: tuple[str, ...]
    requirement_id: str
    step_id: str
    whole_axis: str | None = None
    stated_option: str | None = None

    @property
    def stated(self) -> bool:
        """Whether this compile only moves a pin to the provider option its requirement declares."""
        return self.whole_axis is None and self.option_ids == (self.stated_option,)

    def detail(self) -> dict[str, object]:
        detail: dict[str, object] = {**self._asdict(), "option_ids": list(self.option_ids)}
        for field in ("whole_axis", "stated_option"):
            if detail[field] is None:
                del detail[field]
        return detail


def realignments_wanted(result: Mapping[str, object]) -> list[Realignment]:
    if result.get("code") != ProblemCode.BASES_UNALIGNED.value:
        return []
    detail = cast("Mapping[str, Any]", result.get("detail") or {})
    return [
        Realignment(
            spec_id=entry["spec_id"],
            option_ids=tuple(entry["option_ids"]),
            requirement_id=entry["requirement_id"],
            step_id=entry["step_id"],
            whole_axis=entry.get("whole_axis"),
            stated_option=entry.get("stated_option"),
        )
        for entry in detail.get("realign") or ()
    ]
