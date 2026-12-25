"""Reading and checking a requirement's pin: `resolved_spec`, pin warnings and part faults."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Any

from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.log import DiscoveryLog
from harness.plan.model.requirements import AlignedInput
from harness.plan.search.answer import dataset_id, spec_block_view
from harness.plan.search.dataset_definition import engine_reason
from harness.plan.search.groups import mapping
from harness.plan.state.plan_slots import (
    AlignedPin,
    CompileKey,
    PinSource,
    RecordedDefinition,
    identity_on_record,
)

# The `search` warning codes under which part of the ask was dropped rather
# than refused: the phrase is absent from what was searched, so the answer
# is to a narrower ask than the requirement states. Every other code --
# `facet_binding_unsupported`, `default_not_declared` -- is advisory and
# rides out with the answer.
BLOCKING_WARNING_CODES = frozenset({"role_text_not_recognised", "time_text_not_parsed"})

# Of `BLOCKING_WARNING_CODES`, the ones under which Search dropped only the
# question's years. A pin is honoured only over the requirement's own period,
# through a copy over it (`harness.plan.state.plan_slots.WINDOWED_PINS_SLOT`) or an identity already
# over it (`harness.plan.state.plan_slots.retrieves_period`), so the dropped years never reach
# a retrieval and these block no pin (`answers_narrower`).
WINDOW_ONLY_WARNING_CODES = frozenset({"time_text_not_parsed"})

# The codes under which a pin answers a narrower question than the one asked,
# and so is neither windowed nor honoured (`answers_narrower`).
NARROWING_WARNING_CODES = BLOCKING_WARNING_CODES - WINDOW_ONLY_WARNING_CODES


class PartFault(StrEnum):
    """How a part Search answered for a dataset falls short of the dataset asked for."""

    NOT_DEFINITE = "not_definite"
    ANOTHER_DATASET = "another_dataset"
    NO_DEFINITION = "no_definition"


class PartNotResolvedError(Exception):
    """A part Search answered for a dataset is not the dataset asked for.

    `fault` says how, `part` is Search's own part, and `answered` is the
    dataset id it names, `None` when it names none.
    """

    def __init__(
        self, fault: PartFault, *, part: Mapping[str, Any], answered: str | None = None
    ) -> None:
        super().__init__(fault.value)
        self.fault = fault
        self.part = part
        self.answered = answered


def resolved_spec(part: Mapping[str, Any], *, spec_id: str | None = None) -> dict[str, Any]:
    """The block of `part`, a route 4 part `resolve_definition` returns, when it
    describes one dataset: its spec block view (`harness.plan.search.answer.spec_block_view`),
    keeping the part whole, as a `/v2` search part's block is held.

    `spec_id` is the dataset a describe asked for, which the part must name; `None`
    for an edit, whose dataset dfo-apis names.

    Raises:
        PartNotResolvedError: If the part is not `definite`
            (`PartFault.NOT_DEFINITE`), names no dataset
            (`PartFault.NO_DEFINITION`), or names a dataset other than `spec_id`
            (`PartFault.ANOTHER_DATASET`).
    """
    if part.get("status") != "definite":
        raise PartNotResolvedError(PartFault.NOT_DEFINITE, part=part)
    answered = dataset_id(part)
    if answered is None:
        raise PartNotResolvedError(PartFault.NO_DEFINITION, part=part)
    if spec_id is not None and answered != spec_id:
        raise PartNotResolvedError(PartFault.ANOTHER_DATASET, part=part, answered=answered)
    return spec_block_view(part)


def engine_refusal(error: DefinitionNotResolvedError | PartNotResolvedError) -> str | None:
    """Why the engine cannot serve the unit asked for, in words for a reader
    (`engine_reason`): `error`'s own refusal, or that of the part it answered with. `None`
    where neither states one, and for an edit refused `requested_option_unavailable`,
    which is of the edit's options and says nothing of the unit."""
    if isinstance(error, DefinitionNotResolvedError):
        code, detail = error.code, error.detail
    else:
        refusal = mapping(error.part.get("refusal"))
        code, detail = refusal.get("code"), refusal.get("detail")
    return None if code == "requested_option_unavailable" else engine_reason(code, detail)


def unserved_cause(error: DefinitionNotResolvedError) -> str:
    """Why `error` left a unit unserved, as a fetch or a plan tells its model: the engine's
    reason alone where it states one (`engine_refusal`), which the model can repeat to the
    reader, else `error`'s message, which names its code."""
    return engine_refusal(error) or str(error)


def definition_on_record(
    spec_id: str, *, held: Mapping[str, PinSource], log: DiscoveryLog
) -> RecordedDefinition | None:
    """The definition on record for `spec_id` (`harness.plan.state.plan_slots.identity_on_record`),
    hashing to it: one a search in the conversation recorded, else one this
    session's discovery `log` holds (`DiscoveryLog.recorded_definition`), else
    the one its block on record in `held` (`harness.plan.state.standing.held_sources`)
    carries; `None` when none is."""
    return identity_on_record(spec_id, shown=held, definition_lookup=log.recorded_definition)


def answers_narrower(warnings: Iterable[str]) -> bool:
    """Whether a pin whose record carries the warning codes `warnings` answers a narrower question than the one asked.

    It does when Search dropped part of the ask other than its years: a code
    in `NARROWING_WARNING_CODES`.
    """
    return not NARROWING_WARNING_CODES.isdisjoint(warnings)


def pin_warnings(
    pin: str,
    *,
    entry: AlignedInput | None,
    shown: Mapping[str, PinSource],
    compiled: Iterable[AlignedPin],
    recorded: Mapping[CompileKey, tuple[str, ...]],
) -> tuple[str, ...]:
    """The codes in `BLOCKING_WARNING_CODES` on the record of `pin`, made when the pin was.

    A requirement admission pinned to a compile (`entry`,
    `harness.plan.model.requirements.aligned_entry`) reads that compile's codes (`recorded`,
    `harness.plan.state.standing.compile_warnings`). Any other pin reads the search part it
    was shown from (`PinSource.warnings` in `shown`, the
    `harness.plan.state.plan_slots.PIN_SOURCES_SLOT`), else those of every compile of `compiled`
    Search answered as `pin`. A dataset shown from a search of its own is
    judged by that search, whatever compile shares its spec_id. A compile
    `recorded` holds no codes for was held before they were recorded, and is
    judged by its origin's part as `shown` holds it now.
    """

    def of(compile_: AlignedPin) -> tuple[str, ...]:
        codes = recorded.get(compile_.key)
        if codes is not None:
            return codes
        origin = shown.get(compile_.origin)
        return origin.warnings if origin is not None else ()

    if entry is not None:
        held = [of(p) for p in compiled if p.key == entry.key]
    elif pin in shown:
        held = [shown[pin].warnings]
    else:
        held = [of(p) for p in compiled if p.spec_id == pin]
    codes = dict.fromkeys(code for warnings in held for code in warnings)
    return tuple(code for code in codes if code in BLOCKING_WARNING_CODES)


def narrowed_pin(
    pin: str,
    *,
    entry: AlignedInput | None,
    shown: Mapping[str, PinSource],
    compiled: Iterable[AlignedPin],
    recorded: Mapping[CompileKey, tuple[str, ...]],
) -> bool:
    """Whether `pin` answers a narrower question than its requirement asks (`answers_narrower` of `pin_warnings`).

    Admission moves no such pin to a copy over the requirement's period
    (`harness.agents.planner.submit.chain._window_pins`), and the translator honours none
    (`pin_source`), so the two read one rule over the same record.
    """
    return answers_narrower(
        pin_warnings(pin, entry=entry, shown=shown, compiled=compiled, recorded=recorded)
    )
