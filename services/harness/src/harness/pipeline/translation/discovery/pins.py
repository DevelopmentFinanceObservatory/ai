"""Reading and checking a requirement's pin: `resolved_spec`, pin warnings and part faults."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Any

from harness.pipeline.translation.discovery.log import DiscoveryLog
from harness.plan.model.requirements import AlignedInput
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
    """How a part Search answered for an identity falls short of the dataset its spec_id names."""

    NOT_DEFINITE = "not_definite"
    ANOTHER_DATASET = "another_dataset"
    NO_DEFINITION = "no_definition"


class PartNotResolvedError(Exception):
    """A part Search answered for an identity is not the dataset its spec_id names.

    `fault` says how, `part` is Search's own part, and `answered` is the
    spec_id its spec names, `None` when it names none as a string.
    """

    def __init__(
        self, fault: PartFault, *, part: Mapping[str, Any], answered: str | None = None
    ) -> None:
        super().__init__(fault.value)
        self.fault = fault
        self.part = part
        self.answered = answered


def resolved_spec(part: Mapping[str, Any], *, spec_id: str) -> Mapping[str, Any]:
    """The Spec block of `part`, when Search resolves an identity to the one dataset `spec_id` names.

    `part` is what `resolve_definition` returns. It is that dataset when it
    is `definite`, its spec names `spec_id`, and the spec carries the
    identity it hashes from (`definition.identity`), which is the definition
    data-mcp stored as it answered, so a `get_data` of `spec_id` finds it.

    Raises:
        PartNotResolvedError: If the part is not `definite`
            (`PartFault.NOT_DEFINITE`), carries no spec block or a block
            without `definition.identity` (`PartFault.NO_DEFINITION`), or
            its spec names a spec_id other than `spec_id`, or none
            (`PartFault.ANOTHER_DATASET`).
    """
    if part.get("status") != "definite":
        raise PartNotResolvedError(PartFault.NOT_DEFINITE, part=part)
    spec = part.get("spec")
    if not isinstance(spec, Mapping):
        raise PartNotResolvedError(PartFault.NO_DEFINITION, part=part)
    answered = spec.get("spec_id")
    if answered != spec_id:
        raise PartNotResolvedError(
            PartFault.ANOTHER_DATASET,
            part=part,
            answered=answered if isinstance(answered, str) else None,
        )
    definition = spec.get("definition")
    if not isinstance(definition, Mapping) or not isinstance(definition.get("identity"), Mapping):
        raise PartNotResolvedError(PartFault.NO_DEFINITION, part=part)
    return spec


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
