from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Any

from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.log import DiscoveryLog
from harness.plan.model.requirements import AlignedInput
from harness.plan.search.answer import dataset_id, entry_block
from harness.plan.search.dataset_definition import engine_reason
from harness.plan.search.groups import mapping
from harness.plan.state.plan_slots import (
    AlignedPin,
    CompileKey,
    PinSource,
    RecordedDefinition,
    identity_on_record,
)

# The `search` warning codes under which part of the ask was dropped rather than refused, so the
# answer is to a narrower ask than the requirement states. Every other code is advisory.
BLOCKING_WARNING_CODES = frozenset({"role_text_not_recognised", "time_text_not_parsed"})

# Search dropped only the question's years. A pin is honoured only over the requirement's period, so
# the dropped years never reach a retrieval and these block no pin.
WINDOW_ONLY_WARNING_CODES = frozenset({"time_text_not_parsed"})

NARROWING_WARNING_CODES = BLOCKING_WARNING_CODES - WINDOW_ONLY_WARNING_CODES


class PartFault(StrEnum):
    """How a part Search answered for a dataset falls short of the dataset asked for."""

    NOT_DEFINITE = "not_definite"
    ANOTHER_DATASET = "another_dataset"
    NO_DEFINITION = "no_definition"


class PartNotResolvedError(Exception):
    """Search answered with a part that is not the dataset asked for. `part` is its answer, and
    `answered` the dataset id it names.
    """

    def __init__(
        self, fault: PartFault, *, part: Mapping[str, Any], answered: str | None = None
    ) -> None:
        super().__init__(fault.value)
        self.fault = fault
        self.part = part
        self.answered = answered


def resolved_spec(part: Mapping[str, Any], *, spec_id: str | None = None) -> dict[str, Any]:
    """The block of `part` when it describes one dataset. `spec_id` is the dataset a describe asked
    for, `None` for an edit, whose dataset dfo-apis names.

    Raises:
        PartNotResolvedError: If the part is not `definite`, names no dataset, or names one
            other than `spec_id`.
    """
    if part.get("status") != "definite":
        raise PartNotResolvedError(PartFault.NOT_DEFINITE, part=part)
    answered = dataset_id(part)
    if answered is None:
        raise PartNotResolvedError(PartFault.NO_DEFINITION, part=part)
    if spec_id is not None and answered != spec_id:
        raise PartNotResolvedError(PartFault.ANOTHER_DATASET, part=part, answered=answered)
    return entry_block(part)


def engine_refusal(error: DefinitionNotResolvedError | PartNotResolvedError) -> str | None:
    """Why the engine cannot serve the unit asked for, in words for a reader. `None` for an edit
    refused `requested_option_unavailable`, which is about the edit's options and says nothing of
    the unit.
    """
    if isinstance(error, DefinitionNotResolvedError):
        code, detail = error.code, error.detail
    else:
        refusal = mapping(error.part.get("refusal"))
        code, detail = refusal.get("code"), refusal.get("detail")
    return None if code == "requested_option_unavailable" else engine_reason(code, detail)


def unserved_cause(error: DefinitionNotResolvedError) -> str:
    """Why `error` left a unit unserved: the engine's reason where it states one, which the model
    can repeat to the reader, else `error`'s message, which names its code.
    """
    return engine_refusal(error) or str(error)


def definition_on_record(
    spec_id: str, *, held: Mapping[str, PinSource], log: DiscoveryLog
) -> RecordedDefinition | None:
    return identity_on_record(spec_id, shown=held, definition_lookup=log.recorded_definition)


def answers_narrower(warnings: Iterable[str]) -> bool:
    return not NARROWING_WARNING_CODES.isdisjoint(warnings)


def pin_warnings(
    pin: str,
    *,
    entry: AlignedInput | None,
    shown: Mapping[str, PinSource],
    compiled: Iterable[AlignedPin],
    recorded: Mapping[CompileKey, tuple[str, ...]],
) -> tuple[str, ...]:
    """The `BLOCKING_WARNING_CODES` on the record of `pin`, made when the pin was.

    A dataset shown from a search is judged by that search, whatever compile shares its `spec_id`. A
    compile stored before codes were recorded is judged by its origin's part.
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
    """Whether `pin` answers a narrower question than its requirement asks. Admission copies no such
    pin and the translator honours none, so both must read this rule.
    """
    return answers_narrower(
        pin_warnings(pin, entry=entry, shown=shown, compiled=compiled, recorded=recorded)
    )
