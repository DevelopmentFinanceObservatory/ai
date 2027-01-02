"""Seed intake: reading, checking and describing the Search results a user brings into a turn.
Nothing here touches the turn's context or routing.
"""

from __future__ import annotations

import json
from collections.abc import (
    Callable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from typing import Any, TypedDict

from common.mcp.echoed_text import quoted_value
from common.mcp.search_gap import Gap, part_gap
from common.mcp.warning_audience import warning_code
from pydantic import ValidationError

from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.pins import (
    PartFault,
    PartNotResolvedError,
    resolved_spec,
)
from harness.pipeline.translation.discovery.resolution import resolve_definition
from harness.plan.search.answer import dataset_id
from harness.plan.search.dataset_definition import import_definition, read_dataset_definition
from harness.plan.state.plan_slots import PinSource
from harness.wire.seed import HeldSeed, read_seed

# The tool name of `seed`'s steps on the Activity feed, which does not show the `resolve_definition`
# calls they make.
SEED_STEP_TOOL = "receive_seeds"


# The step id that counts the seeds kept.
SEEDS_STEP_ID = "seeds"


# Followed by the seed's position (`seed-0`, `seed-1`, ...).
SEED_STEP_PREFIX = "seed"


# dfo-apis refuses the seed's id, does not describe it as a definite part, or describes another
# dataset.
SEED_DROPPED = "seed_dropped"


# An earlier usable seed names the same spec_id.
SEED_DUPLICATE = "seed_duplicate"


# `seed_spec` is one `{spec_id, content_version}` reference, the shape the member was reserved with.
# It seeds nothing, so the turn uses the question.
SEED_REFERENCE_UNUSED = "seed_reference_unused"


def seed_step(
    record_step: Callable[..., None] | None,
    *,
    step_id: str,
    args: dict[str, Any],
    result: dict[str, Any],
) -> None:
    if record_step is not None:
        record_step(tool=SEED_STEP_TOOL, args=args, result=result, step_id=step_id)


def refuse_seed(
    record_step: Callable[..., None] | None,
    index: int,
    *,
    code: str,
    detail: str,
    retry_mode: str = "do_not_retry",
) -> None:
    seed_step(
        record_step,
        step_id=f"{SEED_STEP_PREFIX}-{index}",
        args={"seed": index},
        result={
            "outcome": "refusal",
            "refusal": {"code": code, "retry_mode": retry_mode, "fix": None, "message": detail},
        },
    )


def refuse_seed_reference(record_step: Callable[..., None] | None) -> None:
    seed_step(
        record_step,
        step_id=SEEDS_STEP_ID,
        args={"seeds": 0},
        result={
            "outcome": "refusal",
            "refusal": {
                "code": SEED_REFERENCE_UNUSED,
                "retry_mode": "do_not_retry",
                "fix": None,
                "message": (
                    "seed_spec holds one {spec_id, content_version} reference, which "
                    "seeds nothing, so the turn uses the question; "
                    "send a list of seeds to start from Search results"
                ),
            },
        },
    )


def seeds_received(
    record_step: Callable[..., None] | None,
    *,
    posted: int,
    taken: int,
    kept: int,
    unreachable: Sequence[DefinitionNotResolvedError] = (),
) -> None:
    """Record the step of a turn that posted seeds. It fails `service_unavailable` when no seed was
    kept and one could not be reached, and counts the seeds kept otherwise.
    """
    if not kept and unreachable:
        result: dict[str, Any] = {
            "outcome": "refusal",
            "refusal": {
                "code": "service_unavailable",
                "retry_mode": "retry_after_delay",
                "fix": None,
                "message": f"data-mcp could not resolve the datasets: {unreachable[0]}",
            },
        }
    else:
        result = {
            "outcome": "ok",
            "frame_refs": [],
            "summary": f"received {kept} of {posted} dataset(s) from Search",
        }
    seed_step(record_step, step_id=SEEDS_STEP_ID, args={"seeds": taken}, result=result)


@dataclass(frozen=True, slots=True)
class TakenSeed:
    """One seed as the turn takes it from the browser. `index` is its position in the seeds slot,
    which names its step.
    """

    index: int
    seed: HeldSeed


class StaleSeedError(Exception):
    """dfo-apis' description of a seed's dataset is not the dataset the user handed over."""


# Any other gap reads as `_STALE_UNANSWERED`.
_STALE_GAPS: Mapping[Gap, str] = {
    Gap.NO_DATA: "Search finds no data for it",
    Gap.TIMED_OUT: "Search ran out of time before it could check it",
    Gap.UNREAD: "Search could not read one of its sources",
    Gap.WITHHELD: "Its figures are withheld",
}
_STALE_UNANSWERED = "Search could not answer for it"


def stale_reason(error: PartNotResolvedError) -> str:
    if error.fault is PartFault.ANOTHER_DATASET:
        named = f" ({error.answered})" if error.answered else ""
        return f"Search now resolves it to another dataset{named}"
    if error.fault is PartFault.NO_DEFINITION:
        return "Search's answer for it names no dataset to retrieve"
    part = error.part
    status = part.get("status")
    refusal = part.get("refusal")
    code = refusal.get("code") if isinstance(refusal, Mapping) else None
    detail = refusal.get("detail") if isinstance(refusal, Mapping) else None
    if status == "no_data" and isinstance(code, str):
        warnings = [warning_code(warning) for warning in part.get("warnings") or ()]
        return f"{_STALE_GAPS.get(part_gap(code, warnings), _STALE_UNANSWERED)} ({code})"
    if status == "unsupported" and isinstance(detail, str):
        return f"Search no longer supports it: {detail}"
    return f"Search no longer resolves it to one dataset (it answers {status!r})"


@dataclass(frozen=True, slots=True)
class SeedAnswer:
    """dfo-apis' description of a seed's dataset. `definition` is `None` where the part is not the
    seed's dataset or dfo-apis served none.
    """

    dataset_id: str
    part: Mapping[str, Any]
    definition: dict[str, Any] | None


def answered_source(answer: SeedAnswer) -> PinSource:
    """`answer` as the source a pin of the seed reads, settled, since the user chose the dataset.

    Raises `StaleSeedError` when the part is not the seed's dataset, and `ValidationError` when it
    does not read as a `PinSource`.
    """
    try:
        block = resolved_spec(answer.part, spec_id=answer.dataset_id)
    except PartNotResolvedError as exc:
        raise StaleSeedError(stale_reason(exc)) from exc
    return PinSource.model_validate(
        {
            "answer": answer.part,
            "block": block,
            "definition": answer.definition,
            "settled": True,
        }
    )


@dataclass(frozen=True, slots=True)
class _SeedRefusal:
    code: str
    detail: str


# The one member of a seeds-slot entry that stands in for a seed `seeds_slot` could not take.
_SEED_REFUSED = "refused"


def _read_seed(index: int, item: object) -> HeldSeed | _SeedRefusal:
    try:
        return read_seed(item)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = "/".join(str(part) for part in error["loc"])
        detail = f"seed {index} cannot be used: {where + ': ' if where else ''}{error['msg']}"
        return _SeedRefusal(code="seed_invalid", detail=detail)


def seeds_slot(posted: Sequence[object]) -> list[dict[str, Any]]:
    """The seeds slot for a turn that posted `posted`, one entry per seed. A seed that cannot be
    taken is kept as its refusal, so each seed's index in the slot is the position it was posted
    at.
    """
    entries: list[dict[str, Any]] = []
    for index, item in enumerate(posted):
        read = _read_seed(index, item)
        if isinstance(read, _SeedRefusal):
            entries.append({_SEED_REFUSED: {"code": read.code, "detail": read.detail}})
        else:
            entries.append(read.slot_form())
    return entries


def _slot_seed(index: int, entry: Any) -> HeldSeed | _SeedRefusal:
    refused = entry.get(_SEED_REFUSED) if isinstance(entry, dict) else None
    if isinstance(refused, dict):
        return _SeedRefusal(code=refused["code"], detail=refused["detail"])
    return _read_seed(index, entry)


def take_seeds(raw: object, *, record_step: Callable[..., None] | None) -> list[TakenSeed]:
    """The usable seeds in the slot `raw`. One that cannot be read fails its step and the others
    stand.

    A seed naming an earlier one's id fails as `SEED_DUPLICATE`, whatever operations it has, so one
    dataset is one seed in the search state the turn stores.
    """
    taken: list[TakenSeed] = []
    first_at: dict[str, int] = {}
    for index, item in enumerate(raw if isinstance(raw, list) else []):
        seed = _slot_seed(index, item)
        if isinstance(seed, _SeedRefusal):
            refuse_seed(record_step, index, code=seed.code, detail=seed.detail)
            continue
        spec_id = seed.named_id
        if spec_id in first_at:
            refuse_seed(
                record_step,
                index,
                code=SEED_DUPLICATE,
                detail=(
                    f"seed {index} names the dataset seed {first_at[spec_id]} names "
                    f"({spec_id}); a dataset is handed over once, and the first stands"
                ),
            )
            continue
        first_at[spec_id] = index
        taken.append(TakenSeed(index=index, seed=seed))
    return taken


async def resolve_seed(surface: ToolSurface, taken: TakenSeed) -> SeedAnswer:
    """dfo-apis' current description of `taken`'s dataset. A version 1 seed is first imported, and
    the `/v2` dataset its identity imports to is described.

    Raises `DefinitionNotResolvedError` when a service could not be reached, or refused the id or
    the import.
    """
    spec_id = taken.seed.dataset_id or await _imported_id(taken.seed)
    part = await resolve_definition(surface, spec_id=spec_id)
    definition = await read_dataset_definition(spec_id) if dataset_id(part) == spec_id else None
    return SeedAnswer(dataset_id=spec_id, part=part, definition=definition)


async def _imported_id(seed: HeldSeed) -> str:
    """Raises `DefinitionNotResolvedError`, retryable unless the importer refused the definition."""
    assert seed.version_1 is not None
    link = await import_definition(seed.version_1.spec_id, seed.version_1.identity)
    if link is None:
        raise DefinitionNotResolvedError(
            "dfo-apis could not import the version 1 dataset just now", retryable=True
        )
    if isinstance(code := link.get("refused"), str):
        raise DefinitionNotResolvedError(
            f"Search cannot carry this older result over to its current datasets ({code})",
            retryable=False,
            refused=True,
            code=code,
        )
    return str(link["dataset_id"])


class DroppedSeed(TypedDict):
    """A seed the turn dropped, as the user is told of it.

    `name` is how the user is told of the seed. `reason` is why it was
    dropped, in Search's terms when Search gave one (`stale_reason`).
    """

    name: str
    reason: str


def seeds_hand_back(
    parts: Sequence[Mapping[str, Any]],
    drops: Sequence[DroppedSeed],
    *,
    budgets: Mapping[str, int],
) -> str:
    """What the agent reads of the seeds its turn starts from: `parts` are those kept and `drops`
    those left out, each with why.

    It names only the tools `budgets` still allows with a seed, and how many datasets the turn can
    fetch when that is fewer than the seeds kept.
    """
    lines = []
    if parts:
        if budgets["plan"]:
            lead = (
                "The user brought these datasets from Search: fetch or plan each with its "
                "spec_id. A part's operations are what the user's question asked of it; ask "
                "for them with plan."
            )
        else:
            lead = (
                "The user brought these datasets from Search: fetch each with its spec_id. "
                "A part's operations are what the user's question asked of it; they cannot "
                "run here, so tell the user the data comes as served."
            )
        fetches = budgets["fetch"]
        if fetches < len(parts):
            lead += (
                " fetch can run once this turn, so fetch the one dataset the question most needs."
                if fetches == 1
                else f" fetch can run {fetches} times this turn, so fetch the {fetches} datasets "
                "the question most needs."
            )
        lines += [lead, json.dumps({"parts": list(parts)})]
    lines += [
        f"{quoted_value(str(drop['name']), cap=False)} was left out: {drop['reason']}. "
        "Tell the user, and say that "
        "searching for it again may find it."
        for drop in drops
    ]
    if not parts:
        lines.append("No dataset from Search can be used, so answer from the question.")
    return "\n".join(lines)
