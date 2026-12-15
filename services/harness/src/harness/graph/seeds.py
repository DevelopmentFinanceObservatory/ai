"""Seed intake for a seeded turn: reading, checking and describing what Studio hands over.

A seed is a Search result the user carries into a turn. This module reads each
one as a `harness.wire.seed.Seed` (`seeds_slot`, `take_seeds`), reads dfo-apis'
current description of its dataset and the definition dfo-apis stores for it
(`resolve_seed`), holds the two as the source a pin of it reads
(`answered_source`), and words the seeds a turn keeps and drops for the
orchestrator's agent (`seeds_hand_back`). Nothing here touches the turn's context or routing.
`harness.graph` calls it from its nodes and `harness.studio` calls
`seeds_slot` before the turn opens.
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
from data_mcp.definitions.identity import IdentityMismatch
from data_mcp.definitions.writes import IdentityUnusable, caller_definition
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
from harness.plan.search.dataset_definition import read_dataset_definition
from harness.plan.state.plan_slots import PinSource
from harness.wire.seed import Seed

# The tool name `seed`'s steps carry on the Activity feed. `seed` describes
# each seed's dataset again through data-mcp's `resolve_definition`
# (`harness.pipeline.translation.discovery.resolution.resolve_definition`), a
# call the feed does not show, and records its own steps through the
# executor's `record_step`.
SEED_STEP_TOOL = "receive_seeds"


# The step id that counts the seeds `seed` kept, and fails when it kept none
# and data-mcp or Search could not be reached for one.
SEEDS_STEP_ID = "seeds"


# The prefix of the step id a seed `seed` cannot read or resolve fails under,
# followed by the seed's position (`seed-0`, `seed-1`, ...).
SEED_STEP_PREFIX = "seed"


# The code a seed's own step fails with when dfo-apis' description of its
# dataset is not the dataset the user handed over: dfo-apis refuses the id,
# does not describe it as a definite part, or describes another dataset.
SEED_DROPPED = "seed_dropped"


# The code a seed's own step fails with when an earlier usable seed names its spec_id.
SEED_DUPLICATE = "seed_duplicate"


# The code the `SEEDS_STEP_ID` step fails with when `seed_spec` is one
# `{spec_id, content_version}` reference, the shape the member was reserved
# with: it carries no Spec block to start from, so the turn uses the question.
SEED_REFERENCE_UNUSED = "seed_reference_unused"


def seed_step(
    record_step: Callable[..., None] | None,
    *,
    step_id: str,
    args: dict[str, Any],
    result: dict[str, Any],
) -> None:
    """Record one of `seed`'s steps, when the executor records steps."""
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
    """Record seed `index`'s own step as failed with `code`."""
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
    """Record the `SEEDS_STEP_ID` step of a turn whose `seed_spec` is one reference, as unused."""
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
                    "carries no Spec block to start from, so the turn uses the question; "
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
    """Record the `SEEDS_STEP_ID` step of a turn that posted `posted` seeds and kept `kept`.

    It fails `service_unavailable`, with the first of `unreachable`, when no
    seed was kept and data-mcp or Search could not be reached for one; it
    counts the seeds kept otherwise. `taken` is how many could be read.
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
    """One seed as the turn takes it from the browser.

    `index` is the seed's position in the seeds slot, which names its own
    step. `seed` holds what the turn keeps of it: the spec_id, the identity,
    which hashes to the spec_id, and the operations (`harness.wire.seed.SeedSpec`).
    The turn reads nothing of the seed's dataset from the identity: dfo-apis
    describes it by its spec_id (`resolve_seed`).
    """

    index: int
    seed: Seed


class StaleSeedError(Exception):
    """dfo-apis' description of a seed's dataset is not the dataset the user handed over."""


def stale_reason(error: PartNotResolvedError) -> str:
    """Why dfo-apis' description of a seed is not the seed's dataset, in the words of its
    part's refusal when it states one."""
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
        return f"Search finds no data for it ({code})"
    if status == "unsupported" and isinstance(detail, str):
        return f"Search no longer supports it: {detail}"
    return f"Search no longer resolves it to one dataset (it answers {status!r})"


@dataclass(frozen=True, slots=True)
class SeedAnswer:
    """dfo-apis' description of a seed's dataset: route 4's `part`, and the `definition`
    route 6 stores for the dataset, `None` where the part is not the seed's dataset or
    dfo-apis served no definition (`read_dataset_definition`)."""

    part: Mapping[str, Any]
    definition: dict[str, Any] | None


def answered_source(taken: TakenSeed, answer: SeedAnswer) -> PinSource:
    """`answer`, dfo-apis' description of `taken`'s dataset, held as the source a pin of
    the seed reads: the part (`PinSource.answer`), its block
    (`harness.pipeline.translation.discovery.pins.resolved_spec`), and the definition
    route 6 stores (`PinSource.definition`), settled, since the user chose the dataset.

    Raises:
        StaleSeedError: If the part is not the dataset the seed names.
        ValidationError: If the part and definition do not read as a `PinSource`.
    """
    try:
        block = resolved_spec(answer.part, spec_id=taken.seed.spec.spec_id)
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
    """Why a seed cannot be taken: the code and detail its own step fails with."""

    code: str
    detail: str


# The one member of a seeds-slot entry that stands in for a seed `seeds_slot`
# could not take, holding its `_SeedRefusal` as `{"code", "detail"}`.
_SEED_REFUSED = "refused"


def _read_seed(index: int, item: object) -> Seed | _SeedRefusal:
    """Seed `index` read as a `harness.wire.seed.Seed`, or why it cannot be.

    Its identity not hashing to its spec_id is `identity_mismatch`; anything
    else is `seed_invalid`, with the reason.
    """
    try:
        seed = Seed.model_validate(item)
        caller_definition(seed.spec.definition.model_dump(mode="json"))
    except ValidationError as exc:
        error = exc.errors()[0]
        where = "/".join(str(part) for part in error["loc"])
        detail = f"seed {index} cannot be used: {where + ': ' if where else ''}{error['msg']}"
        return _SeedRefusal(code="seed_invalid", detail=detail)
    except IdentityMismatch as exc:
        return _SeedRefusal(code="identity_mismatch", detail=str(exc))
    except IdentityUnusable as exc:
        return _SeedRefusal(code="seed_invalid", detail=f"seed {index} cannot be used: {exc}")
    return seed


def seeds_slot(posted: Sequence[object]) -> list[dict[str, Any]]:
    """The seeds slot (`harness.turn.slots.asks.TurnInput.seeds`) for a turn that
    posted `posted`, one entry per seed.

    Each seed is read as `take_seeds` reads it (`_read_seed`). One it can
    take is kept as its `harness.wire.seed.Seed`: the spec_id, the definition
    and the operations, and nothing else of the Spec block. One it cannot
    take is kept as the refusal its step fails with, under `_SEED_REFUSED`.
    A seed's position is its index in the slot, so `seed` refuses each at
    the index it was posted at, and no posted block enters the turn's
    inputs.
    """
    entries: list[dict[str, Any]] = []
    for index, item in enumerate(posted):
        read = _read_seed(index, item)
        if isinstance(read, _SeedRefusal):
            entries.append({_SEED_REFUSED: {"code": read.code, "detail": read.detail}})
        else:
            entries.append(read.model_dump(mode="json"))
    return entries


def _slot_seed(index: int, entry: Any) -> Seed | _SeedRefusal:
    """Seeds-slot entry `index` as `_read_seed` reads it, or the refusal `seeds_slot` kept for it."""
    refused = entry.get(_SEED_REFUSED) if isinstance(entry, dict) else None
    if isinstance(refused, dict):
        return _SeedRefusal(code=refused["code"], detail=refused["detail"])
    return _read_seed(index, entry)


def take_seeds(raw: object, *, record_step: Callable[..., None] | None) -> list[TakenSeed]:
    """The usable seeds in the seeds slot `raw`, each read as a `harness.wire.seed.Seed`.

    A seed that cannot be read fails its own `SEED_STEP_PREFIX-<n>` step
    with its `_SeedRefusal` and is left out; the others stand. A seed naming
    the spec_id of an earlier usable one fails as `SEED_DUPLICATE`, whatever
    else it carries, so one spec_id is one seed in the search state the turn
    stores (`harness.turn.slots.searches.store_search`).
    """
    taken: list[TakenSeed] = []
    first_at: dict[str, int] = {}
    for index, item in enumerate(raw if isinstance(raw, list) else []):
        seed = _slot_seed(index, item)
        if isinstance(seed, _SeedRefusal):
            refuse_seed(record_step, index, code=seed.code, detail=seed.detail)
            continue
        spec_id = seed.spec.spec_id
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
    """dfo-apis' description of `taken`'s dataset, by its spec_id: the part route 4
    describes it with, through data-mcp's `resolve_definition`
    (`harness.pipeline.translation.discovery.resolution.resolve_definition`), and, where
    the part names the seed's dataset, the definition route 6 stores for it
    (`read_dataset_definition`).

    Raises:
        DefinitionNotResolvedError: If data-mcp or dfo-apis could not be reached, or
            refused the id.
    """
    spec_id = taken.seed.spec.spec_id
    part = await resolve_definition(surface, spec_id=spec_id)
    definition = await read_dataset_definition(spec_id) if dataset_id(part) == spec_id else None
    return SeedAnswer(part=part, definition=definition)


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
    """What the orchestrator's agent reads of the seeds its turn starts from.

    `parts` are the seeds kept, as `search` returns its parts, each with the
    operations the user's question asked of it. `drops` are the seeds left
    out, each with why. With no seed kept, the turn goes on from the question.
    `budgets` are the turn's tool budgets (`harness.turn.slots.budgets.turn_budgets`): the
    hand-back names the tools the turn can still call with a seed, and how
    many datasets it can fetch when that is fewer than the seeds kept.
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
