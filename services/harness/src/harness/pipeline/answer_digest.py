"""The `search` tool's digest of a `/v2` answer.

`harness.studio.clients.resolver.McpResolver` reads dfo-apis' route 4 answer, which
data-mcp's `search` puts in `_meta` under `SEARCH_ANSWER_META_KEY`, with `answer_digest`. The digest
is read from the answer's own members: each part's dataset id as its `spec_id`, its sentence as what it `resolved` to, its
candidates, or a `no_data` part's nearest alternatives, as `candidates`, its refusal's
code and detail as `reason` and `message`, its departures, its served years as `window`,
and the sources its names say it was asked for as `resolved_sources`. The guides it
names are its `skills`.

A part's `spec_block` and `candidate_blocks` are its dataset's and its offered
datasets' blocks as `harness.plan.search.answer.spec_block_view` puts them, the one
adapter from the answer to the readers that read blocks. Each holds the parties and
places the question's words named that the part bound
(`harness.plan.search.part_reads.asked_rows`) under `_bound_refs`, so a block
compiled from it later keeps the rows that still name its places
(`harness.plan.search.envelope.with_origin_showing_keys`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from common.apis.identity_view import identity_window
from common.mcp.refusal import RetryMode
from common.mcp.search_gap import UNREAD_IN_FULL, Gap, part_gap
from common.mcp.warning_audience import split_withheld

from harness.pipeline.contracts import (
    NO_DATA_WARNING,
    SENTENCE_KEY,
    SEVERITY_TO_WIRE,
    UNSUPPORTED_WARNING,
    ResolverError,
    measure_choice,
)
from harness.pipeline.evidence.named_prices import prices_for_data, years_in
from harness.plan.search.answer import (
    ENTITY_AMBIGUITY,
    SOURCE_AMBIGUITY_CODES,
    ambiguous_entity_readings,
    ambiguous_source_readings,
    dataset_id,
    entry_sentence,
    offered_block_view,
    offered_entries,
    part_warnings,
    served_years,
    source_mentions,
    spec_block_view,
    whole,
    words_unread,
)
from harness.plan.search.dataset_definition import PartRecords, read_part_records
from harness.plan.search.envelope import warning_code
from harness.plan.search.groups import mapping, sequence, text
from harness.plan.search.part_reads import asked_rows
from harness.plan.terms.records import EntityKey

# How a caller reacts to a declined answer, by the refusal's `action`.
_RETRY_MODES = {
    "retry": RetryMode.RETRY_AFTER_DELAY,
    "fix": RetryMode.CORRECT_AND_RETRY,
    "stop": RetryMode.DO_NOT_RETRY,
}


def answer_digest(
    answer: Mapping[str, Any],
    *,
    skill_descriptions: Mapping[str, str],
    request_parts: Sequence[Mapping[str, Any]] | None = None,
    definitions: Mapping[str, Mapping[str, Any]] | None = None,
    currencies: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """The digest a `harness.tools.search.Resolver` returns for a `/v2` answer.

    The top-level fields read the first part, beside its `spec_block`; `part_digests` holds every part's summary. `skills` holds each guide
    the answer names with its description from `skill_descriptions`, empty where it
    has none, in the answer's order.

    `definitions` are the definitions dfo-apis stores for the datasets the parts name
    (`harness.plan.search.dataset_definition.read_dataset_definition`), by dataset id,
    where the caller read them: a definite part's `window` is then the window its
    definition asked for, completed from its coverage (`answer_window`), and the served
    years alone otherwise. The digest holds them under `definitions`, and `currencies`,
    the currencies dfo-apis converts each dataset to as route 7 lists them
    (`harness.plan.search.dataset_definition.read_currency_offer`, each item as JSON),
    under `currencies`, so `harness.turn.slots.searches.store_search` holds both beside
    the parts' blocks, the currencies once per dataset and on no block
    (`harness.turn.slots.units.held_currency_offers`).

    `request_parts` are the parts the search asked, in order, where the caller sent
    them. The answer states no `separate`: a part's summary is marked `separate` where
    the request part at its index asked for it, each block's rows (`asked_rows`) take
    the words of the entity rows that request part sent, and its source mentions
    (`source_mentions`) the words of the source rows it sent. The prices such a search names
    are the user's only where a message of theirs names them (`_with_the_users_prices`). An
    answer to an edit or a described dataset has no request parts, and keeps its marks.

    Raises:
        ResolverError: The answer is `declined`, with its refusal's code, detail and
            retry mode.
        ValueError: `request_parts` is given and the answer holds another number of
            parts.
    """
    if answer.get("status") == "declined":
        refusal = mapping(answer.get("refusal"))
        code = text(refusal.get("code")) or "declined"
        detail = text(refusal.get("detail")) or "search declined the question"
        mode = _RETRY_MODES.get(str(refusal.get("action")), RetryMode.DO_NOT_RETRY)
        raise ResolverError(
            f"search declined: {detail}",
            refusal={"code": code, "message": detail, "retry_mode": mode.value},
        )
    parts = sequence(answer.get("parts"))
    if request_parts is not None and len(request_parts) != len(parts):
        raise ValueError(
            f"search asked {len(request_parts)} parts and answered {len(parts)}; "
            "a part's request cannot be told"
        )
    if request_parts is not None:
        parts = [
            _with_the_users_prices(part, request)
            for part, request in zip(parts, request_parts, strict=True)
        ]
    requests = request_parts if request_parts is not None else [{}] * len(parts)
    summaries = [
        _part_summary(
            answer,
            part,
            definitions or {},
            sent=sequence(request.get("entities")),
            sent_sources=sequence(request.get("sources")),
        )
        for part, request in zip(parts, requests, strict=True)
    ]
    for summary, asked in zip(summaries, request_parts or (), strict=False):
        if asked.get("separate") is True:
            summary["separate"] = True
    first = (
        summaries[0] if summaries else _refused_summary([], code=UNSUPPORTED_WARNING, message=None)
    )
    digest = {
        key: first[key]
        for key in ("status", "spec_id", "warnings", "candidates", "window", "wide")
        if key in first
    }
    digest["choice_points"] = len(first["candidates"]) if first["status"] == "candidates" else 0
    digest["parts"] = len(parts) or 1
    digest["spec_block"] = first.get("spec_block")
    digest["part_digests"] = summaries
    digest["skills"] = [
        {"id": guide, "description": " ".join(skill_descriptions.get(guide, "").split())}
        for guide in (str(g) for g in answer.get("guides") or ())
    ]
    if definitions:
        digest["definitions"] = {key: dict(value) for key, value in definitions.items()}
    if currencies:
        digest["currencies"] = {
            key: [dict(item) for item in value] for key, value in currencies.items()
        }
    return digest


async def recorded_answer_digest(
    answer: Mapping[str, Any],
    *,
    skill_descriptions: Mapping[str, str],
    request_parts: Sequence[Mapping[str, Any]] | None = None,
    held: PartRecords | None = None,
) -> dict[str, Any]:
    """`answer_digest` of `answer` with the definition and currencies dfo-apis stores for
    each definite part's dataset, read once (`read_part_records`, two calls a dataset),
    none of those `held` holds read again.

    Raises:
        ValueError: As `answer_digest` does.
    """
    parts = answer.get("parts")
    records = await read_part_records(parts if isinstance(parts, list) else [], held=held)
    return answer_digest(
        answer,
        skill_descriptions=skill_descriptions,
        request_parts=request_parts,
        definitions=records.definitions,
        currencies=records.currencies_json(),
    )


def answer_window(
    part: Mapping[str, Any], definition: Mapping[str, Any] | None
) -> dict[str, int | str] | None:
    """The years `part`, a definite `/v2` part, settles on, as a digest's `window`,
    and which side settled them, read from `definition`, the definition
    dfo-apis stores for its dataset.

    A `range` window stating both ends is `requested`. A `latest` window names the year
    the dataset serves, its coverage's last year, as both ends, `elected`. Any other
    window, or none read, takes its open ends from the years the coverage states it
    serves (`served_years`), `coverage`. `None` when the coverage states no years and
    the window does not name both.
    """
    window = identity_window(definition or {}) or {}
    kind = window.get("kind")
    asked_from, asked_to = window.get("start_year"), window.get("end_year")
    start = asked_from if kind == "range" and whole(asked_from) else None
    end = asked_to if kind == "range" and whole(asked_to) else None
    if start is not None and end is not None:
        return {"start": start, "end": end, "source": "requested"}
    years = served_years(part)
    if years is None:
        return None
    if kind == "latest":
        return {"start": years[1], "end": years[1], "source": "elected"}
    return {
        "start": start if start is not None else years[0],
        "end": end if end is not None else years[1],
        "source": "coverage",
    }


def _wire_warnings(warnings: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "code": warning_code(warning),
            "severity": SEVERITY_TO_WIRE.get(str(warning.get("severity", "")), "warn"),
            "message": str(warning.get("detail") or ""),
        }
        for warning in warnings
    ]


def _category(part: Mapping[str, Any], gap: Gap) -> str:
    """Why a `no_data` part with `gap` holds nothing: `withheld`, its figures are left out; `unread`,
    Search ran out of time, could not read a source, or gave a reason the harness does not
    know; `unresolved`, Search could not read the words; `absent`, it read them and the
    data holds nothing for them."""
    match gap:
        case Gap.WITHHELD:
            return "withheld"
        case Gap.TIMED_OUT | Gap.UNREAD | Gap.UNKNOWN:
            return "unread"
    return "unresolved" if words_unread(part) else "absent"


def _refused_summary(
    warnings: list[dict[str, Any]], *, code: str, message: str | None
) -> dict[str, Any]:
    """The fields of a part read as `unsupported`, with the harness's `code` warning
    stating `message` when there is one."""
    added = [{"code": code, "severity": "warn", "message": message}] if message else []
    return {
        "status": "unsupported",
        "spec_id": None,
        SENTENCE_KEY: None,
        "warnings": [*warnings, *added],
        "candidates": [],
        "spec_block": None,
    }


def _with_the_users_prices(
    part: Mapping[str, Any], request: Mapping[str, Any]
) -> Mapping[str, Any]:
    """`part`, the answer to `request`, a search in words, its unit `asked` only where the user
    named those prices (`harness.pipeline.evidence.named_prices.prices_for_data`): current ones, or
    constant ones, and each base year the search gives. It is `assumed` elsewhere. Another base
    year that Search served in place of the one the user named stays `asked`.

    dfo-apis marks a unit `asked` where the words of the search name its prices, and the model
    writes those words, while a reader of the block takes `asked` prices as the user's
    (`harness.plan.search.part_reads.prices_bound`)."""
    named = prices_for_data()
    years = years_in(request.get("unit"))

    def by_the_model(row: Mapping[str, Any]) -> bool:
        if row.get("axis") != "unit" or row.get("settled_by") != "asked":
            return False
        prices = mapping(mapping(row.get("params")).get("unit")).get("prices")
        if named is None or not named.names(prices):
            return True
        return prices == "constant" and not years <= named.said.years

    rows = sequence(part.get("alternatives"))
    if not any(map(by_the_model, rows)):
        return part
    return {
        **part,
        "alternatives": [
            {**row, "settled_by": "assumed"} if by_the_model(row) else row for row in rows
        ],
    }


def _part_summary(
    answer: Mapping[str, Any],
    part: Mapping[str, Any],
    definitions: Mapping[str, Mapping[str, Any]],
    *,
    sent: Sequence[Mapping[str, object]] = (),
    sent_sources: Sequence[Mapping[str, object]] = (),
) -> dict[str, Any]:
    """One `/v2` part, as the digest's `part_digests` names it, its blocks holding the
    rows it bound for `sent`, the entity rows it was asked with (`asked_rows`), and its
    source mentions keeping the words of `sent_sources`, the source rows it was asked
    with (`source_mentions`).

    A `no_data` part keeps its status when it refused an ask it could not read
    (`harness.plan.search.answer.words_unread`) or offers nearest alternatives; any other
    is read as `unsupported`, with the `no_data` warning where its `category` (`_category`)
    is `absent` and the `unsupported` one elsewhere. An `unsupported` part states its
    refusal's code as `reason` and no `category`. Search's `message` is left out of a
    `no_data` part it did not read, or does not give, in full
    (`common.mcp.search_gap.UNREAD_IN_FULL`), since it can say there is no data. A `definite`
    part whose measure Search elected beside other counts carries `counted_as` and
    `alternatives` (`harness.pipeline.contracts.measure_choice`), as the envelope's
    part does. A `no_data` part refused `source_ambiguous` or `source_code_ambiguous`
    lists each wording's sources under `ambiguous_sources`
    (`harness.plan.search.answer.ambiguous_source_readings`), and one refused
    `entity_ambiguous` each entity whose words could mean several nodes under
    `ambiguous_entities` (`_ambiguous_entities`). The warning that a candidate's figures
    are withheld is on that candidate's entry and not among the part's
    (`common.mcp.warning_audience.split_withheld`).
    """
    status = str(part.get("status") or "unsupported")
    offered = offered_entries(part)
    own, withheld = split_withheld(part_warnings(answer, part), offered)
    warnings = _wire_warnings(own)
    refusal = mapping(part.get("refusal"))
    reason, message = text(refusal.get("code")), text(refusal.get("detail"))
    gap = part_gap(reason, [warning["code"] for warning in warnings])
    category = _category(part, gap)
    if status == "no_data" and gap in UNREAD_IN_FULL:
        message = None
    mentions = source_mentions(part, sent=sent_sources)
    rows = [row.model_dump(mode="json") for row in asked_rows(spec_block_view(part), sent=sent)]
    candidates: list[dict[str, Any]] = []
    for entry, warning in zip(offered, withheld, strict=True):
        spec_id = str(dataset_id(entry))
        candidate: dict[str, Any] = {"spec_id": spec_id, "label": entry_sentence(entry) or spec_id}
        if why := text(entry.get("reason")):
            candidate["reason"] = why
        if warning:
            candidate["warnings"] = _wire_warnings([warning])
        candidates.append(candidate)
    summary: dict[str, Any]
    if status == "definite":
        summary = {
            "status": "definite",
            "spec_id": dataset_id(part),
            SENTENCE_KEY: text(part.get("sentence")),
            "warnings": warnings,
            "candidates": [],
            "wide": False,
        }
        definition = definitions.get(str(dataset_id(part)))
        if (window := answer_window(part, definition)) is not None:
            summary["window"] = window
        summary["spec_block"] = _with_rows(spec_block_view(part), rows)
        if mentions:
            summary["spec_block"]["_resolved_sources"] = mentions
        summary.update(measure_choice(summary["spec_block"]))
    elif status == "candidates":
        summary = {
            "status": "candidates",
            "spec_id": None,
            SENTENCE_KEY: text(part.get("sentence")),
            "warnings": warnings,
            "candidates": candidates,
            "spec_block": None,
        }
    elif status == "no_data" and (words_unread(part) or candidates):
        summary = {
            "status": "no_data",
            "spec_id": None,
            SENTENCE_KEY: None,
            "warnings": warnings,
            "candidates": candidates,
            "spec_block": None,
            "category": category,
            **{key: value for key, value in (("reason", reason), ("message", message)) if value},
        }
    elif status == "no_data":
        summary = {
            **_refused_summary(
                warnings,
                code=NO_DATA_WARNING if category == "absent" else UNSUPPORTED_WARNING,
                message=reason or "Search gave no reason",
            ),
            "category": category,
            **{key: value for key, value in (("reason", reason), ("message", message)) if value},
        }
    else:
        summary = _refused_summary(warnings, code=UNSUPPORTED_WARNING, message=message)
        if reason:
            summary["reason"] = reason
    summary["variable"] = text(part.get("question"))
    if status == "no_data" and reason in SOURCE_AMBIGUITY_CODES:
        readings = ambiguous_source_readings(refusal)
        summary["ambiguous_sources"] = [reading.model_dump(mode="json") for reading in readings]
    if status == "no_data" and reason == ENTITY_AMBIGUITY:
        summary["ambiguous_entities"] = _ambiguous_entities(refusal, sent=sent)
    summary["candidate_blocks"] = {
        str(dataset_id(entry)): _with_rows(offered_block_view(entry), rows) for entry in offered
    }
    if status in ("definite", "candidates") and mentions:
        summary["resolved_sources"] = mentions
    departures = [
        {"code": str(departure["code"]), "text": str(departure["detail"])}
        for departure in sequence(part.get("departures"))
        if departure.get("code") and departure.get("detail")
    ]
    if departures and not words_unread(part):
        summary["departures"] = departures
    return summary


def _ambiguous_entities(
    refusal: Mapping[str, Any], *, sent: Sequence[Mapping[str, object]]
) -> list[dict[str, Any]]:
    """Each entity an `entity_ambiguous` `refusal` could not tie to one node
    (`harness.plan.search.answer.ambiguous_entity_readings`), as the search tool lists
    it: its `text` and `role`, as the row at its position was sent, and the `label` and
    `dcid` of each candidate. The rows are `sent`, the entity rows the part was asked
    with, else those of the refusal's first `edit` re-ask, which keeps every row's words
    and role."""
    rows = sent or next(
        (
            sequence(parts[0].get("entities"))
            for alternative in sequence(refusal.get("alternatives"))
            if alternative.get("relation") == "edit"
            and (parts := sequence(mapping(alternative.get("ask")).get("parts")))
        ),
        [],
    )
    keys = [EntityKey(name=text(row.get("text")) or "", role=text(row.get("role"))) for row in rows]
    return [
        {
            "text": reading.text,
            **({"role": reading.entity.role} if reading.entity.role else {}),
            "candidates": [
                {"label": candidate.label, "dcid": candidate.ref}
                for candidate in reading.candidates
            ],
        }
        for reading in ambiguous_entity_readings(refusal, entities=keys)
    ]


def _with_rows(block: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """`block` with `rows`, the rows of the part that carried it, under `_bound_refs`
    when there are any."""
    return {**block, "_bound_refs": rows} if rows else block
