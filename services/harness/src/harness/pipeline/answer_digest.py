"""The `search` tool's digest of a `/v2` answer, as `resolver_digest` digests an envelope.

With data-mcp's `search_reads_v2_answer` on, `harness.studio.clients.resolver.McpResolver`
reads dfo-apis' route 4 answer, which data-mcp's `search` puts in `_meta` under
`SEARCH_ANSWER_META_KEY`, with `answer_digest`. The digest has the keys
`harness.pipeline.contracts.graph_envelope` writes, read from the answer's own members:
each part's dataset id as its `spec_id`, its sentence as what it `resolved` to, its
candidates, or a `no_data` part's nearest alternatives, as `candidates`, its refusal's
code and detail as `reason` and `message`, its departures, its served years as `window`,
and the sources its names say it was asked for as `resolved_sources`. The guides it
names are its `skills`.

A part's `spec_block` and `candidate_blocks` are its dataset's and its offered
datasets' blocks as `harness.plan.search.answer.spec_block_view` puts them, the one
adapter from the answer to the readers that read blocks.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.mcp.refusal import RetryMode
from data_mcp.search.digest_v2 import part_refused

from harness.pipeline.contracts import (
    NO_DATA_WARNING,
    SEVERITY_TO_WIRE,
    UNSUPPORTED_WARNING,
    ResolverError,
)
from harness.plan.search.answer import (
    dataset_id,
    entry_sentence,
    offered_entries,
    part_warnings,
    source_mentions,
    spec_block_view,
    whole,
)
from harness.plan.search.envelope import warning_code
from harness.plan.search.groups import mapping, sequence, text

# How a caller reacts to a declined answer, by the refusal's `action`.
_RETRY_MODES = {
    "retry": RetryMode.RETRY_AFTER_DELAY,
    "fix": RetryMode.CORRECT_AND_RETRY,
    "stop": RetryMode.DO_NOT_RETRY,
}


def answer_digest(
    answer: Mapping[str, Any], *, skill_descriptions: Mapping[str, str]
) -> dict[str, Any]:
    """The digest a `harness.tools.search.Resolver` returns for a `/v2` answer.

    The top-level fields read the first part, as `graph_envelope`'s do, beside its
    `spec_block`; `part_digests` holds every part's summary. `skills` holds each guide
    the answer names with its description from `skill_descriptions`, empty where it
    has none, in the answer's order.

    Raises:
        ResolverError: The answer is `declined`, with its refusal's code, detail and
            retry mode.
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
    summaries = [_part_summary(answer, part) for part in parts]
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
    return digest


def _served_window(part: Mapping[str, Any]) -> dict[str, int | str] | None:
    """The years `part`'s coverage states it serves, as `graph_envelope`'s `window` with
    `source` `coverage`; `None` when it states no first or last year."""
    coverage = mapping(part.get("coverage"))
    start, end = coverage.get("from"), coverage.get("to")
    if not (whole(start) and whole(end)):
        return None
    return {"start": start, "end": end, "source": "coverage"}


def _wire_warnings(warnings: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "code": warning_code(warning),
            "severity": SEVERITY_TO_WIRE.get(str(warning.get("severity", "")), "warn"),
            "message": str(warning.get("detail") or ""),
        }
        for warning in warnings
    ]


def _refused_summary(
    warnings: list[dict[str, Any]], *, code: str, message: str | None
) -> dict[str, Any]:
    """The fields of a part read as `unsupported`, with the harness's `code` warning
    stating `message` when there is one."""
    added = [{"code": code, "severity": "warn", "message": message}] if message else []
    return {
        "status": "unsupported",
        "spec_id": None,
        "resolved": None,
        "warnings": [*warnings, *added],
        "candidates": [],
        "spec_block": None,
    }


def _part_summary(answer: Mapping[str, Any], part: Mapping[str, Any]) -> dict[str, Any]:
    """One `/v2` part, as `graph_envelope`'s `part_digests` names an envelope's part.

    A `no_data` part keeps its status when it refused an ask it could not read
    (`data_mcp.search.digest_v2.part_refused`, its `category` `unresolved`) or offers
    nearest alternatives (`absent`); any other is read as `unsupported` with the
    `no_data` warning, as the envelope's understood-but-absent part is.
    """
    status = str(part.get("status") or "unsupported")
    warnings = _wire_warnings(part_warnings(answer, part))
    refusal = mapping(part.get("refusal"))
    reason, message = text(refusal.get("code")), text(refusal.get("detail"))
    offered = offered_entries(part)
    candidates = [
        {"spec_id": dataset_id(entry), "label": entry_sentence(entry) or dataset_id(entry)}
        for entry in offered
    ]
    summary: dict[str, Any]
    if status == "definite":
        summary = {
            "status": "definite",
            "spec_id": dataset_id(part),
            "resolved": text(part.get("sentence")),
            "warnings": warnings,
            "candidates": [],
            "wide": False,
        }
        if (window := _served_window(part)) is not None:
            summary["window"] = window
        summary["spec_block"] = spec_block_view(part, part=part)
    elif status == "candidates":
        summary = {
            "status": "candidates",
            "spec_id": None,
            "resolved": None,
            "warnings": warnings,
            "candidates": candidates,
            "spec_block": None,
        }
    elif status == "no_data" and (part_refused(part) or candidates):
        summary = {
            "status": "no_data",
            "spec_id": None,
            "resolved": None,
            "warnings": warnings,
            "candidates": candidates,
            "spec_block": None,
            "category": "unresolved" if part_refused(part) else "absent",
            **{key: value for key, value in (("reason", reason), ("message", message)) if value},
        }
    elif status == "no_data":
        summary = {
            **_refused_summary(
                warnings,
                code=NO_DATA_WARNING,
                message=reason or "the data is not available",
            ),
            "category": "absent",
            **{key: value for key, value in (("reason", reason), ("message", message)) if value},
        }
    else:
        summary = _refused_summary(warnings, code=UNSUPPORTED_WARNING, message=message)
    summary["variable"] = text(part.get("question"))
    summary["candidate_blocks"] = {
        str(dataset_id(entry)): spec_block_view(entry, part=part) for entry in offered
    }
    if status in ("definite", "candidates") and (mentions := source_mentions(part)):
        summary["resolved_sources"] = mentions
    departures = [
        {"code": str(departure["code"]), "text": str(departure["detail"])}
        for departure in sequence(part.get("departures"))
        if departure.get("code") and departure.get("detail")
    ]
    if departures and not part_refused(part):
        summary["departures"] = departures
    return summary
