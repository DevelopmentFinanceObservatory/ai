"""The bounded canvas and history views a turn reads, and the card entries they quote."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from common.apis.identity_view import identity_window, is_version_2
from common.mcp.refusal import render_validation_errors_without_input
from common.reading.held_note import (
    drawn_window,
    held_period,
    held_runs,
    holds_projections,
    reaches,
)
from common.reading.periods import period_year
from data_mcp.definitions.edits import (
    Copy,
    IdentityUnusable,
    Same,
    caller_definition,
    window_edit,
)
from data_mcp.definitions.identity import IdentityMismatch
from pydantic import BaseModel, ValidationError

from harness.cards.charts.cuts import CardRecord
from harness.cards.charts.reply_figures import drawn_series
from harness.cards.records.plan import PlanRecord, PlanSource, RecordedIdentity
from harness.cards.records.text import (
    TURN_CARD_PROJECTED,
    TURN_CARD_READS,
    TURN_CARD_RUNS,
    TURN_CARD_SPECS,
)
from harness.cards.units.card import CARD_UNIT_KEY
from harness.pipeline.surface.retrieved import held_coverage, is_version_result
from harness.plan.model.text import cut_user_text
from harness.turn.conversation.usage import NEW_QUESTION, SET_ASIDE

if TYPE_CHECKING:
    from harness.cards.frames.provenance import CardLineage

logger = logging.getLogger(__name__)
TITLE_BYTE_CAP = 200
FACT_SUMMARY_BYTE_CAP = 4_096
# The wire forwards a unit object whole, so one over this cap is replaced before any series is cut.
_UNIT_OBJECT_BYTE_CAP = 512
_CUT_MARKER = "[cut]"
# The bytes around a block's title and fact summary. The id and the type are cut to their caps, so
# the bound fails only for a revision of more than ten digits.
BLOCK_ID_BYTES = 64
BLOCK_TYPE_BYTES = 32
# What a block shows. `line_chart`, the widest select a component admits, takes 8 values.
DIGEST_SHOW_CAP = 8
DIGEST_NAME_BYTE_CAP = 64
DIGEST_TIME_BYTE_CAP = 24
# A cut list keeps its leading items.
_SUBSET_RULE = "display order"
_HISTORY_PLAN_CAP = 1_000
HISTORY_CARD_CAP = 8
HISTORY_CARD_TITLE_BYTE_CAP = 100
_HISTORY_ERROR_BYTE_CAP = 100
CONVERSATION_DIGEST_MAX_BYTES = 5_000
# What the newest turn's ask and answer are cut to once that turn alone is over the digest's cap,
# halved each further try.
HISTORY_NEWEST_TEXT_CAP = CONVERSATION_DIGEST_MAX_BYTES // 2
_SENTENCE_END = re.compile(r"[.!?](?=\s)")


def cut_text(text: str, cap: int) -> str:
    """`text` when its serialised form fits `cap` bytes, else a prefix ending in `_CUT_MARKER`.
    Empty when `cap` cannot fit the marker.
    """
    if len(text) < cap and len(json.dumps(text)) <= cap:
        return text
    # Each character serialises to at least one byte, so a longer prefix cannot fit. Slicing first
    # keeps a long text cheap to cut.
    kept = text[: max(cap - len(_CUT_MARKER) - 2, 0)]
    while kept and len(json.dumps(kept + _CUT_MARKER)) > cap:
        kept = kept[:-1]
    cut = kept + _CUT_MARKER
    return cut if len(json.dumps(cut)) <= cap else ""


def _subset_label(*, showing: int, total: int) -> dict[str, Any]:
    return {"showing": showing, "total": total, "rule": _SUBSET_RULE}


def _factored_fact_summary(summary: Any) -> dict[str, Any] | None:
    """A wire fact summary with each coordinate every series shares stated once, and without the
    component id and revision, which the block has. `None` for a summary of another shape.
    """
    if not isinstance(summary, dict) or not isinstance(summary.get("series"), list):
        return None
    series = [item for item in summary["series"] if isinstance(item, dict)]
    if len(series) != len(summary["series"]):
        return None
    coordinates = [item.get("coordinates") or {} for item in series]
    first, *rest = coordinates or [{}]
    shared = {
        key: value
        for key, value in first.items()
        if all(key in other and other[key] == value for other in rest)
    }
    factored_series = []
    for item, own in zip(series, coordinates, strict=True):
        entry = {key: value for key, value in item.items() if key != "coordinates"}
        if kept := {key: value for key, value in own.items() if key not in shared}:
            entry["coordinates"] = kept
        factored_series.append(entry)
    factored = {
        key: value
        for key, value in summary.items()
        if key not in ("component_id", "revision", "series")
    }
    if shared:
        factored["shared_coordinates"] = shared
    factored["series"] = factored_series
    return factored


def _bounded_fact_summary(summary: Any) -> Any:
    """`summary`, factored where it can be, within `FACT_SUMMARY_BYTE_CAP`.

    A factored one over the cap keeps its leading series and labels them a subset, with the
    platform's total where the platform already cut it. Anything else over the cap becomes a
    `{"cut": ...}` stub. An oversized `unit` goes first, so it cannot crowd out the series.
    """
    factored = _factored_fact_summary(summary)
    platform_total = 0
    if factored is not None and isinstance(cut := factored.get("series_truncated"), dict):
        platform_total = cut.get("total", 0)
        factored["series_truncated"] = _subset_label(
            showing=len(factored["series"]), total=max(platform_total, len(factored["series"]))
        )
    shown = summary if factored is None else factored
    if len(json.dumps(shown)) <= FACT_SUMMARY_BYTE_CAP:
        return shown
    if (
        isinstance(summary, dict)
        and isinstance(unit := summary.get("unit"), dict)
        and len(json.dumps(unit)) > _UNIT_OBJECT_BYTE_CAP
    ):
        return _bounded_fact_summary({**summary, "unit": _CUT_MARKER})
    if factored is not None:
        series = factored["series"]
        total = max(platform_total, len(series))

        def leading(count: int) -> dict[str, Any]:
            return {
                **factored,
                "series": series[:count],
                "series_truncated": _subset_label(showing=count, total=total),
            }

        low, high = -1, len(series) - 1
        while low < high:
            middle = (low + high + 1) // 2
            if len(json.dumps(leading(middle))) <= FACT_SUMMARY_BYTE_CAP:
                low = middle
            else:
                high = middle - 1
        if low >= 0:
            return leading(low)
    size = len(json.dumps(summary))
    return {"cut": f"a {size}-byte fact summary exceeds the {FACT_SUMMARY_BYTE_CAP}-byte limit"}


def digest_block(component_id: str, entry: dict[str, Any]) -> dict[str, Any]:
    """One card of a canvas view in full, its texts bounded."""
    block: dict[str, Any] = {
        "component_id": cut_text(component_id, BLOCK_ID_BYTES),
        **model_entry(entry),
    }
    if isinstance(block.get("type"), str):
        block["type"] = cut_text(block["type"], BLOCK_TYPE_BYTES)
    if block.get("title") is not None:
        block["title"] = cut_text(str(block["title"]), TITLE_BYTE_CAP)
    if "fact_summary" in block:
        block["fact_summary"] = _bounded_fact_summary(block["fact_summary"])
    block |= _named(entry, cap=DIGEST_SHOW_CAP)
    if "entities" in block:
        block["entities"] = [
            cut_text(str(name), DIGEST_NAME_BYTE_CAP) for name in block["entities"]
        ]
    if "time" in block:
        block["time"] = cut_text(str(block["time"]), DIGEST_TIME_BYTE_CAP)
    return block


def recalled_entry(entry: dict[str, Any]) -> dict[str, Any]:
    return {**model_entry(entry), **_named(entry)}


def _named(entry: Mapping[str, Any], *, cap: int | None = None) -> dict[str, Any]:
    """At most `cap` of the entry's names, and how many the card draws when they are only some,
    since the platform's fact summary lists only the leading series.
    """
    if "entities" not in entry:
        return {}
    held = entry["entities"] if isinstance(entry["entities"], list) else [entry["entities"]]
    summary = entry.get("fact_summary")
    listed = _entity_names(summary)
    platform_cut = summary.get("series_truncated") if isinstance(summary, dict) else None
    total = max(len(held), len(set(listed)))
    # The platform counts series, which are as many as the names only where no two share one.
    if platform_cut and len(set(listed)) == len(listed):
        total = max(total, platform_cut.get("total", 0))
    shown = held[:cap]
    if len(shown) == total:
        return {"entities": shown}
    return {
        "entities": shown,
        "entities_truncated": _subset_label(showing=len(shown), total=total),
    }


def history_turn(
    turn: dict[str, Any], *, answer_cap: int | None = None, shrink: int = 0
) -> dict[str, Any]:
    """One turn of the conversation digest. `shrink` tightens the newest turn when it alone is over
    the digest's cap, halving every cap that many times.
    """
    cards = turn.get("cards") or []
    kept = [
        {
            **{
                key: value
                for key, value in card.items()
                if key
                not in (TURN_CARD_RUNS, TURN_CARD_PROJECTED, TURN_CARD_SPECS, TURN_CARD_READS)
            },
            **(
                {"title": cut_text(card["title"], HISTORY_CARD_TITLE_BYTE_CAP >> shrink)}
                if isinstance(card.get("title"), str)
                else {}
            ),
        }
        for card in cards[: HISTORY_CARD_CAP >> shrink]
    ]
    user, assistant = turn["user"], turn["assistant"]
    if answer_cap is not None:
        assistant = _leading_sentences(assistant, answer_cap)
    if shrink:
        user = cut_text(user, HISTORY_NEWEST_TEXT_CAP >> shrink)
        assistant = cut_text(assistant, HISTORY_NEWEST_TEXT_CAP >> shrink)
    record: dict[str, Any] = {"user": user, "assistant": assistant}
    plans = [
        cut_text(plan.digest_line(), _HISTORY_PLAN_CAP >> shrink)
        for plan in validated(
            PlanRecord, turn.get("plans") or (), reader="conversation digest", what="plan record"
        )
    ]
    if plans:
        record["plans"] = plans
    if kept:
        record["cards"] = kept
    if len(cards) > len(kept):
        record["cards_omitted"] = len(cards) - len(kept)
    if turn.get("error"):
        record["error"] = cut_text(turn["error"], _HISTORY_ERROR_BYTE_CAP >> shrink)
    if turn.get("ended_by") == NEW_QUESTION:
        record["ended"] = SET_ASIDE
    return record


def turn_identities(
    plans: Iterable[PlanRecord],
    *,
    held: Mapping[str, RecordedIdentity] | None = None,
) -> dict[str, RecordedIdentity]:
    """The identity of each source of `plans`, of each measure it offers beside its elected one, and
    of `held`, by spec_id. A source of that measure wins over the offer.

    An identity data-mcp would refuse, because it does not hash to its spec_id or is past
    `MAX_IDENTITY_BYTES`, is left out, so a later pin can resolve each entry.
    """
    offered: dict[str, RecordedIdentity] = {}
    found: dict[str, RecordedIdentity] = {}
    for plan in plans:
        for source in plan.sources:
            if source.identity is not None:
                found[source.spec_id] = RecordedIdentity(
                    identity=source.identity,
                    groups=source.groups,
                    resolved_sources=source.resolved_sources,
                )
            if source.elected_measure is not None:
                for alternative in source.elected_measure.alternatives:
                    if alternative.identity is not None:
                        offered.setdefault(
                            alternative.spec_id,
                            RecordedIdentity(
                                identity=alternative.identity,
                                groups=source.groups,
                                resolved_sources=source.resolved_sources,
                            ),
                        )
    found = {**offered, **(held or {}), **found}
    identities: dict[str, RecordedIdentity] = {}
    for spec_id, recorded in found.items():
        try:
            caller_definition(
                {"schema_version": 1, "spec_id": spec_id, "identity": recorded.identity}
            )
        except (IdentityMismatch, IdentityUnusable):
            logger.warning("not recording the identity of %s, which does not resolve", spec_id)
            continue
        identities[spec_id] = recorded
    return identities


def copied_sources(
    sources: Iterable[PlanSource], candidates: dict[str, RecordedIdentity]
) -> set[str]:
    """The spec_ids of `candidates` that one of `sources` copies over another window. A copy's
    identity is its source's with the window replaced, so the hashes tell which.
    """
    copied: set[str] = set()
    for source in sources:
        window = identity_window(source.identity or {})
        if window is None:
            continue
        for spec_id, recorded in candidates.items():
            # No copy of a version 2 identity is made in this repository.
            if spec_id == source.spec_id or is_version_2(recorded.identity):
                continue
            match window_edit(recorded.identity, window):
                case Copy(spec_id=windowed_id) if windowed_id == source.spec_id:
                    copied.add(spec_id)
                    break
                case Same() | Copy():
                    continue
    return copied


def validated[M: BaseModel](
    model: type[M], stored: Iterable[Any], *, reader: str, what: str
) -> list[M]:
    """A record that fails validation is logged and skipped, so a turn stored under an older schema
    still reads as the records that validate.
    """
    records: list[M] = []
    for raw in stored:
        try:
            records.append(model.model_validate(raw))
        except ValidationError as exc:
            fields = render_validation_errors_without_input(exc, model)
            logger.warning("%s: skipping a stored %s: %s", reader, what, fields)
    return records


def _leading_sentences(text: str, cap: int) -> str:
    """The leading sentences that fit `cap` characters, or a cut prefix when the first is already
    longer.
    """
    if len(text) <= cap:
        return text
    end = max((match.end() for match in _SENTENCE_END.finditer(text, 0, cap)), default=0)
    return text[:end] + _CUT_MARKER if end else cut_user_text(text, cap)


# The ids of every series the card draws. No digest, listing or recall states it.
SERIES_IDS = "series_ids"
# The intent `make_charts` drew the card from and the revision it was drawn as. The same intent
# again reads the card's figures while the canvas has that revision. No digest, listing or recall
# states it.
DRAWN_CARD = "drawn_card"
# The id of the card whose canvas slot this card took. No digest, listing or recall states it.
REPLACED_CARD_KEY = "replaces"
# The plan and step whose frame the card draws, which a card that takes its slot names too. No
# digest, listing or recall states it.
PLAN_LINK_KEY = "plan_link"
# The `CardRecord` of a card cut to some members or ordered as its user chose, which an edit reads.
# No digest, listing or recall states it.
CARD_RECORD_KEY = "card_record"


def card_record(entry: Mapping[str, Any] | None) -> CardRecord:
    return CardRecord.from_json((entry or {}).get(CARD_RECORD_KEY))


def keep_card_record(entry: dict[str, Any], record: CardRecord) -> None:
    """Replaces the one on `entry`. An empty record is left out."""
    if stored := record.as_json():
        entry[CARD_RECORD_KEY] = stored
    else:
        entry.pop(CARD_RECORD_KEY, None)


def digest_entry(component: dict[str, Any]) -> dict[str, Any]:
    """The stored entry of a component: what it is and shows, as names and no rows, with the ids of
    its series. The model never sees the rest of the resolved revision.
    """
    return {
        "type": str(component.get("type", "")),
        "title": block_title(component),
        "revision": int(component.get("revision") or 1),
        "fact_summary": component.get("fact_summary"),
        **({"warnings": w} if (w := component.get("warnings")) else {}),
        **_digest_shows(component),
        **drawn_series_ids(component),
    }


def drawn_series_ids(component: dict[str, Any]) -> dict[str, list[str]]:
    """Empty for a component with no resolved revision."""
    drawn = (component.get("payload") or {}).get("component")
    if not isinstance(drawn, dict):
        return {}
    series = drawn_series(drawn, component.get("fact_summary") or {})
    return {SERIES_IDS: [one.id for one in series if one.id]}


def model_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """A stored entry without the keys no model view may state."""
    return {
        key: value
        for key, value in entry.items()
        if key
        not in {
            SERIES_IDS,
            DRAWN_CARD,
            CARD_UNIT_KEY,
            REPLACED_CARD_KEY,
            PLAN_LINK_KEY,
            CARD_RECORD_KEY,
            "warnings",
        }
    }


def turn_component_entry(
    *,
    component_id: str,
    type: str | None,
    title: str | None,
    action: str,
    window: Any,
    runs: Mapping[str, Any] | None = None,
    reads: Sequence[str] = (),
) -> dict[str, Any]:
    """One `conversation.turn.components` entry. `window`, `runs` and `reads` are included only
    where known.
    """
    entry: dict[str, Any] = {
        "component_id": component_id,
        "type": type,
        "title": title,
        "action": action,
    }
    if window:
        entry["window"] = window
    entry.update(runs or {})
    if reads:
        entry[TURN_CARD_READS] = list(reads)
    return entry


def card_reads(part: str | None, lineage: CardLineage | None) -> list[str]:
    """The spec_ids of the datasets a card draws, as the turn names them: `part` whatever series
    served it, else the spec_id each retrieval of the plan step asked for, or the one it was
    served under where that is unknown.
    """
    if part is not None:
        return [part]
    asked = [
        member.requested_spec_id or member.served_ref["spec_id"]
        for member in (lineage.lineage if lineage is not None else ())
        if is_version_result(member.manifest)
    ]
    return list(dict.fromkeys(spec_id for spec_id in asked if spec_id))


def card_runs(component: Mapping[str, Any], lineage: CardLineage | None) -> dict[str, Any]:
    """The keys a turn card entry records for the card's partial and projected runs, each marked
    `reached` where the card's window reaches it.

    A run keeps its first year, which names the latest reported year before it. A served run ends at
    the card's drawn end, as the card's label does, and a run left out keeps its whole span.

    A card with no lineage, or no version result in it, records no runs, since its freshness lists
    runs already cut to the window it draws. Whether its data has projections is then unknown, so
    `TURN_CARD_PROJECTED` is `None` and the reply does not say there are none.
    """
    members = lineage.lineage if lineage is not None else ()
    manifests = [
        {"coverage": held_coverage(member.manifest)}
        for member in members
        if is_version_result(member.manifest)
    ]
    runs: list[dict[str, Any]] = []
    projected: bool | None = None if _card_specs(component) else False
    if manifests:
        summary = component.get("fact_summary")
        drawn = summary.get("window") if isinstance(summary, Mapping) else None
        drawn = drawn_window(drawn if isinstance(drawn, Mapping) else {}, manifests)
        periods = [(held_period(fact), fact.source) for fact in held_runs(manifests)]
        runs = [
            {
                **_drawn_end(period, drawn=drawn),
                "source": source,
                "reached": reaches(period, drawn=drawn),
            }
            for period, source in periods
        ]
        projected = any(holds_projections(manifest) for manifest in manifests)
    keys: dict[str, Any] = {}
    if runs:
        keys[TURN_CARD_RUNS] = runs
    if projected is not False:
        keys[TURN_CARD_PROJECTED] = projected
    if keys:
        keys[TURN_CARD_SPECS] = _card_specs(component)
    return keys


def _drawn_end(period: dict[str, Any], *, drawn: Mapping[str, Any]) -> dict[str, Any]:
    """A served run with its end cut to the end of the `drawn` window where that falls inside it."""
    last = period_year(drawn.get("end"))
    start, end = period_year(period.get("start")), period_year(period.get("end"))
    if not period.get("served") or last is None or start is None or end is None:
        return period
    return {**period, "end": str(last)} if start <= last < end else period


def _card_specs(component: Mapping[str, Any]) -> list[str]:
    provenance = component.get("provenance")
    inputs = provenance.get("inputs") if isinstance(provenance, Mapping) else None
    return [
        str(ref["spec_id"])
        for ref in inputs or ()
        if isinstance(ref, Mapping) and ref.get("spec_id")
    ]


def _digest_shows(component: dict[str, Any]) -> dict[str, Any]:
    """The entity names and time span from the component's fact summary. A key the summary cannot
    answer is left out. The platform's summary lists few series, so the list is kept whole.
    """
    summary = component.get("fact_summary") or {}
    names = _entity_names(summary)

    shows: dict[str, Any] = {}
    if names:
        shows["entities"] = list(dict.fromkeys(names))
    window = summary.get("window") or {}
    start = window.get("start") if isinstance(window, dict) else None
    end = window.get("end") if isinstance(window, dict) else None
    if start and end:
        shows["time"] = f"{start}-{end}"
    return shows


def _entity_names(summary: Any) -> list[str]:
    if not isinstance(summary, dict):
        return []
    return [
        str(series["label"])
        for series in summary.get("series") or []
        if isinstance(series, dict) and series.get("label")
    ]


def block_title(component: dict[str, Any]) -> str:
    """The resolved title, or the component type for a card with none, such as a note."""
    title = (component.get("payload") or {}).get("component", {}).get("title")
    if isinstance(title, dict) and isinstance(title.get("text"), str):
        return title["text"]
    return component.get("type", "component")


INHERIT: Any = object()
