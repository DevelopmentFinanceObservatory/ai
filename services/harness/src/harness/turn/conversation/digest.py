"""Conversation digest builders: the bounded canvas and history views a turn reads, and the card entries they quote."""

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
from data_mcp.definitions.identity import IdentityMismatch
from data_mcp.definitions.writes import (
    Copy,
    IdentityUnusable,
    Same,
    caller_definition,
    window_edit,
)
from pydantic import BaseModel, ValidationError

from harness.cards.charts.cuts import CardRecord
from harness.cards.charts.reply_figures import drawn_series
from harness.cards.records.plan import PlanRecord, PlanSource, RecordedIdentity
from harness.cards.records.text import (
    TURN_CARD_PROJECTED,
    TURN_CARD_READS,
    TURN_CARD_RUNS,
    TURN_CARD_SPECS,
    TURN_CARD_STEP,
)
from harness.cards.units.card import CARD_UNIT_KEY
from harness.pipeline.surface.retrieved import held_coverage, is_version_result
from harness.plan.model.text import cut_user_text
from harness.turn.conversation.usage import NEW_QUESTION, SET_ASIDE
from harness.turn.slots.frames import PlanStepRef

if TYPE_CHECKING:
    from harness.cards.frames.provenance import CardLineage

logger = logging.getLogger(__name__)
TITLE_BYTE_CAP = 200
FACT_SUMMARY_BYTE_CAP = 4_096
# The wire forwards a unit object whole, so a unit over this cap is replaced
# by `_CUT_MARKER` before any series is cut.
_UNIT_OBJECT_BYTE_CAP = 512
_CUT_MARKER = "[cut]"
# Around its title and fact summary a block carries the keys, a type name of up
# to `BLOCK_TYPE_BYTES` (the longest `ComponentType` is 16), the revision (an
# integer the platform mints, taken to be at most ten digits), and a component
# id of up to `BLOCK_ID_BYTES` (the platform mints `cmp_` and 16 hex digits).
# `_BLOCK_FRAME_BYTES` covers the keys, the type and the revision, and the id
# adds its own cap. The id and the type are cut to their caps, so the bound
# holds for any input except a revision of more than ten digits.
BLOCK_ID_BYTES = 64
BLOCK_TYPE_BYTES = 32
# What a block shows (`_named`): up to `DIGEST_SHOW_CAP` entity names
# (`line_chart`, the widest select a component admits, takes 8 values), each cut
# to `DIGEST_NAME_BYTE_CAP`, and a time span cut to `DIGEST_TIME_BYTE_CAP`.
# `_BLOCK_SHOWS_BYTES` covers the list with its key, brackets and separators,
# and the time span with its key.
# A list cut to its cap carries an `entities_truncated` label of up to
# `_SUBSET_LABEL_BYTES`, key included (`_subset_label`).
DIGEST_SHOW_CAP = 8
DIGEST_NAME_BYTE_CAP = 64
DIGEST_TIME_BYTE_CAP = 24
# The rule that chooses which items a cut list keeps: its leading items, in the
# order the card displays them.
_SUBSET_RULE = "display order"
_HISTORY_PLAN_CAP = 1_000
HISTORY_CARD_CAP = 8
HISTORY_CARD_TITLE_BYTE_CAP = 100
_HISTORY_ERROR_BYTE_CAP = 100
CONVERSATION_DIGEST_MAX_BYTES = 5_000
# What a newest turn's ask and answer are cut to once the newest turn alone
# is over the digest's cap, halved each further try.
HISTORY_NEWEST_TEXT_CAP = CONVERSATION_DIGEST_MAX_BYTES // 2
# Where a sentence ends: its closing mark, when whitespace follows.
_SENTENCE_END = re.compile(r"[.!?](?=\s)")


def cut_text(text: str, cap: int) -> str:
    """`text` when its serialised form fits `cap` bytes, else a prefix ending
    in `_CUT_MARKER` that does. Empty when `cap` cannot hold the marker."""
    if len(text) < cap and len(json.dumps(text)) <= cap:
        return text
    # Each character serialises to at least one byte, and the quotes and the
    # marker take `len(_CUT_MARKER) + 2` more, so a longer prefix cannot fit.
    # Slicing first keeps a long text cheap to cut.
    kept = text[: max(cap - len(_CUT_MARKER) - 2, 0)]
    while kept and len(json.dumps(kept + _CUT_MARKER)) > cap:
        kept = kept[:-1]
    cut = kept + _CUT_MARKER
    return cut if len(json.dumps(cut)) <= cap else ""


def _subset_label(*, showing: int, total: int) -> dict[str, Any]:
    """The label a cut list carries, so a model reads `showing` items as a
    subset of `total` chosen by `_SUBSET_RULE`."""
    return {"showing": showing, "total": total, "rule": _SUBSET_RULE}


def _factored_fact_summary(summary: Any) -> dict[str, Any] | None:
    """A wire fact summary with each coordinate that every series holds at
    the same value stated once, as `shared_coordinates`. Every other
    coordinate stays on the series that holds it. The component id and
    revision, which the block carries, are left out. None for a summary that
    is not a dict whose series are dicts."""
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
    """`summary`, factored where it can be (`_factored_fact_summary`), when
    that fits `FACT_SUMMARY_BYTE_CAP`. Over it, a factored summary keeps the
    most leading series that fit, and `series_truncated` labels them a subset
    of the card's series chosen by `_SUBSET_RULE`. A summary the platform
    already cut (its own `series_truncated`) states the platform's total in
    that label. Anything else over the cap becomes a `{"cut": ...}` stub
    stating the summary's size and the limit. A summary over the cap first has
    any `unit` object over `_UNIT_OBJECT_BYTE_CAP` replaced by `_CUT_MARKER`,
    so it cannot crowd out the series."""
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

        # The largest count that fits, by bisection, since each series kept adds bytes.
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
    """One card of a canvas view in full: the stored entry with its id, type,
    title, fact summary and what it shows bounded (`_named`). The stored entry stays
    whole for `recalled_entry` and the composition "add" op. The keys `model_entry`
    drops are left out."""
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
    """A stored entry as `recall` gives one card: every name and fact it holds."""
    return {**model_entry(entry), **_named(entry)}


def _named(entry: Mapping[str, Any], *, cap: int | None = None) -> dict[str, Any]:
    """The names a stored `entry` holds, at most `cap` of them, and under
    `entities_truncated` how many the card draws when they are only some: the platform's
    fact summary lists a card's leading series and counts the rest."""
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
    """One turn of the conversation digest.

    The ask is whole, and the answer whole unless `answer_cap` holds it to
    its leading sentences (`_leading_sentences`). `shrink` tightens the
    newest turn when it alone is over the digest's cap: the ask and answer
    are cut to `HISTORY_NEWEST_TEXT_CAP` bytes and every other cap is
    halved, `shrink` times each. Past the cards' cap, `cards_omitted` counts
    the cards left out."""
    cards = turn.get("cards") or []
    kept = [
        {
            **{
                key: value
                for key, value in card.items()
                if key
                not in (
                    TURN_CARD_RUNS,
                    TURN_CARD_PROJECTED,
                    TURN_CARD_SPECS,
                    TURN_CARD_READS,
                    TURN_CARD_STEP,
                )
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
    """The identity of each source of `plans`, and each of `held`, identities the turn
    holds with no block, by spec_id.

    A plan source states its identity (`PlanSource`) and the identity of each measure
    it offers beside its own (`ElectedMeasure.alternatives`), with the source's named
    sets, so a pin of one is read from Search's answer for it. A source of that
    measure's own wins. An identity data-mcp's `resolve_definition` would refuse
    (`caller_definition`: one that does not hash to its spec_id, or one past
    `MAX_IDENTITY_BYTES` as compact JSON) is left out, so each entry is one a later
    pin can resolve, and none takes more than that cap."""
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
    """The spec_ids of `candidates` that one of `sources` copies over another window.

    A copy's identity is its source's with its window replaced
    (`data_mcp.definitions.writes.window_edit`), so a candidate whose
    identity over the copy's window hashes to the copy's spec_id is the one
    it copies.
    """
    copied: set[str] = set()
    for source in sources:
        window = identity_window(source.identity or {})
        if window is None:
            continue
        for spec_id, recorded in candidates.items():
            # No copy of a version 2 identity is made in this repository
            # (`data_mcp.definitions.writes.unapplied_window` refuses each).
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
    """Each of `stored` as a `model`. A record that fails validation is logged
    and skipped, so a turn stored under an older schema still reads as the
    records that do validate."""
    records: list[M] = []
    for raw in stored:
        try:
            records.append(model.model_validate(raw))
        except ValidationError as exc:
            fields = render_validation_errors_without_input(exc, model)
            logger.warning("%s: skipping a stored %s: %s", reader, what, fields)
    return records


def _leading_sentences(text: str, cap: int) -> str:
    """`text` when it is at most `cap` characters, else its leading sentences
    that fit `cap` ending in `_CUT_MARKER`, or, when its first sentence is
    already longer, a prefix cut to `cap` (`harness.plan.model.text.cut_user_text`)."""
    if len(text) <= cap:
        return text
    end = max((match.end() for match in _SENTENCE_END.finditer(text, 0, cap)), default=0)
    return text[:end] + _CUT_MARKER if end else cut_user_text(text, cap)


# The key of a stored component entry holding the id of every series the card
# draws. No digest, listing or recall states it, and `canvas_series_ids` reads it.
SERIES_IDS = "series_ids"
# The key of a stored entry holding, for a card `make_charts` drew, the intent
# it was written from and the revision it was drawn as. A later `make_charts`
# of the same intent reads the card's figures instead of drawing it again
# while the canvas holds that revision (`canvas_cards`). No digest, listing or
# recall states it.
DRAWN_CARD = "drawn_card"
# The key of a stored entry holding the id of the card whose canvas slot this
# card took (`ComponentCreated.replaces`), set by the swap that landed it
# (`harness.studio.edit.reads.swapped`). The state read gives it on the card's
# `StoredCard`. No digest, listing or recall states it.
REPLACED_CARD_KEY = "replaces"
# The key of a stored entry holding the plan and plan step whose frame the
# card draws (`harness.wire.frames.PlanLink`), which its `component.created` names
# in `created_from`, so a card that takes its slot names them too
# (`harness.studio.edit.reads.swapped`). No digest, listing or recall states it.
PLAN_LINK_KEY = "plan_link"
# The key of a stored entry holding the card's `harness.cards.charts.cuts.CardRecord`, for
# a card cut to some of its members or ordered as its user chose. An edit of the card
# reads it. No digest, listing or recall states it.
CARD_RECORD_KEY = "card_record"


def card_record(entry: Mapping[str, Any] | None) -> CardRecord:
    """The `CardRecord` the stored `entry` keeps (`CARD_RECORD_KEY`), empty for none."""
    return CardRecord.from_json((entry or {}).get(CARD_RECORD_KEY))


def keep_card_record(entry: dict[str, Any], record: CardRecord) -> None:
    """Keep `record` on the stored `entry` in place of the one it holds; an empty one is
    left out."""
    if stored := record.as_json():
        entry[CARD_RECORD_KEY] = stored
    else:
        entry.pop(CARD_RECORD_KEY, None)


def digest_entry(component: dict[str, Any]) -> dict[str, Any]:
    """The stored entry of a component: the per-component slice of the
    models' canvas views, and the ids of the series it draws
    (`drawn_series_ids`). The digest slice states what the card is and what
    it shows, as names only, no rows: the entities it draws and the span it
    covers. The resolved revision in `payload` contributes only its title
    (`block_title`) and its series ids. The model never sees the rest of
    it."""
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
    """The `SERIES_IDS` member of a stored entry: the id of every series
    the resolved revision in `component`'s `payload` draws
    (`harness.cards.charts.reply_figures.drawn_series`). Empty for a component that
    carries no resolved revision, so its entry states no ids."""
    drawn = (component.get("payload") or {}).get("component")
    if not isinstance(drawn, dict):
        return {}
    series = drawn_series(drawn, component.get("fact_summary") or {})
    return {SERIES_IDS: [one.id for one in series if one.id]}


def model_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """A stored entry as a model may read it, without its `SERIES_IDS`,
    `DRAWN_CARD`, `CARD_UNIT_KEY`, `REPLACED_CARD_KEY`, `PLAN_LINK_KEY`,
    `CARD_RECORD_KEY` and `warnings`, which the state read gives the website and no model view states."""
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
    plan_step: PlanStepRef | None = None,
) -> dict[str, Any]:
    """One `conversation.turn.components` entry, `window` included only when
    the digest entry resolved one (the `time` of `_digest_shows`), and the
    card's partial and projected runs (`runs`, `card_runs`) and the datasets it draws
    (`reads`, `card_reads`) where it states any, and the plan step its frame came from.
    `land_component`'s docstring says what reads it back."""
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
    if plan_step is not None:
        entry[TURN_CARD_STEP] = list(plan_step)
    return entry


def card_reads(part: str | None, lineage: CardLineage | None) -> list[str]:
    """The spec_ids of the datasets a card draws, as the turn names them: `part`, the one
    its frame was fetched by, whatever series served it, else each retrieval behind a plan
    step's frame (`lineage`), by the spec_id its `get_data` call asked for, which the
    plan's record names as a source, or the one it was served under where the call's is
    unknown (`ProvenanceInput.requested_spec_id`). Empty when neither is known."""
    if part is not None:
        return [part]
    asked = [
        member.requested_spec_id or member.served_ref["spec_id"]
        for member in (lineage.lineage if lineage is not None else ())
        if is_version_result(member.manifest)
    ]
    return list(dict.fromkeys(spec_id for spec_id in asked if spec_id))


def card_runs(component: Mapping[str, Any], lineage: CardLineage | None) -> dict[str, Any]:
    """The keys a turn card entry records for the partial and projected runs
    of `component`, a card drawn from the frame of `lineage`: every run its
    versions state (`TURN_CARD_RUNS`: each version's `coverage.held_back_runs`, read by
    `harness.pipeline.surface.retrieved.held_coverage` and merged by
    `common.reading.held_note.held_runs`), with its `source` and marked `reached`
    where the card's window, or its versions' years where it states none, reaches it
    (`common.reading.held_note.reaches`, `drawn_window`). A run keeps its first year,
    which names the latest reported year before it. A drawn (`served`) run ends at the
    card's drawn end where that falls inside it (`_drawn_end`), as the card's label
    does (`harness.studio.clients.summaries._held_periods`), and a run left out keeps
    its whole span. The keys also record whether a version states a projected run at
    all (`TURN_CARD_PROJECTED`, `common.reading.held_note.holds_projections`) and the
    spec_ids the card reads (`TURN_CARD_SPECS`). The reply's closing line and
    projection chip read them (`harness.cards.records.text.held_back_line`,
    `projection_chip`).

    A card with no lineage, or a lineage holding no version result, records no
    runs, since its freshness lists runs already cut to the window it draws,
    which would word a cut run's first year as the run's. Whether its data
    holds projections is then unknown, so a card reading any spec_id records
    `TURN_CARD_PROJECTED` as `None`, and the reply does not say the data
    holds none. Any other card stating no run records none of these keys.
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
    """`period`, a wire `HeldPeriod` dict, with a drawn (`served`) run's end
    cut to the end of `drawn`, the card's `{start, end}` window, where that
    falls inside the run."""
    last = period_year(drawn.get("end"))
    start, end = period_year(period.get("start")), period_year(period.get("end"))
    if not period.get("served") or last is None or start is None or end is None:
        return period
    return {**period, "end": str(last)} if start <= last < end else period


def _card_specs(component: Mapping[str, Any]) -> list[str]:
    """The spec_ids a component's wire provenance reads (`Provenance.inputs`)."""
    provenance = component.get("provenance")
    inputs = provenance.get("inputs") if isinstance(provenance, Mapping) else None
    return [
        str(ref["spec_id"])
        for ref in inputs or ()
        if isinstance(ref, Mapping) and ref.get("spec_id")
    ]


def _digest_shows(component: dict[str, Any]) -> dict[str, Any]:
    """The `entities` / `time` keys of a digest entry, from the component's
    wire fact summary: each series carries the entity's label and `window`
    the resolved span. The summary is decoded for its names only, and a key
    the summary cannot answer is left out. The platform's summary lists few series
    however many the frame holds, so the list is kept whole."""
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
    """The series labels a wire fact summary draws, in display order. Empty
    for a summary that is not a dict."""
    if not isinstance(summary, dict):
        return []
    return [
        str(series["label"])
        for series in summary.get("series") or []
        if isinstance(series, dict) and series.get("label")
    ]


def block_title(component: dict[str, Any]) -> str:
    """A block's display title, from the resolved revision's
    `component.title.text`, or the component type when that member carries
    no title (a note or a source card)."""
    title = (component.get("payload") or {}).get("component", {}).get("title")
    if isinstance(title, dict) and isinstance(title.get("text"), str):
        return title["text"]
    return component.get("type", "component")


INHERIT: Any = object()
