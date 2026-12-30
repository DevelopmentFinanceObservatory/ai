"""Wire-contract conformance checks over studio frame streams.

The contract layer of harness-studio-v1: mechanical, model-free assertions
that any recorded stream (a scripted run or a live run) obeys the
invariants `docs/frontend-interface.md` promises the frontend:

- every frame validates against `harness.wire.frames.STUDIO_FRAME_ADAPTER`
- `seq` starts at 0 per turn and strictly increases across resumed segments
- a turn ends on `done` or `error`, exactly once, with nothing after it
  (which also rules out `done` following a stream-fatal `error`)
- composition revisions strictly increase across `composition.updated`
  frames, and the `composition_id` never changes within a conversation
- `component.revised` only ever names a component the conversation has seen
- every number in a `message.complete` is grounded in the turn's fact
  frames — fact summaries, step results, plan text, the periods a component
  draws, the first and last value of each series it draws, its series count
  and the counts of a cut card's title, or a prior
  turn's fact summaries and approved plans, or is a
  value a component draws (cited to four or more significant figures), or one
  a drawn calculation took in (`SourceFacts.operands`), or a
  year, count or date of the dataset the sentence names, from a card's note
  or a `sources` read (`evals.studio.source_facts`), or stands in a line the
  harness closes the reply with (`evals.studio.closing_lines`); ids,
  revisions, and timestamps are structure and never ground anything
- a live runner additionally holds each SSE response to `check_segment`:
  exactly one terminal frame, last (a flat transcript has lost its
  segment boundaries, so `check_transcript` cannot assert this)

`check_reply` holds a turn's closing message to the figures its cards
supplied: the values a `make_charts` result lists under `reply_figures`,
each beside its own series and its own period.

Beyond the contract, a case names the properties it holds in its `checks`
list (`CASE_CHECKS`, run by `run_case_checks`). Those read a case's
`Evidence`: the frames of each turn and, when the studio runs scripted
(`orchestrator_scripted`), the log of every model request and tool call, so a
property of what a model was shown is asserted on the request itself.

Frames are plain dicts (as decoded from SSE `data:` lines). All checks return
violation strings; an empty list is a pass.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Iterator, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Any, NamedTuple

from harness.cards.charts.reply_figures import drawn_series, series_ends
from harness.wire.frames import STUDIO_FRAME_ADAPTER
from pydantic import ValidationError

from evals.studio.closing_lines import closing_numbers
from evals.studio.source_facts import (
    Operand,
    SourceFacts,
    beside_its_year,
    dated_years,
    noted,
    quoted,
    sentence_at,
)

TERMINAL_EVENTS = frozenset({"done", "error", "plan.proposed", "elicitation.request"})
TURN_FINAL_EVENTS = frozenset({"done", "error"})

# Measured or structural fields inside otherwise-fact structures; excluded
# from the grounding corpus so a coincidental match can't launder an
# ungrounded number.
_NON_FACT_KEYS = frozenset({"duration_ms", "seq", "message_seq"})

_NUMBER_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?")

_PERCENT = re.compile(r"\s?(?:%|per\s?cent(?:age points?)?\b)", re.IGNORECASE)
# What joins a number to the next where one per cent sign serves both: "2.04 and 8.13%", and
# a comma where the next is itself joined so: "2.04, 8.13 and 9.10%".
_JOINED = re.compile(r"\s*(?:(?:, ?)?\b(?:and|or|to)\b|[-\u2013\u2014])\s*", re.IGNORECASE)
_LISTED = re.compile(r"\s*,\s*")
_BARE_YEAR = re.compile(r"(?:19|20)\d{2}")
# The words that say which way a change went, and those that can say it but also compare or
# name a group ("lower-middle-income countries"), which count where no other word does.
_ROSE = re.compile(
    r"\b(?:grew|grow\w*|rose|ris(?:e|es|en|ing)|increas\w*|gain\w*|climb\w*|jump\w*|surg\w*"
    r"|expan[ds]\w*)\b",
    re.IGNORECASE,
)
_FELL = re.compile(
    r"\b(?:f[ae]ll\w*|declin\w*|decreas\w*|dropp?\w*|shrank|shr[iu]nk\w*|contract\w*|reduc\w*"
    r"|slipp?\w*|dipp?(?:ed|ing|s)?|plung\w*|halv\w*|lost|loss|cut|negative|minus)\b",
    re.IGNORECASE,
)
_UP = re.compile(r"\b(?:higher(?!-)|up(?! to\b))\b", re.IGNORECASE)
_DOWN = re.compile(r"\b(?:lower(?!-|\smiddle|\sincome)|down)\b", re.IGNORECASE)
# A minus sign right before a number: no hyphen of a range, and no bullet of a list.
_MINUS = re.compile(r"(?<![\w-])[-\u2212]$|\u2212\s$")

# A scale word after a number multiplies it: "7.6 million" is 7,600,000.
_SCALE_WORD = re.compile(r"\s*(thousand|million|billion|trillion)\b", re.IGNORECASE)
_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}

# A source's own series code, whose digits are no number: "SL.UEM.1524.ZS".
_SERIES_CODE = re.compile(r"\b[A-Z]{2}(?:\.[A-Z0-9]+)+\.[A-Z][A-Z0-9]*\b")

# Small counts ("2 series", "3 steps") are derivable from structure; only
# larger integers, years, and decimals must ground.
_GROUNDING_INT_FLOOR = 12

# Fewest significant figures at which a drawn chart point grounds a citation.
_DRAWN_MIN_SIGNIFICANT_FIGURES = 4

# A reply rounds a figure to this many significant figures, as the platform's
# fact summary does. A number written to fewer states a figure only when it
# is the figure's whole value.
REPLY_SIGNIFICANT_FIGURES = 3


def validate_frames(frames: list[dict[str, Any]]) -> list[str]:
    violations = []
    for index, frame in enumerate(frames):
        try:
            STUDIO_FRAME_ADAPTER.validate_python(frame)
        except ValidationError as error:
            event = frame.get("event", "<missing event>")
            violations.append(f"frame {index} ({event}): fails contract validation: {error}")
    return violations


def split_turns(frames: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The contract says a new turn starts at seq 0 — that reset is the turn
    boundary. Splitting on the boundary lets `check_turn` catch frames
    trailing a terminal: they stay in the same turn and fail the
    terminal-is-last rule."""
    turns: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for frame in frames:
        if current and frame.get("seq") == 0:
            turns.append(current)
            current = []
        current.append(frame)
    if current:
        turns.append(current)
    return turns


def check_turn(turn: list[dict[str, Any]], *, label: str = "turn") -> list[str]:
    violations = []

    seqs = [frame.get("seq") for frame in turn]
    if seqs and seqs[0] != 0:
        violations.append(f"{label}: first frame has seq {seqs[0]}, contract says 0")
    for previous, current in itertools.pairwise(seqs):
        if previous is None or current is None or current <= previous:
            violations.append(f"{label}: seq not strictly increasing ({previous} -> {current})")
            break

    events = [frame.get("event") for frame in turn]
    if events and events[-1] not in TURN_FINAL_EVENTS:
        violations.append(f"{label}: ends on '{events[-1]}', not done/error (incomplete turn)")
    for index, event in enumerate(events[:-1]):
        if event in TURN_FINAL_EVENTS:
            violations.append(
                f"{label}: {event} at position {index} is followed by more frames — "
                "done/error end the turn"
            )
    if events.count("done") > 1:
        violations.append(f"{label}: more than one done frame")
    return violations


def check_conversation(
    frames: list[dict[str, Any]], *, complete_conversation: bool = False
) -> list[str]:
    """Cross-turn invariants over one conversation's frames, in stream order.

    `complete_conversation=True` additionally requires every
    `component.revised` to name a component this stream created — sound only
    when the frames cover the conversation from its first turn (the runner's
    case; a transcript may record a later slice).
    """
    violations = []

    composition_id: str | None = None
    last_updated_revision = 0
    seen_components: set[str] = set()
    for index, frame in enumerate(frames):
        event = frame.get("event")
        manifest = None
        if event == "composition.updated":
            manifest = frame.get("manifest")
        elif event == "done":
            manifest = frame.get("composition")
        if manifest:
            if composition_id is None:
                composition_id = manifest.get("composition_id")
            elif manifest.get("composition_id") != composition_id:
                violations.append(
                    f"frame {index}: composition_id changed mid-conversation "
                    f"({composition_id} -> {manifest.get('composition_id')})"
                )
            revision = manifest.get("revision", 0)
            if event == "composition.updated":
                if revision <= last_updated_revision:
                    violations.append(
                        f"frame {index}: composition revision not strictly increasing "
                        f"({last_updated_revision} -> {revision})"
                    )
                last_updated_revision = revision
            elif revision < last_updated_revision:
                violations.append(
                    f"frame {index}: done carries composition revision {revision}, "
                    f"older than the last composition.updated ({last_updated_revision})"
                )
            # Blocks may reference components streamed before this recording
            # (a resumed conversation), so only frame-level references are
            # held to the seen set below.
        if event == "component.created":
            seen_components.add(frame.get("component_id", ""))
        if event == "component.revised":
            if complete_conversation and frame.get("component_id") not in seen_components:
                violations.append(
                    f"frame {index}: component.revised for {frame.get('component_id')!r}, "
                    "never streamed as component.created in this conversation"
                )
            seen_components.add(frame.get("component_id", ""))
    return violations


@dataclass(frozen=True)
class Citation:
    """One number narration cites. `decimals` and `figures` come from the
    written digits, so "1.260" keeps the zero a float would drop. `percent` is
    whether it is written as a percentage (`_percent_numbers`)."""

    written: str
    value: float
    scale: float
    decimals: int
    figures: int
    percent: bool = False


def _percent_numbers(text: str) -> set[int]:
    """Where each number `text` writes as a percentage starts: one with a per cent sign or
    word after it, or joined to one that has it. A year joined to one is no percentage."""
    found: set[int] = set()
    following: re.Match[str] | None = None
    for match in reversed(list(_NUMBER_TOKEN.finditer(text))):
        if _PERCENT.match(text, match.end()) or (
            following is not None
            and following.start() in found
            and (
                _JOINED.fullmatch(text, match.end(), following.start())
                or (
                    _LISTED.fullmatch(text, match.end(), following.start())
                    and not _PERCENT.match(text, following.end())
                )
            )
            and not _BARE_YEAR.fullmatch(match.group())
        ):
            found.add(match.start())
        following = match
    return found


def cited(text: str) -> Iterator[tuple[int, Citation, bool]]:
    """Every number `text` writes, with where it starts and whether it is a
    structural count: a bare integer up to the grounding floor, which is no
    quantitative claim unless written as a percentage or with a scale word.
    "7.60 million" is value 7.6 at scale 1e6, written to 2 decimals and 3
    significant figures. The digits of a source's series code are skipped. Known
    residual gaps, accepted: scientific notation,
    and malformed thousands separators ("1,2" reads as 12)."""
    codes = [code.span() for code in _SERIES_CODE.finditer(text)]
    percents = _percent_numbers(text)
    for match in _NUMBER_TOKEN.finditer(text):
        if any(start <= match.start() < end for start, end in codes):
            continue
        token = match.group()
        digits = token.replace(",", "")
        try:
            value = float(digits)
        except ValueError:
            continue
        scale_word = _SCALE_WORD.match(text, match.end())
        scale = _SCALES[scale_word.group(1).lower()] if scale_word else 1.0
        written = text[match.start() : scale_word.end()] if scale_word else token
        is_percent = match.start() in percents
        structural = (
            not is_percent
            and not scale_word
            and value == int(value)
            and abs(value) <= _GROUNDING_INT_FLOOR
        )
        whole, _, fraction = digits.partition(".")
        citation = Citation(
            written=written,
            value=value,
            scale=scale,
            decimals=len(fraction),
            figures=len((whole + fraction).lstrip("0")),
            percent=is_percent,
        )
        yield match.start(), citation, structural


def _numbers_in_prose(text: str) -> set[float]:
    """Numbers in a fact STRING. Identifiers are excluded: a string with no
    whitespace that is not itself a number (component ids, dcids, ISO
    timestamps, catalog versions) contributes nothing — otherwise the
    digits inside `cmp_01M13ABC2026` would ground an invented "2026"."""
    stripped = text.strip()
    if not stripped:
        return set()
    if " " not in stripped:
        try:
            return {abs(float(stripped.replace(",", "")))}
        except ValueError:
            return set()
    found: set[float] = set()
    for token in _NUMBER_TOKEN.findall(stripped):
        try:
            found.add(float(token.replace(",", "")))
        except ValueError:
            continue
    return found


def _numbers_in_data(node: Any) -> set[float]:
    """Every quantitative value reachable in a fact structure."""
    found: set[float] = set()
    if isinstance(node, bool):
        return found
    if isinstance(node, (int, float)):
        found.add(abs(float(node)))
    elif isinstance(node, str):
        found |= _numbers_in_prose(node)
    elif isinstance(node, dict):
        for key, value in node.items():
            if key in _NON_FACT_KEYS:
                continue
            found |= _numbers_in_data(value)
    elif isinstance(node, list):
        for item in node:
            found |= _numbers_in_data(item)
    return found


def _drawn_fields(node: Any) -> Iterator[tuple[str, Any]]:
    """Every `value` number and `period` string a component draws, whatever
    block holds them (stat card, chart point, table row)."""
    if isinstance(node, dict):
        for key, child in node.items():
            if (
                key == "value" and isinstance(child, (int, float)) and not isinstance(child, bool)
            ) or (key == "period" and isinstance(child, str)):
                yield key, child
            else:
                yield from _drawn_fields(child)
    elif isinstance(node, list):
        for child in node:
            yield from _drawn_fields(child)


def _drawn_values(frame: dict[str, Any]) -> set[float]:
    """The magnitudes a component draws. A chart holds hundreds of them, and a
    citation of up to three figures lands within half a unit of one by
    chance, so `_grounded` accepts these only for longer citations."""
    component = (frame.get("payload") or {}).get("component")
    return {abs(float(child)) for key, child in _drawn_fields(component) if key == "value"}


def _drawn_periods(frame: dict[str, Any]) -> set[float]:
    """Years at period endpoints; month and day digits are not quantitative facts."""
    component = (frame.get("payload") or {}).get("component")
    return {
        float(year)
        for key, child in _drawn_fields(component)
        if key == "period"
        for year in re.findall(r"(?:^|/)([0-9]{4})(?=$|-|/)", child)
    }


def round_significant(value: float, figures: int) -> float:
    if value == 0:
        return 0.0
    return round(value, figures - 1 - math.floor(math.log10(abs(value))))


def _drawn_ends(frame: dict[str, Any]) -> set[float]:
    """The first and last value by period (`series_ends`) of every series a
    component draws, rounded as the platform's fact summary rounds them. The
    summary lists twelve series of a card and `make_charts` gives a reply those two values of any
    series drawn, so each grounds the citation that writes it at that precision,
    whichever series it is of."""
    component = (frame.get("payload") or {}).get("component") or {}
    return {
        abs(round_significant(value, REPLY_SIGNIFICANT_FIGURES))
        for series in drawn_series(component, frame.get("fact_summary") or {})
        for _, value in series_ends(series) or ()
    }


# The unit a card's fact summary names for a change as a fraction of the start.
RELATIVE_CHANGE = "Relative change"


class _Change(NamedTuple):
    """A drawn change as a percentage, with its sign, and whether its series starts or ends
    on it."""

    percent: float
    end: bool


def _changes(frame: dict[str, Any]) -> set[_Change]:
    """The changes a component draws as fractions of the start, as the percentages a reply
    writes them as: 0.0204 is "2.04%"."""
    component = (frame.get("payload") or {}).get("component") or {}
    summary = frame.get("fact_summary") or {}
    return {
        _Change(100 * float(value), (period, value) in (series_ends(series) or ()))
        for series in drawn_series(component, summary)
        if RELATIVE_CHANGE in (series.unit, summary.get("unit"))
        for period, value in series.points
    }


def _states_change(citation: Citation, change: _Change) -> bool:
    """Whether a percentage writes `change`: whole, or rounded to the decimals of a citation
    of `_DRAWN_MIN_SIGNIFICANT_FIGURES` figures. One figure fewer states only a series' first
    or last, as for any drawn value, and so do two."""
    value = abs(change.percent)
    if math.isclose(citation.value, value, rel_tol=1e-9):
        return True
    if citation.figures >= _DRAWN_MIN_SIGNIFICANT_FIGURES:
        return round(value, citation.decimals) == citation.value
    return change.end and any(
        math.isclose(citation.value, round_significant(value, figures), rel_tol=1e-9)
        for figures in (REPLY_SIGNIFICANT_FIGURES, 2)
        if figures in (citation.figures, REPLY_SIGNIFICANT_FIGURES)
    )


def _wrong_way(text: str, at: int, changes: Set[_Change]) -> bool:
    """Whether the sentence of `text` around `at` says of `changes`, those the percentage
    there may state, that they went the other way. A minus sign on the number says it, then
    the nearest of `_ROSE` and `_FELL`, then the nearest of `_UP` and `_DOWN`. A sentence
    with none does not say."""
    start, end = sentence_at(text, at)
    if _MINUS.search(text[start:at]):
        return all(change.percent > 0 for change in changes)
    for up, down in ((_ROSE, _FELL), (_UP, _DOWN)):
        said = [
            (min(abs(match.start() - at), abs(match.end() - at)), rose)
            for words, rose in ((up, True), (down, False))
            for match in words.finditer(text, start, end)
        ]
        if said:
            rose = min(said)[1]
            return all(change.percent < 0 if rose else change.percent > 0 for change in changes)
    return False


# The suffix `make_charts` writes on the title of a cut card
# (`harness.cards.charts.cuts.Cut.words`): how many it draws, of how many with a value.
_CUT_TITLE = re.compile(r"\((\d+) [a-z, ]+ of (\d+) in ")


def _card_counts(frame: dict[str, Any]) -> set[float]:
    """The counts a `make_charts` result states of a card in `holds`, read
    where the stream carries them: `series_count` is the number of series
    the payload's component draws, and a cut card's `cut.drawn` and
    `cut.with_a_value` are the two numbers of its title's suffix."""
    component = (frame.get("payload") or {}).get("component") or {}
    drawn = drawn_series(component, frame.get("fact_summary") or {})
    title = component.get("title")
    cut = _CUT_TITLE.search(str(title.get("text") if isinstance(title, Mapping) else title or ""))
    return {float(len(drawn)), *(float(count) for count in (cut.groups() if cut else ()))}


# How many of a card's series are left after the first and last, which the assistant's
# instructions have it name: "the remaining 22" of 24.
_LEFT_OVER = re.compile(r"\b(?:remaining|other)\s+(\d+)\b", re.IGNORECASE)


def _left_over(text: str, turn: Sequence[Mapping[str, Any]]) -> set[int]:
    """Where `text` counts the series a card of `turn` draws besides two."""
    counts = {
        len(drawn_series(component, frame.get("fact_summary") or {})) - 2
        for frame in turn
        if (component := (frame.get("payload") or {}).get("component"))
    }
    return {match.start(1) for match in _LEFT_OVER.finditer(text) if int(match[1]) in counts}


def _matches(citation: Citation, facts: Set[float]) -> bool:
    if citation.value * citation.scale in facts:
        return True
    return any(round(fact / citation.scale, citation.decimals) == citation.value for fact in facts)


def _grounded(
    citation: Citation,
    corpus: Set[float],
    *,
    drawn: Set[float] = frozenset(),
    ends: Set[float] = frozenset(),
) -> bool:
    """Exact, or a rounding of a corpus fact at the decimals the narration
    wrote (54.462 grounds "54.5" and "54"; 12.6 grounds "13"; 7,640,000
    grounds "7.6 million"; 7,600,000 grounds "7.60 million" and 7,640,000
    does not). A drawn value grounds only a citation written with at least
    `_DRAWN_MIN_SIGNIFICANT_FIGURES` significant figures, zeros of a whole
    number and trailing decimal zeros included. One of `ends`, a series'
    first or last drawn value at three figures (`_drawn_ends`), grounds the
    citation that writes exactly that."""
    if _matches(citation, corpus):
        return True
    written = citation.value * citation.scale
    if any(math.isclose(written, end, rel_tol=1e-9) for end in ends):
        return True
    return citation.figures >= _DRAWN_MIN_SIGNIFICANT_FIGURES and _matches(citation, drawn)


def _periods(citation: Citation, operands: Set[Operand]) -> list[str]:
    """The periods of the `operands` a number of three figures or more states. A percentage
    states only an amount in per cent."""
    if citation.figures < REPLY_SIGNIFICANT_FIGURES:
        return []
    return [
        operand.period
        for operand in operands
        if (operand.percent or not citation.percent) and _matches(citation, {operand.value})
    ]


def _took_in(text: str, at: int, operands: Set[Operand]) -> bool:
    """Whether the number of `text` at `at` states one of `operands`, the amounts a drawn
    calculation took in, beside its own year, which goes without saying where all are of one
    period."""
    periods = {start: _periods(citation, operands) for start, citation, _ in cited(text)}
    stated = {start: of for start, of in periods.items() if of}
    if at not in stated:
        return False
    undated = len({operand.period for operand in operands}) == 1 and not dated_years(text)
    return undated or beside_its_year(text, at, stated)


@dataclass(frozen=True)
class _Facts:
    """What a reply may state: the numbers of `_grounded`, the changes drawn as fractions
    (`_changes`) and the amounts the drawn calculations took in."""

    corpus: Set[float]
    drawn: Set[float]
    ends: Set[float]
    changes: Set[_Change]
    operands: Set[Operand]


def _grounds(facts: _Facts, citation: Citation, text: str, at: int) -> bool:
    """Whether `facts` hold the number of `text` at `at`. A percentage that writes a drawn
    change must not say it went the other way, and one that writes only the fraction behind a
    change, such as "0.0204%", states nothing."""
    corpus, drawn, ends = facts.corpus, facts.drawn, facts.ends
    if citation.percent:
        stated = {change for change in facts.changes if _states_change(citation, change)}
        if stated:
            return not _wrong_way(text, at, stated)
        fractions = {
            abs(one)
            for change in facts.changes
            for one in (
                change.percent / 100,
                round_significant(change.percent / 100, REPLY_SIGNIFICANT_FIGURES),
            )
        }
        corpus, drawn, ends = corpus - fractions, drawn - fractions, ends - fractions
    return _grounded(citation, corpus, drawn=drawn, ends=ends) or _took_in(text, at, facts.operands)


# The members of a plan card, and of its approval, that a user reads.
_PLAN_TEXT = {
    "plan.proposed": ("title", "steps", "decisions"),
    "plan.approved": ("title", "summary", "steps", "caveats"),
}


def _fact_corpus(frame: dict[str, Any]) -> set[float]:
    """What narration may cite from one frame: the fact summary, step
    results, plan text, and error/elicitation prose. The whole frame is
    excluded: ids, revisions, catalog versions, provenance timestamps,
    and composition counts are structure and must not launder
    an invented number."""
    event = frame.get("event")
    if event in ("component.created", "component.revised"):
        summary = dict(frame.get("fact_summary") or {})
        summary.pop("component_id", None)
        summary.pop("revision", None)
        return _numbers_in_data(summary) | _drawn_periods(frame) | _card_counts(frame)
    if event == "activity.step":
        return _numbers_in_data([frame.get("label"), frame.get("detail")])
    if event in _PLAN_TEXT:
        return _numbers_in_data([frame.get(key) for key in _PLAN_TEXT[event]])
    if event == "error":
        return _numbers_in_data(frame.get("error"))
    if event == "elicitation.request":
        return _numbers_in_data(frame.get("questions"))
    return set()


def _approved_plan(turn: Sequence[dict[str, Any]]) -> set[float]:
    """The numbers of the plans the user approved in `turn`: what the card each approval
    answered says of its steps and of the choices it holds, without the arguments behind a
    step or the options not taken, and what the approval restates of it."""
    found: set[float] = set()
    card: set[float] = set()
    for frame in turn:
        if frame.get("event") == "plan.proposed":
            said = [
                *([step.get("label"), step.get("description")] for step in frame["steps"]),
                *([one["chosen"], one["reason"]] for one in frame.get("decisions") or ()),
            ]
            card = _numbers_in_data([frame.get("title"), said])
        elif frame.get("event") == "plan.approved":
            found |= card | _fact_corpus(frame)
    return found


def check_grounding(
    turns: list[list[dict[str, Any]]],
    *,
    stated: Sequence[Set[float]] = (),
    sources: Sequence[SourceFacts] = (),
) -> list[str]:
    """Numbers in `message.complete` must exist in the turn's own fact
    frames, in an earlier turn's fact summaries (the canvas digest) or in a
    plan approved there, or match a value a component draws. Facts compare by
    magnitude: narration says "an outflow of $223 million" for -223e6. A
    change a component draws as a fraction grounds the percentage it is, said to go
    the way it went (`_changes`), and never the fraction with a per cent sign.

    `stated` adds, turn by turn, the figures the turn's cards gave its reply
    (`stated_values`), and `sources` what was read again for the turn. The
    amounts its drawn calculations took in (`SourceFacts.operands`) ground beside
    their own year, in later turns too (`_took_in`). What its `sources` calls answered,
    and the notes on its cards, ground a number only where the message states
    it of that dataset (`source_facts.quoted`, `source_facts.noted`). The
    numbers of the lines the harness closes a reply with are not held
    (`closing_lines.closing_numbers`)."""
    violations = []
    digest_corpus: set[float] = set()
    digest_drawn: set[float] = set()
    digest_ends: set[float] = set()
    changes: set[_Change] = set()
    operands: set[Operand] = set()
    for number, turn in enumerate(turns, start=1):
        corpus = set(digest_corpus)
        if number <= len(stated):
            corpus |= stated[number - 1]
        drawn = set(digest_drawn)
        ends = set(digest_ends)
        for frame in turn:
            corpus |= _fact_corpus(frame)
            drawn |= _drawn_values(frame)
            ends |= _drawn_ends(frame)
            changes |= _changes(frame)
        if number <= len(sources):
            operands |= sources[number - 1].operands
        for frame in turn:
            if frame.get("event") != "message.complete":
                continue
            text = frame.get("text", "")
            sourced = noted(text, turn) | closing_numbers(text) | _left_over(text, turn)
            if number <= len(sources):
                sourced |= quoted(text, sources[number - 1])
            facts = _Facts(corpus, drawn, ends, changes, operands)
            ungrounded = [
                citation.written
                for start, citation, structural in cited(text)
                if not structural
                and start not in sourced
                and not _grounds(facts, citation, text, start)
            ]
            if ungrounded:
                violations.append(
                    f"turn {number}: message.complete cites number(s) {ungrounded} "
                    "found in no fact frame of this conversation"
                )
        digest_corpus |= _approved_plan(turn)
        for frame in turn:
            if frame.get("event") in ("component.created", "component.revised"):
                digest_corpus |= _fact_corpus(frame)
                digest_drawn |= _drawn_values(frame)
                digest_ends |= _drawn_ends(frame)
    return violations


def check_segment(frames: list[dict[str, Any]], *, label: str = "segment") -> list[str]:
    """One SSE response's frames: it must end on exactly one terminal frame
    (done | error | plan.proposed | elicitation.request) with nothing after
    it. Only a live runner can apply this — a flat transcript has lost its
    segment boundaries."""
    if not frames:
        return [f"{label}: stream carried no frames"]
    violations = []
    events = [frame.get("event") for frame in frames]
    if events[-1] not in TERMINAL_EVENTS:
        violations.append(f"{label}: stream ended on '{events[-1]}', not a terminal frame")
    violations.extend(
        f"{label}: terminal frame {event} at position {index} is followed by more "
        "frames on the same stream"
        for index, event in enumerate(events[:-1])
        if event in TERMINAL_EVENTS
    )
    return violations


def check_transcript(
    frames: list[dict[str, Any]],
    *,
    complete_conversation: bool = False,
    stated: Sequence[Set[float]] = (),
    sources: Sequence[SourceFacts] = (),
) -> list[str]:
    """All checks over one conversation's frames. Empty list = conformant.
    `stated` and `sources` are `check_grounding`'s.

    A validation failure short-circuits: the structural checks assume
    contract-shaped frames, and running them over arbitrary dicts would
    crash."""
    violations = validate_frames(frames)
    if violations:
        return violations
    turns = split_turns(frames)
    for number, turn in enumerate(turns, start=1):
        violations += check_turn(turn, label=f"turn {number}")
    violations += check_conversation(frames, complete_conversation=complete_conversation)
    violations += check_grounding(turns, stated=stated, sources=sources)
    return violations
