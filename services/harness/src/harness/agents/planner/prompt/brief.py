"""The minimal planner's brief: the first message of each run, from the entry's state.

Sections, each opened by a one-line header:

- the question, as the orchestrator's brief states it;
- the asks, numbered as `plan` names them, each with the sides it lists (`by`) or
  totals (`over`) and whether it is one figure across years, and after them the parts of the
  question left out, numbered on (`harness.agents.planner.draft.left_asks`);
- the readings: one line each, by spec id, with what it holds, the base years on offer
  where it is served in constant prices and the conversation holds them, its open sides in
  the words a `by` or `over` takes (`sector` too where the reading can be broken
  down by sector), its years, why it has no figures if Search left them out, and its
  other warning codes; a part with no spec of its own lists its candidates with
  their warnings, and the user picks among them through `ask_user`. A dataset the run
  refused is named as refused and is no such candidate (`_reading_line`). This turn's
  readings and those naming a spec live state references are listed whole, and
  earlier turns' fill the room left up to `MAX_READINGS`, newest first, the oldest
  counted as held back (`listed_readings`);
- the skills the listed readings name: id and description, cut at `SKILL_DESCRIPTION_CHARS`,
  at most `MAX_SKILLS`, the rest counted;
- on an amendment, the prior program as the `plan` tool takes it
  (`harness.agents.planner.draft.model.wire_form`) and the user's change, or,
  for a prior plan the draft vocabulary cannot state, the plan card's step lines
  under "Rebuild this plan with the change"; on a resume, the question asked and the
  user's answer; on a repair, the problems to fix.

The user's own words, the question, the change and a typed answer, are each cut at
`harness.plan.model.text.MAX_QUESTION_CHARS` (`cut_user_text`), so no message of any length
reaches the planner whole.

No skill page is rendered: a page sits in the run's history on the call that loaded it.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from common.mcp.echoed_text import quoted_value

from harness.agents.planner.draft.left_asks import EntryAsks
from harness.agents.planner.draft.model import Draft, Reading, Readings, wire_form
from harness.agents.planner.reads.reading_pins import HeldReadings
from harness.agents.planner.submit.chain import refused_in_force
from harness.cards.records.chips import named_spec_ids
from harness.cards.records.search import newest_per_spec_id
from harness.cards.records.text import CandidateReading, SearchReading, WindowReading
from harness.plan.model.text import MAX_QUESTION_CHARS, cut_user_text
from harness.turn.slots.keys import ORCHESTRATOR_BRIEF_SLOT

# The longest a skill's description runs in the brief, as the search digest cuts it.
SKILL_DESCRIPTION_CHARS = 160
# The most skills the brief lists; the rest are counted.
MAX_SKILLS = 6
# The most readings the brief lists, unless this turn's alone hold more; the oldest
# earlier ones past it are counted.
MAX_READINGS = 20
# What opens the asks left out.
_LEFT_OUT = "Left out of the plan. Add a number to a step's ask only where the step answers it:"


@dataclass(frozen=True)
class Brief:
    """A rendered brief, the skill ids it lists, and how many more the readings name."""

    text: str
    skills_offered: tuple[str, ...]
    skills_held_back: int


def render_brief(
    state: dict[str, Any],
    *,
    skill_descriptions: Mapping[str, str],
    prior_program: Draft | None = None,
    prior_lines: Sequence[str] = (),
    change: str | None = None,
    problems: Sequence[Mapping[str, Any]] = (),
    answered: tuple[str, str] | None = None,
    referenced: Collection[str] = (),
    held: HeldReadings | None = None,
) -> Brief:
    """The brief over `state`, a planner entry's session state.

    `skill_descriptions` gives each skill's description by id; a skill it lacks is
    listed by id alone. `prior_program` and `change` render on an amendment, or
    `prior_lines`, the prior plan's card steps in words, where it has no program;
    `problems` render on a repair entry. `answered` is a question an earlier run asked the
    user and the user's answer. A reading whose spec block lets it break down by
    sector (`harness.agents.planner.draft.model.Reading.sector`) lists `sector` among its open
    sides. `referenced` are the spec ids live state references
    (`harness.agents.planner.run._referenced_spec_ids`), whose readings are listed whatever
    their age (`listed_readings`). `held` are the readings `state` holds as the
    entry's preparation took them (`harness.agents.planner.reads.reading_pins.HeldReadings`), read
    from `state` when not given; the list and lowering's readings both read them.
    """
    held = held if held is not None else HeldReadings.from_state(state)
    readings, cut = listed_readings(state, referenced=referenced, held=held)
    lowered = Readings.from_state(state, held=held)
    question = cut_user_text(str(ORCHESTRATOR_BRIEF_SLOT.read(state) or ""), MAX_QUESTION_CHARS)
    sections = [f"Question: {question}"]
    entry_asks = EntryAsks.of(state)
    if asks := _asks(entry_asks):
        sections.append(asks)
    if left := _left_out(entry_asks):
        sections.append(left)
    refused = refused_in_force(state, held.readings)
    sections.append(_readings(readings, lowered.readings, len(cut), refused))
    skills, offered, held_back = _skills(readings, skill_descriptions)
    if skills:
        sections.append(skills)
    if prior_program is not None:
        program = wire_form(prior_program)
        sections.append(f"Program to change:\n{json.dumps(program, separators=(',', ':'))}")
    elif prior_lines:
        listed = "\n".join(f"- {line}" for line in prior_lines)
        sections.append(f"Rebuild this plan with the change:\n{listed}")
    if change:
        sections.append(f"The user's change: {cut_user_text(change, MAX_QUESTION_CHARS)}")
    if answered is not None:
        said = cut_user_text(answered[1], MAX_QUESTION_CHARS)
        asked = quoted_value(answered[0], cap=False)
        sections.append(f"You asked: {asked}\nThe user answered: {said}")
    if problems:
        listed = "\n".join(json.dumps(dict(p), separators=(",", ":")) for p in problems)
        sections.append(f"Problems to fix:\n{listed}")
    return Brief(text="\n\n".join(sections), skills_offered=offered, skills_held_back=held_back)


def listed_readings(
    state: dict[str, Any],
    *,
    referenced: Collection[str] = (),
    held: HeldReadings | None = None,
) -> tuple[list[SearchReading], list[SearchReading]]:
    """The readings the brief lists and the earlier ones it holds back, each oldest
    first. Of the conversation's readings, newest per spec id (`newest_per_spec_id`),
    this turn's and those naming a spec id in `referenced`, as their own or as a
    candidate (`harness.cards.records.chips.named_spec_ids`), are all listed, and earlier turns'
    fill the room left up to `MAX_READINGS`, newest first. The cut is the brief's
    alone: pin sources (`harness.agents.planner.run._pin_sources`) and lowering read every
    reading in the conversation, so a pin of a reading held back admits. `held` are
    the readings `state` holds (`harness.agents.planner.reads.reading_pins.HeldReadings`), read from
    `state` when not given."""
    held = held if held is not None else HeldReadings.from_state(state)
    readings = newest_per_spec_id(held.readings)
    always = {id(reading) for reading in held.own} | {
        id(reading)
        for reading in readings
        if any(spec_id in referenced for spec_id in named_spec_ids(reading))
    }
    older = [reading for reading in readings if id(reading) not in always]
    room = max(MAX_READINGS - (len(readings) - len(older)), 0)
    kept = always | {id(reading) for reading in older[max(len(older) - room, 0) :]}
    return (
        [reading for reading in readings if id(reading) in kept],
        [reading for reading in readings if id(reading) not in kept],
    )


def _asks(entry: EntryAsks) -> str:
    if not entry.asks:
        return ""
    breakdowns = {breakdown.ask: breakdown for breakdown in entry.breakdowns}
    across = set(entry.across_years)
    lines = ["Asks:"]
    for number, text in enumerate(entry.asks):
        marks: list[str] = []
        if (breakdown := breakdowns.get(number)) is not None:
            if breakdown.by:
                marks.append(f"by {', '.join(breakdown.by)}")
            if breakdown.over:
                marks.append(f"over {', '.join(breakdown.over)}")
        if number in across:
            marks.append("across years")
        lines.append(f"{number}. {text}" + "".join(f" [{mark}]" for mark in marks))
    return "\n".join(lines)


def _left_out(entry: EntryAsks) -> str:
    listed = [f"{number}. {each['ask']}" for number, each in entry.listed().items()]
    return "\n".join([_LEFT_OUT, *listed]) if listed else ""


def _readings(
    readings: Sequence[SearchReading],
    lowered: Mapping[str, Reading],
    cut: int,
    refused: Collection[str],
) -> str:
    lines = [
        _reading_line(reading, lowered.get(reading.spec_id or ""), refused) for reading in readings
    ]
    total = len(lines) + cut
    header = f"Readings ({total}):" if total else "Readings: none."
    if cut:
        lines.insert(0, f"{cut} older readings, held back")
    return "\n".join([header, *lines])


# What the brief says of a dataset the run refused and no later search lifted.
_RUN_REFUSED = "refused by the run, not to be read again"


def _reading_line(reading: SearchReading, lowered: Reading | None, refused: Collection[str]) -> str:
    """One reading. A dataset in `refused`, which admission refuses a read of
    (`harness.agents.planner.submit.chain.refused_in_force`), is named as refused, and is no
    candidate to put to the user."""
    if reading.spec_id is None:
        if reading.candidates:
            left = [c for c in reading.candidates if c.spec_id not in refused]
            if not left:
                return f"{quoted_value(str(reading.text), cap=False)}: {_RUN_REFUSED}"
            offered = "; ".join(
                " | ".join([f"{c.spec_id} ({c.label})", *_warnings(c)]) for c in left
            )
            return (
                f"{quoted_value(str(reading.text), cap=False)}: candidates {offered}, "
                "for ask_user options"
            )
        why = f": {reading.refusal_code}" if reading.refusal_code else ""
        return f"{quoted_value(str(reading.text), cap=False)}: {reading.status}{why}"
    fields = [f"{reading.spec_id}: {reading.sentence or reading.text or ''}"]
    if reading.spec_id in refused:
        return " | ".join([*fields, _RUN_REFUSED])
    if lowered is not None and lowered.base_years is not None:
        fields.append(lowered.base_years)
    sides = list(lowered.across) if lowered is not None else []
    if lowered is not None and lowered.sector:
        sides.append("sector")
    if sides:
        fields.append(f"open {', '.join(sides)}")
    if reading.window is not None:
        fields.append(_years(reading.window, lowered))
    return " | ".join([*fields, *_warnings(reading)])


def _years(window: WindowReading, lowered: Reading | None) -> str:
    """The years a reading holds, `latest` standing for an end that moves with the data."""
    if lowered is not None and lowered.latest_year:
        return f"latest year, now {window.end}"
    end = "latest" if lowered is not None and lowered.open_end else str(window.end)
    return f"years {window.start}-{end}"


# What the planner reads of a dataset whose figures Search left out (`WITHHELD_CODES`).
_WITHHELD = {
    "observations_withdrawn": "no figures to show, the data was withdrawn",
    "withdrawal_check_failed": "no figures to show now, the check for withdrawn data failed",
}


def _warnings(entry: SearchReading | CandidateReading) -> list[str]:
    """The fields stating the warnings of a reading or a candidate, if it has any: why it has
    no figures, in words, then the codes of the rest."""
    codes = [warning.code for warning in entry.warnings]
    fields = [words for code, words in _WITHHELD.items() if code in codes]
    rest = ", ".join(code for code in codes if code not in _WITHHELD)
    return [*fields, f"warnings {rest}"] if rest else fields


def _skills(
    readings: Sequence[SearchReading],
    descriptions: Mapping[str, str],
) -> tuple[str, tuple[str, ...], int]:
    """The skills section, the ids it lists and how many it holds back. Skills a
    reading with a spec of its own names come first, in reading order."""
    settled = [reading for reading in readings if reading.spec_id is not None]
    others = [reading for reading in readings if reading.spec_id is None]
    named = list(dict.fromkeys(s for reading in [*settled, *others] for s in reading.skills))
    if not named:
        return "", (), 0
    offered = tuple(named[:MAX_SKILLS])
    lines = [f"Skills ({len(named)}):"]
    for skill_id in offered:
        description = _cut(" ".join(str(descriptions.get(skill_id) or "").split()))
        line = f"- {skill_id}: {description}" if description else f"- {skill_id}"
        lines.append(line)
    held_back = len(named) - len(offered)
    if held_back:
        lines.append(f"and {held_back} more the other readings name")
    return "\n".join(lines), offered, held_back


def _cut(description: str) -> str:
    if len(description) <= SKILL_DESCRIPTION_CHARS:
        return description
    return description[: SKILL_DESCRIPTION_CHARS - 1].rstrip() + "…"


__all__ = [
    "MAX_READINGS",
    "MAX_SKILLS",
    "SKILL_DESCRIPTION_CHARS",
    "Brief",
    "listed_readings",
    "render_brief",
]
