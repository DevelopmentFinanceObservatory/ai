"""The minimal planner's brief: the first message of each run, from the entry's state.

Sections, each opened by a one-line header:

- the question, as the orchestrator's brief states it;
- the asks, numbered as `plan` names them, each with the sides it lists (`by`) or
  totals (`over`) and whether it is one figure across years;
- the readings: one line each, by spec id, with what it holds, its open sides in
  the words a `by` or `over` takes (`sector` too where the reading can be broken
  down by sector), its years and its warning codes; a part with no spec of its own
  lists its candidates, which the user picks among through `ask_user`;
- the skills the readings name: id and description, cut at `SKILL_DESCRIPTION_CHARS`,
  at most `MAX_SKILLS`, the rest counted;
- on an amendment, the prior program as its own steps and the user's change, or,
  for a prior plan the draft vocabulary cannot state, the plan card's step lines
  under "Rebuild this plan with the change"; on a resume, the question asked and the
  user's answer; on a repair, the problems to fix.

No skill page is rendered: a page sits in the run's history on the call that loaded it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from harness.graph.state import ORCHESTRATOR_BRIEF_KEY, conversation_readings
from harness.turn_records import SearchReading, newest_per_spec_id

from planner.draft import Draft, Reading, Readings
from planner.plan import load_ask_breakdowns, load_asks, load_asks_across_years

# The longest a skill's description runs in the brief, as the search digest cuts it.
SKILL_DESCRIPTION_CHARS = 160
# The most skills the brief lists; the rest are counted.
MAX_SKILLS = 6
# The most readings the brief lists; the rest are counted.
MAX_READINGS = 20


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
) -> Brief:
    """The brief over `state`, a planner entry's session state.

    `skill_descriptions` gives each skill's description by id; a skill it lacks is
    listed by id alone. `prior_program` and `change` render on an amendment, or
    `prior_lines`, the prior plan's card steps in words, where it has no program;
    `problems` render on a repair entry. `answered` is a question an earlier run asked the
    user and the user's answer. A reading whose spec block lets it break down by
    sector (`planner.draft.Reading.sector`) lists `sector` among its open sides.
    """
    readings = newest_per_spec_id(
        [SearchReading.model_validate(raw) for raw in conversation_readings(state)]
    )
    lowered = Readings.from_state(state)
    sections = [f"Question: {state.get(ORCHESTRATOR_BRIEF_KEY) or ''}"]
    if asks := _asks(state):
        sections.append(asks)
    sections.append(_readings(readings, lowered.readings))
    skills, offered, held_back = _skills(readings, skill_descriptions)
    if skills:
        sections.append(skills)
    if prior_program is not None:
        program = prior_program.model_dump(mode="json", by_alias=True, exclude_defaults=True)
        sections.append(f"Program to change:\n{json.dumps(program, separators=(',', ':'))}")
    elif prior_lines:
        listed = "\n".join(f"- {line}" for line in prior_lines)
        sections.append(f"Rebuild this plan with the change:\n{listed}")
    if change:
        sections.append(f"The user's change: {change}")
    if answered is not None:
        sections.append(f'You asked: "{answered[0]}"\nThe user answered: {answered[1]}')
    if problems:
        listed = "\n".join(json.dumps(dict(p), separators=(",", ":")) for p in problems)
        sections.append(f"Problems to fix:\n{listed}")
    return Brief(text="\n\n".join(sections), skills_offered=offered, skills_held_back=held_back)


def _asks(state: dict[str, Any]) -> str:
    asks = load_asks(state)
    if not asks:
        return ""
    breakdowns = {breakdown.ask: breakdown for breakdown in load_ask_breakdowns(state)}
    across = set(load_asks_across_years(state))
    lines = ["Asks:"]
    for number, text in enumerate(asks):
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


def _readings(readings: Sequence[SearchReading], lowered: Mapping[str, Reading]) -> str:
    lines = [_reading_line(reading, lowered.get(reading.spec_id or "")) for reading in readings]
    shown = lines[:MAX_READINGS]
    header = f"Readings ({len(lines)}):" if lines else "Readings: none."
    if len(lines) > len(shown):
        shown.append(f"and {len(lines) - len(shown)} more readings, held back")
    return "\n".join([header, *shown])


def _reading_line(reading: SearchReading, lowered: Reading | None) -> str:
    if reading.spec_id is None:
        if reading.candidates:
            offered = "; ".join(f"{c.spec_id} ({c.label})" for c in reading.candidates)
            return f'"{reading.text}": candidates {offered}, for ask_user options'
        refused = f": {reading.refusal_code}" if reading.refusal_code else ""
        return f'"{reading.text}": {reading.status}{refused}'
    fields = [f"{reading.spec_id}: {reading.sentence or reading.text or ''}"]
    sides = list(lowered.across) if lowered is not None else []
    if lowered is not None and lowered.sector:
        sides.append("sector")
    if sides:
        fields.append(f"open {', '.join(sides)}")
    if reading.window is not None:
        end = "latest" if lowered is not None and lowered.open_end else str(reading.window.end)
        fields.append(f"years {reading.window.start}-{end}")
    if reading.warnings:
        fields.append(f"warnings {', '.join(warning.code for warning in reading.warnings)}")
    return " | ".join(fields)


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


__all__ = ["MAX_READINGS", "MAX_SKILLS", "SKILL_DESCRIPTION_CHARS", "Brief", "render_brief"]
