"""The choices a translation refers to the user, in one rule for every kind of referral.

A referral leaves the user a choice where it lists what they can pick (`choices`): the graph
nodes a name fits, the datasets that fit a read or were found in place of the one it names,
and the publishers or tables a source's name fits. A referral that lists nothing to pick, such
as `no_data`, `unsupported_ask` or a `requirement_unmeetable` one over a period, leaves
nothing to put to them.

`unasked` is the question about the first choice no ask has put to the user, and `with_picks`
a draft with each choice they have made written on the step it is about, so a pick reaches the
plan whatever the next draft says. The node of a name a sum leaves out is written in lowering
(`harness.agents.planner.draft.model.Readings.nodes`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from harness.agents.planner.call import steps_since_released
from harness.agents.planner.draft.model import (
    READING_FIELDS,
    STEP_DEFAULTS,
    Draft,
    session_steps,
    standing_picks_of,
)
from harness.agents.planner.prompt.refusals import draft_step
from harness.agents.planner.reads.reading_pins import HeldReadings
from harness.cards.plan_card.sentence_tables import referral_reason
from harness.cards.records.chips import named_spec_ids
from harness.pipeline.translation.referral import ReferralKind
from harness.plan.state.standing import FOUND_BY_BLOCK_KEY, READ_ROWS_BLOCK_KEY
from harness.turn.slots.searches import store_search


@dataclass(frozen=True)
class Choice:
    """One choice about the requirement `requirement_id`: the `words` that leave it open, each
    option's label by the id a pick names it under (`options`), and the `question`. `name` is
    the party the words name, where the options are graph nodes, and `restated` the group's
    name an option is stated by. `sources` says that the options are datasets."""

    requirement_id: str
    words: str
    options: Mapping[str, str]
    question: str
    name: str | None = None
    restated: Mapping[str, str] = field(default_factory=dict)
    sources: bool = False


def choices(translation: Mapping[str, Any]) -> list[Choice]:
    """The choices `translation`, a translation's answer, leaves to the user."""
    kind, step = translation.get("kind"), str(translation.get("requirement_id") or "")

    def asking(words: str) -> str:
        why = referral_reason(kind, source_mismatch=translation.get("source_mismatch") is True)
        return f'For "{words}", {why}. Which one do you mean?'

    if kind == ReferralKind.ENTITY_NAME_AMBIGUOUS:
        readings = translation.get("ambiguous_entities") or ()
        return [
            Choice(
                step,
                name,
                {each["pick"]: each["label"] for each in reading["candidates"]},
                f'"{name}" fits several names in the data. Which do you mean?',
                name=name,
                restated={
                    each["pick"]: each["restate_as"]
                    for each in reading["candidates"]
                    if each.get("restate_as")
                },
            )
            for reading in readings
            for name in (str(reading["entity"]["name"]),)
        ]
    if kind == ReferralKind.SOURCE_NAME_AMBIGUOUS:
        return [
            Choice(
                step,
                group["text"],
                {each["ref"]: each["label"] for each in group["candidates"]},
                asking(group["text"]),
            )
            for group in translation.get("ambiguous_sources") or ()
        ]
    # A candidate with no spec_id is described only: no read can name it.
    found = [each for each in translation.get("candidates") or () if each.get("spec_id")]
    if not found:
        return []
    words = str(found[0].get("searched_as") or found[0]["sentence"])
    options = {each["spec_id"]: each["sentence"] or each["spec_id"] for each in found}
    return [Choice(step, words, options, asking(words), sources=True)]


def unasked(state: Mapping[str, Any], translation: Mapping[str, Any]) -> Choice | None:
    """The first choice of `translation` no ask in `state` has put to the user since they last
    took their picks back (`harness.agents.planner.call.steps_since_released`), else `None`."""
    asked = {
        str(candidate.get("spec_id"))
        for step in steps_since_released(session_steps(state))
        if step.kind == "call"
        for candidate in (step.args or {}).get("candidates") or ()
    }
    return next((each for each in choices(translation) if not each.options.keys() <= asked), None)


def choice_question(choice: Choice) -> dict[str, Any]:
    """The arguments of the ask that puts `choice` to the user, as
    `harness.agents.planner.tools.hold_ask` takes them."""
    return {
        "message": choice.question,
        "candidates": [
            {"spec_id": option, "label": label} for option, label in choice.options.items()
        ],
        "options": [],
        "recommended_spec_id": None,
        "rationale": None,
    }


def with_picks(draft: Draft, state: Mapping[str, Any], translation: Mapping[str, Any]) -> Draft:
    """`draft` with each choice of `translation` the user has made in `state` and not taken back
    (`harness.agents.planner.draft.model.standing_picks_of`) stated on the step it is about: a read of
    the dataset picked last, or by the name picked for a source or a party."""
    picked = standing_picks_of(state)
    ids = tuple(step.id for step in draft.steps)
    changes: dict[str, dict[str, Any]] = {}
    for choice in choices(translation):
        pick = next((each for each in reversed(picked) if each in choice.options), None)
        if pick is None:
            continue
        step = next(
            (s for s in draft.steps if s.id == draft_step(choice.requirement_id, ids)), None
        )
        if step is None:
            continue
        change = changes.setdefault(step.id, {"who": step.who})
        if choice.sources:
            change |= {name: STEP_DEFAULTS[name] for name in READING_FIELDS} | {"spec": pick}
        elif choice.name is None:
            change["source"] = choice.options[pick]
        else:
            group = choice.restated.get(pick)
            stated = (
                {"name": choice.options[pick]}
                if group is None
                else {
                    "name": group,
                    "members": True,
                }
            )
            change["who"] = tuple(
                party.model_copy(update=stated) if party.name == choice.name else party
                for party in change["who"]
            )
    return draft.model_copy(
        update={
            "steps": tuple(step.model_copy(update=changes.get(step.id, {})) for step in draft.steps)
        }
    )


def hold_sources(
    state: dict[str, Any], choice: Choice, blocks: Mapping[str, Mapping[str, Any]]
) -> None:
    """Store the datasets `choice` offers, whose spec `blocks` translation's search found, as a
    reading of the turn that offers them, so that the one the user picks is a reading the next
    draft can name (`harness.agents.planner.draft.model.Readings`). Those a reading already
    names are left as they are."""
    if not choice.sources:
        return
    named = {
        spec
        for reading in HeldReadings.from_state(state).readings
        for spec in named_spec_ids(reading)
    }
    held = {
        each: {
            k: v
            for k, v in blocks[each].items()
            if k not in (FOUND_BY_BLOCK_KEY, READ_ROWS_BLOCK_KEY)
        }
        for each in choice.options
        if each in blocks and each not in named
    }
    if not held:
        return
    part = {
        "status": "candidates",
        "spec_id": None,
        "variable": choice.words,
        "warnings": [],
        "candidates": [{"spec_id": each, "label": choice.options[each]} for each in held],
        "candidate_blocks": held,
    }
    store_search(state, {"part_digests": [part]})
