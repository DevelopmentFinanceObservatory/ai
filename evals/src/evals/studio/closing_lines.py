"""The numbers of the lines the harness itself closes a reply with, checked by position.

Below the agent's words a reply ends on up to two lines of the harness's own
(`harness.studio.translate.closing`): how the figures were counted
(`harness.cards.records.chips.basis_line`), which names CRS sectors by code, and the
partial or projected years of the turn's cards (`common.reading.held_note`), which names
years no card draws. A code is an identifier and no figure. A year is held to the
sentence the turn's cards give.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from itertools import chain
from typing import Any

from common.reading.held_note import held_period_notes
from common.reading.periods import period_year
from harness.cards.records.text import BASIS_LEAD

# The basis line, which only the line on partial and projected years follows.
_BASIS_LINE = re.compile(rf"(?:\A|\n\n)({re.escape(BASIS_LEAD)}[^\n]*\.)(?=(?:\n\n[^\n]*)?\Z)")
# The sector codes a clause is counted on: "(CRS 110)", "(CRS 120 + 130)".
_SECTOR_CODES = re.compile(r"\(CRS \d+(?: \+ \d+)*\)")


def closing_numbers(message: str, turn: Iterable[Mapping[str, Any]]) -> set[int]:
    """The positions in `message`, the reply of `turn`, of the sector codes its basis line
    names in brackets, and of every number in a sentence that states a partial or
    projected run of the turn's cards word for word."""
    spans = []
    if basis := _BASIS_LINE.search(message):
        spans += [codes.span() for codes in _SECTOR_CODES.finditer(message, *basis.span(1))]
    for note in _held_notes(turn):
        spans += [said.span() for said in re.finditer(re.escape(note), message)]
    numbers = re.compile(r"\d+")
    return {
        digits.start() for start, end in spans for digits in numbers.finditer(message, start, end)
    }


def _held_notes(turn: Iterable[Mapping[str, Any]]) -> set[str]:
    """The sentences that state the runs of the turn's cards, of each card and of all
    together, since the harness merges the runs several cards draw."""
    cards = [
        _held_runs((frame.get("provenance") or {}).get("freshness") or {})
        for frame in turn
        if frame.get("event") in ("component.created", "component.revised")
    ]
    return {note for runs in (*cards, [*chain(*cards)]) for note in held_period_notes(runs)}


def _held_runs(freshness: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A card's runs, a drawn projected one from its own first year. The card cuts it to
    the years it draws, and states the latest reported year beside it (`data_through`)."""
    reported = period_year(freshness.get("data_through"))
    runs = []
    for held in freshness.get("held") or ():
        run = {**held, "source": held.get("source_name")}
        first = period_year(held.get("start"))
        if held.get("served") and held.get("status") == "projected" and reported and first:
            run["start"] = str(min(first, reported + 1))
        runs.append(run)
    return runs
