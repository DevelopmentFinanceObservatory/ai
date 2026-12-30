"""The numbers of the lines the harness itself closes a reply with.

Below the agent's words a reply ends on up to two paragraphs that the harness writes in
code (`harness.studio.translate.closing`): how the figures were counted
(`harness.cards.records.chips.basis_line`), then the partial and projected years of the
turn's cards (`harness.cards.records.text.held_back_line`), in the sentences of
`common.reading.held_note`. Their numbers are no claims of the assistant's, so they are
known by place and wording alone. The accepted gap is an assistant that ends its own reply
on a paragraph worded as one of these, whose numbers then go unchecked.
"""

from __future__ import annotations

import re

from common.reading.held_note import NO_PROJECTIONS_NOTE
from harness.cards.records.text import BASIS_LEAD

_YEARS = r"\d{4}(?: to \d{4})?"
# A source's name, within one sentence, whose digits are single and follow a letter or
# a hyphen in a word: "OECD DAC2A", "COVID-9".
_SOURCE = r"(?:(?:(?<=[A-Za-z])|(?<=[A-Za-z]-))\d(?!\d)|(?![.!?]\s)[^\n\d])+?"
_SHARE = r"(?:less than )?\d+(?:\.\d+)?% of \d{4}'s (?:value|series) so far"
# What `held_note.served_note` and `held_note.held_back_note` write, each for a projected
# and a partial run.
_HELD_NOTES = "|".join(
    (
        rf"Figures for {_YEARS} are {_SOURCE} projections\. The latest reported year is \d{{4}}\.",
        rf"{_YEARS} (?:is|are) partly reported(?:: {_SHARE})?\."
        r" The newest complete year is \d{4}\.",
        rf"{_SOURCE} also publishes projections for {_YEARS}, which these figures leave out\.",
        rf"{_YEARS} (?:is|are) partly reported(?: \({_SHARE}\))? and (?:is|are) left out of"
        r" these figures, which end in \d{4}\.",
        re.escape(NO_PROJECTIONS_NOTE),
    )
)
_HELD_LINE = rf"(?:{_HELD_NOTES})(?: (?:{_HELD_NOTES}))*"
_BASIS_LINE = rf"{re.escape(BASIS_LEAD)}[^\n]*\."
_CLOSING = re.compile(rf"(?:\A|\n\n)(?:{_BASIS_LINE}(?:\n\n{_HELD_LINE})?|{_HELD_LINE})\Z")


def closing_numbers(message: str) -> set[int]:
    """The positions of every number in the lines the harness closes `message` with."""
    closing = _CLOSING.search(message)
    if closing is None:
        return set()
    return {digits.start() for digits in re.compile(r"\d+").finditer(message, closing.start())}
