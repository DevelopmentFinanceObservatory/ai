"""The first sentence of a description, for a listing or a catalogue line that keeps
one sentence of a longer text."""

from __future__ import annotations

import re

# Abbreviations whose full stop ends no sentence: cutting at "e.g." drops the very
# example that shows an argument's shape.
ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "cf.", "viz.", "approx.", "incl.")
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
_CLAUSE_END = re.compile(r"[.!?;](?=\s|$)")
_INITIALISM = re.compile(r"(?:\b[A-Za-z]\.){2,}$")


def first_sentence(text: str, *, cap: int | None = None, clause: bool = False) -> str:
    """The first sentence of `text`, whitespace collapsed.

    A sentence ends at `.`, `!` or `?` before a space or the end. A full stop after an
    abbreviation ("e.g.", "etc.") or inside an initialism ("U.S.", "U.K.") ends no
    sentence. A `;` joins two clauses of one sentence, unless `clause` asks for the
    first clause alone, as a listing that keeps one short line per description does.
    With `cap`, a sentence past `cap` words keeps the first `cap`, followed by ` ...`."""
    flat = " ".join(text.split())
    sentence = flat
    for match in (_CLAUSE_END if clause else _SENTENCE_END).finditer(flat):
        if match.group() == "." and _ends_in_abbreviation(flat[: match.end()]):
            continue
        sentence = flat[: match.end()]
        break
    words = sentence.split()
    if cap is None or len(words) <= cap:
        return sentence
    return " ".join(words[:cap]) + " ..."


def _ends_in_abbreviation(prefix: str) -> bool:
    word = prefix.rsplit(" ", 1)[-1].lower().lstrip("(\"'`")
    return word.endswith(ABBREVIATIONS) or bool(_INITIALISM.search(word))
