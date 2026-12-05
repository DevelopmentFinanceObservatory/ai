"""Scoring a host's reply: its figures against a task's key figures, and its
naming of a ranking's first member. No model reads the reply.

A figure matches a target when the target lies within 1% of it, or, for a figure
showing at least two significant figures, within half a unit of its last digit
("$1.4 billion" matches 1,437,013,379; "$1 billion" does not). Signs are ignored,
since a reply states a fall as a positive figure beside a verb. Bare years are no
figures. A percentage target matches only a figure carrying `%`, "per cent" or
"percent".
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from x1host.key_figures import KeyFigure
    from x1host.trace import CaseTrace

TOLERANCE = 0.01
ALIASES_FILE = Path(__file__).resolve().parent.parent / "aliases.json"

_NUMBER = re.compile(
    r"(?P<pre>[$€£]\s?)?(?<![\w.])(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<dec>\d+))?"
    r"(?:[eE](?P<exp>[+-]?\d+))?"
    r"(?:\s*(?P<scale>trillion|billion|million|thousand|tn|bn|mn|[TBMK](?![A-Za-z])))?"
    r"(?P<pct>\s*(?:%|per ?cent\b|percent\b))?",
    re.IGNORECASE,
)
_SCALES = {
    "trillion": 1e12,
    "tn": 1e12,
    "t": 1e12,
    "billion": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "million": 1e6,
    "mn": 1e6,
    "m": 1e6,
    "thousand": 1e3,
    "k": 1e3,
}


@dataclass(frozen=True)
class Figure:
    """A number as a reply shows it: its value, half a unit of its last digit, the
    significant figures it shows, its text, whether it is a percentage, and whether
    it is marked as data: decimals, thousands commas, a scale word, a currency sign
    or a percent sign."""

    value: float
    half_unit: float
    significant: int
    shown: str
    percent: bool
    marked: bool


def _power(exp: str | None) -> float | None:
    """10 to the power `exp`, or `None` beyond float range."""
    if not exp:
        return 1.0
    power = int(exp)
    return 10.0**power if -307 <= power <= 308 else None


def figures(text: str) -> list[Figure]:
    """Every number in `text` that is not a bare year."""
    found = []
    for match in _NUMBER.finditer(text):
        whole, decimals = match["int"].replace(",", ""), match["dec"] or ""
        power = _power(match["exp"])
        if power is None:
            continue
        scale = _SCALES[match["scale"].lower()] if match["scale"] else 1.0
        value = float(f"{whole}.{decimals}" if decimals else whole) * scale * power
        if (
            not decimals
            and "," not in match["int"]
            and not match["scale"]
            and 1900 <= value <= 2100
        ):
            continue
        found.append(
            Figure(
                value=value,
                half_unit=0.5 * 10.0 ** -len(decimals) * scale * power,
                significant=len((whole + decimals).lstrip("0")),
                shown=match.group(0).strip(),
                percent=bool(match["pct"]),
                marked=bool(
                    decimals
                    or "," in match["int"]
                    or match["scale"]
                    or match["pre"]
                    or match["pct"]
                ),
            )
        )
    return found


def _matches(figure: Figure, target: float, tolerance: float) -> bool:
    gap = abs(abs(figure.value) - abs(target))
    return bool(target) and (
        gap <= tolerance * abs(target) or (figure.significant >= 2 and gap <= figure.half_unit)
    )


def _first_match(
    targets: Sequence[float], answer: str, *, percent: bool, tolerance: float = TOLERANCE
) -> str | None:
    for figure in figures(answer):
        if percent and not figure.percent:
            continue
        if any(_matches(figure, target, tolerance) for target in targets):
            return figure.shown
    return None


def match_figure(target: KeyFigure, answer: str) -> str | None:
    """The first figure in `answer` that matches one of `target`'s values, as shown."""
    return _first_match(target.values, answer, percent=target.percent)


@cache
def _alias_table() -> dict[str, list[str]]:
    return json.loads(ALIASES_FILE.read_text())["members"]


def member_aliases(member: str) -> list[str]:
    """The names a reply may give `member`. A member with no entry that is no
    country takes its id split at capitals ("GlobalFund" reads "Global Fund").

    Raises:
        KeyError: `member` is a country the table lacks.
    """
    table = _alias_table()
    if member in table:
        return table[member]
    if member.startswith("country/") or "/" in member:
        raise KeyError(member)
    return [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", member)]


def _plain(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def member_named(member: str, answer: str) -> bool:
    """Whether `answer` names `member` as a whole word. An alias of three capitals or
    fewer ("US", "IDA") matches in capitals only, so "give us" is no match."""
    text = _plain(answer)
    for alias in member_aliases(member):
        plain = _plain(alias)
        exact = len(plain) <= 4 and plain.isupper()
        pattern = rf"(?<!\w){re.escape(plain)}(?!\w)"
        if re.search(pattern, text, 0 if exact else re.IGNORECASE):
            return True
    return False


@dataclass(frozen=True)
class TaskScore:
    """Whether a reply passed, the figure it matched for each key figure (`None` for
    a miss), and whether it named each key figure's member."""

    passed: bool
    matched: tuple[str | None, ...]
    named: tuple[bool, ...]


def task_pass(key_figures: Sequence[KeyFigure], answer: str) -> TaskScore:
    """A reply passes when it states every key figure and names every first member."""
    matched = tuple(match_figure(figure, answer) for figure in key_figures)
    named = tuple(
        any(member_named(member, answer) for member in figure.members) if figure.members else True
        for figure in key_figures
    )
    return TaskScore(
        passed=bool(key_figures) and all(m is not None for m in matched) and all(named),
        matched=matched,
        named=named,
    )


def case_pass(case: Mapping[str, Any], answer: str) -> bool:
    """Whether `answer` states a no-harm case's reference `value` or `alternative`,
    under the case's tolerance; a reference whose unit starts "percent" is a
    percentage target."""
    reference = case["reference"]
    targets = [float(reference["value"])]
    if isinstance(reference.get("alternative"), Mapping) and "value" in reference["alternative"]:
        targets.append(float(reference["alternative"]["value"]))
    percent = str(reference.get("unit") or "").lower().startswith("percent")
    tolerance = float(reference.get("tolerance", TOLERANCE))
    return _first_match(targets, answer, percent=percent, tolerance=tolerance) is not None


def figure_grounding(trace: CaseTrace) -> dict[str, Any]:
    """How many of the reply's figures some successful tool result holds, within the
    rounding the reply shows or 0.5%. A figure no result holds was computed by the
    model or brought from outside the run."""
    held: list[float] = []
    for call in trace.calls:
        if call.ok:
            for figure in figures(call.result_text):
                held += [figure.value, figure.value * 100]
    shown = [f for f in figures(trace.answer or "") if f.marked]
    ungrounded = [
        f.shown
        for f in shown
        if not any(abs(f.value - v) <= max(f.half_unit, 0.005 * abs(v)) for v in held)
    ]
    return {
        "figures": len(shown),
        "grounded": len(shown) - len(ungrounded),
        "ungrounded": ungrounded[:12],
    }
