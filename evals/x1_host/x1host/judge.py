"""Scoring a host's reply with Jev, TypeSafe's System One model: code finds each
number that could state a key figure, and Jev judges whether the reply gives it for
the figure's period and member.

Each number `scoring._read` finds is taken under `scoring.readings` (as itself, a
percentage as a fraction, a bare fraction as a percentage; a change in points as
nothing) and, where it shows no scale word or percent sign, also at a thousand, a
million, a billion and a trillion times. One whose
reading lies within `scoring._matches` of a key value is a candidate for that
figure: its line, the line with the number marked «», its reading, and the value it
meets. Jev answers one Noul per candidate (the question in `judge_prompt.json`):
does the reply give this number for the value's period, and for the figure's member
where it ranks one? A figure passes when any candidate's noul exceeds `PASS_AT`; a
figure with no candidate fails without a call. Groups combine as in
`scoring.key_pass`: the reply passes on any group whose figures all pass.

The judge shares only the reading of numbers with the rule scorer (`_read`,
`readings`, `_matches` and the alias table); where a number sits, and whom it is
for, is Jev's call alone. So the two scorers disagree only on placement, and a
number the parser misses fails both (`JudgeScore.no_candidate`).

The request carries the task's question, the reply, key values and member names.
The key is `DFO_JEV_API_KEY` (`common.next_moves.jev_settings`). A missing key, a
transport error, a timeout or a refusal after `ATTEMPTS` raises
`JudgeUnavailableError`; an answer off the schema raises `JudgeAnswerError`. A key
figure value with no unit raises `JudgeKeyError`: the judge names each value's unit and
does not guess one. No verdict falls back to the rule.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Any

import httpx2
from common.next_moves import JEV_URL, jev_settings

from x1host import scoring
from x1host.key_figures import Key, KeyFigure

# The judge's own pin; production's next-line pin (`next_moves.JEV_MODEL`) moves alone.
JUDGE_MODEL = "jev-1.14.0"
PASS_AT = 0.5
PROMPT_FILE = Path(__file__).resolve().parent.parent / "judge_prompt.json"
# Read once at import, so a verdict's recorded identity is the code that scored it.
_PROMPT_BYTES = PROMPT_FILE.read_bytes()
PROMPT_SHA256 = hashlib.sha256(_PROMPT_BYTES).hexdigest()
_RULE_SHA256 = hashlib.sha256(
    Path(scoring.__file__).read_bytes() + scoring.ALIASES_FILE.read_bytes()
).hexdigest()
_JUDGE_SHA256 = hashlib.sha256(
    Path(__file__).read_bytes()
    + Path(scoring.__file__).read_bytes()
    + scoring.ALIASES_FILE.read_bytes()
).hexdigest()
scoring._alias_table()
QUOTE_CHARS = 400
ATTEMPTS = 3
TIMEOUT_S = 30.0
RETRY_STATUSES = frozenset({429, 529})
_MULTIPLIERS = (1.0, 1e3, 1e6, 1e9, 1e12)
_USER_AGENT = "dfo-ai-x1-judge"
_sleep = asyncio.sleep


class JudgeUnavailableError(RuntimeError):
    """Jev gave no answer: no key, a transport error, a timeout, or a refusal."""


class JudgeKeyError(ValueError):
    """A key figure the judge cannot ask about: one holding a value with no unit."""


class JudgeAnswerError(ValueError):
    """Jev answered off the schema: a question missing, another type, or a value
    outside [0, 1]."""


@cache
def _prompt() -> dict[str, Any]:
    return json.loads(_PROMPT_BYTES)


def identity(key_figures_sha256: str | None) -> dict[str, Any]:
    """What a judge verdict depends on beyond the reply: the key figures file
    (`key_figures.file_sha256`, None where no key is read), the prompt, the model,
    the threshold, and the code that reads numbers and aliases, as imported."""
    return {
        "name": "judge",
        "key_figures_sha256": key_figures_sha256,
        "prompt_sha256": PROMPT_SHA256,
        "model": JUDGE_MODEL,
        "pass_at": PASS_AT,
        "code_sha256": _JUDGE_SHA256,
    }


def rule_identity(key_figures_sha256: str | None) -> dict[str, Any]:
    """What a rule verdict depends on beyond the reply: the key figures file and the
    code, as imported."""
    return {"name": "rule", "key_figures_sha256": key_figures_sha256, "code_sha256": _RULE_SHA256}


# --- candidates ----------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """A number that could state a key figure: its line (from 1), up to
    `QUOTE_CHARS` of the line around the number, marked «», the number as shown, the
    index of the value it meets, how the question reads it, and the value it is read
    as, in the key's terms."""

    line: int
    quote: str
    shown: str
    value_index: int
    read_as: str
    value: float


def _meets(figure: scoring.Figure, target: KeyFigure) -> tuple[int, float, bool, float] | None:
    """(value index, multiplier, whether converted, value read) of `figure`'s first
    reading within tolerance of one of `target`'s values."""
    for reading in scoring.readings(figure, percent=target.percent):
        bare = reading is figure and figure.scale == 1.0 and not figure.percent
        for multiplier in _MULTIPLIERS if bare else (1.0,):
            scaled = replace(
                reading,
                value=reading.value * multiplier,
                half_unit=reading.half_unit * multiplier,
            )
            for index, value in enumerate(target.values):
                if scoring._matches(scaled, value, scoring.TOLERANCE):
                    return index, multiplier, reading is not figure, scaled.value
    return None


# The reply's own guillemets, written as single ones (U+2039, U+203A), so the line
# holds one «» mark.
_UNMARKED = str.maketrans({"«": "\u2039", "»": "\u203a"})


def _around(text: str) -> str:
    """`text` cut to `QUOTE_CHARS` centred on its «» mark, its only one (`_UNMARKED`),
    which it always keeps."""
    if len(text) <= QUOTE_CHARS:
        return text
    centre = (text.index("«") + text.index("»")) // 2
    start = min(max(0, centre - QUOTE_CHARS // 2), len(text) - QUOTE_CHARS)
    return text[start : start + QUOTE_CHARS]


def candidates(reply: str, target: KeyFigure) -> list[Candidate]:
    """Each number in `reply` that could state `target`, once per line, number and
    value."""
    prompt = _prompt()
    found = scoring.numbers(reply)
    starts = [m.start() for m in re.finditer(r"^", reply, re.MULTILINE)]
    out: list[Candidate] = []
    seen: set[tuple[int, str, int]] = set()
    for (start, end), figure in found:
        hit = _meets(figure, target)
        if hit is None:
            continue
        index, multiplier, converted, value = hit
        line = bisect_right(starts, start) - 1
        stop = reply.find("\n", start)
        stop = len(reply) if stop < 0 else stop
        read_as = figure.shown + prompt["scale_words"].get(str(multiplier), "")
        if converted:
            if target.percent:
                read_as += prompt["converted"]["to_percent"].format(
                    value=f"{figure.value * 100:.4g}"
                )
            else:
                read_as += prompt["converted"]["to_fraction"].format(
                    value=f"{figure.value / 100:.4g}"
                )
        before, number, after = (
            part.translate(_UNMARKED)
            for part in (reply[starts[line] : start], reply[start:end], reply[end:stop])
        )
        quote = f"{before}«{number}»{after}"
        if (line + 1, figure.shown, index) in seen:
            continue
        seen.add((line + 1, figure.shown, index))
        out.append(Candidate(line + 1, _around(quote.strip()), figure.shown, index, read_as, value))
    return out


# --- the request ---------------------------------------------------------------------


def _period_words(period: str | None) -> str:
    words = _prompt()["period"]
    if not period:
        return words["none"]
    if "/" in period:
        start, end = period.split("/", 1)
        return words["span"].format(start=start, end=end)
    return words["year"].format(year=period)


def _unit_words(target: KeyFigure, candidate: Candidate) -> str:
    prompt = _prompt()
    unit = target.unit(candidate.value_index)
    if unit == "relative_change" and not target.percent:
        return prompt["relative_change_fraction"].format(
            value=f"{candidate.value:.4g}", percent=f"{candidate.value * 100:.3g}"
        )
    return prompt["units"].get(unit or "", "")


def _member_words(member: str) -> str:
    try:
        names = scoring.member_aliases(member)
    except KeyError:
        names = [member]
    also = _prompt()["member_also"].format(others=", ".join(names[1:])) if names[1:] else ""
    return names[0] + also


def _question(target: KeyFigure, candidate: Candidate) -> dict[str, Any]:
    prompt = _prompt()
    named = bool(target.members)
    read_as = " ".join(part for part in (candidate.read_as, _unit_words(target, candidate)) if part)
    at = target.period(candidate.value_index)
    period = _period_words(at)
    # Where the question names no period, a reply may give a value with no year; a
    # series' first-period value (`KeyFigure.series_start`) still needs its own.
    if target.open_period and candidate.value_index not in target.series_start:
        period += prompt["open_period"]
    member = (
        prompt["member"].format(members=" or ".join(_member_words(m) for m in target.members))
        if named
        else ""
    )
    gloss = {
        "and_member": prompt["and_member"] if named else "",
        "and_that_member": prompt["and_that_member"] if named else "",
        "or_member": prompt["or_member"] if named else "",
    }
    return {
        "type": "noul",
        "instructions": {
            "question": prompt["question"].format(
                line=candidate.line, read_as=read_as, period=period, member=member
            ),
            "candidate": {"line": candidate.quote, "read_as": read_as},
            "how_to_judge": [rule.format(**gloss) for rule in prompt["how_to_judge"]],
        },
        "criteria": {name: text.format(**gloss) for name, text in prompt["criteria"].items()},
    }


@dataclass(frozen=True)
class Request:
    """The body Jev is sent for one reply (`None` where no figure has a candidate),
    and each question's group, figure and candidate."""

    body: dict[str, Any] | None
    slots: dict[str, tuple[int, int, Candidate]]


def unitless(figures: Mapping[str, Key]) -> list[str]:
    """Each task of `figures` holding a figure value with no unit, which the judge cannot
    name and does not guess."""
    return sorted(
        task
        for task, key in figures.items()
        if any(target.unitless for group in key for target in group)
    )


def request(key: Key, question: str, reply: str) -> Request:
    """The questions for every candidate of every figure of `key` in `reply`.

    Raises:
        JudgeKeyError: A figure of `key` holds no unit.
    """
    if any(target.unitless for group in key for target in group):
        raise JudgeKeyError("a key figure holds a value with no unit; rebuild the key figures")
    questions: dict[str, Any] = {}
    slots: dict[str, tuple[int, int, Candidate]] = {}
    for g, group in enumerate(key):
        for f, target in enumerate(group):
            for c, candidate in enumerate(candidates(reply, target)):
                qid = f"g{g}f{f}c{c}"
                questions[qid] = _question(target, candidate)
                slots[qid] = (g, f, candidate)
    if not questions:
        return Request(None, slots)
    body = {
        "model": JUDGE_MODEL,
        "state": {"user_question": question, "reply": reply},
        "questions": questions,
    }
    return Request(body, slots)


def digest(body: Mapping[str, Any]) -> str:
    """The SHA-256 of `body` as sorted-key compact JSON, which keys a recorded answer."""
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


# --- the verdict ---------------------------------------------------------------------


@dataclass(frozen=True)
class FigureVerdict:
    """One key figure: its step, whether it passed, and each candidate with its noul."""

    step: str
    passed: bool
    candidates: tuple[tuple[Candidate, float], ...] = ()


@dataclass(frozen=True)
class JudgeScore:
    """Whether a reply passed, the group reported (the first passed, else the
    first), that group's figures, and whether no figure of any group had a
    candidate."""

    passed: bool
    group: int
    figures: tuple[FigureVerdict, ...]
    no_candidate: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "group": self.group,
            "no_candidate": self.no_candidate,
            "figures": [
                {
                    "step": f.step,
                    "passed": f.passed,
                    "candidates": [{**asdict(c), "noul": noul} for c, noul in f.candidates],
                }
                for f in self.figures
            ],
        }


def verdict(key: Key, sent: Request, answers: Mapping[str, float]) -> JudgeScore:
    """The reply's score from Jev's `answers` to `sent`."""
    found: dict[tuple[int, int], list[tuple[Candidate, float]]] = {}
    for qid, (g, f, candidate) in sent.slots.items():
        found.setdefault((g, f), []).append((candidate, answers[qid]))
    groups = [
        tuple(
            FigureVerdict(
                target.step,
                any(noul > PASS_AT for _, noul in found.get((g, f), [])),
                tuple(found.get((g, f), [])),
            )
            for f, target in enumerate(group)
        )
        for g, group in enumerate(key)
    ]
    passed = [bool(figures) and all(v.passed for v in figures) for figures in groups]
    group = passed.index(True) if any(passed) else 0
    return JudgeScore(
        passed=any(passed),
        group=group,
        figures=groups[group] if groups else (),
        no_candidate=sent.body is None,
    )


# --- the service ---------------------------------------------------------------------


def _answers(payload: Any, questions: Sequence[str]) -> dict[str, float]:
    try:
        answers = payload["answers"]
        out = {}
        for qid in questions:
            answer = answers[qid]
            if answer.get("type") != "noul":
                raise JudgeAnswerError(f"{qid}: a {answer.get('type')!r} answer, not a noul")
            out[qid] = float(answer["noul"])
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        if isinstance(error, JudgeAnswerError):
            raise
        raise JudgeAnswerError(f"an answer off the schema: {error!r}") from error
    if bad := [q for q, v in out.items() if not (math.isfinite(v) and 0.0 <= v <= 1.0)]:
        raise JudgeAnswerError(f"nouls outside [0, 1]: {bad}")
    return out


@dataclass(frozen=True)
class Jev:
    """Jev at `JEV_URL`, through `client`."""

    client: httpx2.AsyncClient
    api_key: str = field(repr=False)

    async def ask(self, body: Mapping[str, Any]) -> dict[str, float]:
        """Each question's noul.

        Raises:
            JudgeUnavailableError: No answer after `ATTEMPTS`, or a refusal.
            JudgeAnswerError: An answer off the schema.
        """
        headers = {"Authorization": f"Bearer {self.api_key}", "User-Agent": _USER_AGENT}
        last = ""
        for attempt in range(ATTEMPTS):
            if attempt:
                await _sleep(2.0**attempt)
            try:
                async with asyncio.timeout(TIMEOUT_S):
                    response = await self.client.post(
                        JEV_URL, json=body, headers=headers, timeout=TIMEOUT_S
                    )
            except (httpx2.TransportError, TimeoutError) as error:
                last = type(error).__name__
                continue
            if response.status_code in RETRY_STATUSES or response.status_code >= 500:
                last = f"status {response.status_code}"
                continue
            if not response.is_success:
                raise JudgeUnavailableError(
                    f"Jev refused the request: status {response.status_code}"
                )
            try:
                payload = response.json()
            except ValueError as error:
                raise JudgeAnswerError("Jev answered no JSON") from error
            return _answers(payload, list(body["questions"]))
        raise JudgeUnavailableError(f"Jev gave no answer in {ATTEMPTS} attempts: {last}")

    async def preflight(self) -> None:
        """One small question, so a run stops before its first host call when Jev
        cannot answer."""
        check = _prompt()["preflight"]
        await self.ask(
            {"model": JUDGE_MODEL, "state": check["state"], "questions": {"q": check["question"]}}
        )


def connect(client: httpx2.AsyncClient) -> Jev:
    """Jev through `client`, keyed by `DFO_JEV_API_KEY`.

    Raises:
        JudgeUnavailableError: The key is unset.
    """
    key = jev_settings().dfo_jev_api_key
    if key is None:
        raise JudgeUnavailableError("DFO_JEV_API_KEY is unset: the judge scores every main reply")
    return Jev(client, key.get_secret_value())


async def judge_pass(key: Key, question: str, reply: str, *, jev: Jev) -> JudgeScore:
    """`reply`'s score against `key`, judged by `jev`."""
    sent = request(key, question, reply)
    answers = await jev.ask(sent.body) if sent.body is not None else {}
    return verdict(key, sent, answers)


async def overlay(
    record: Mapping[str, Any],
    key: Key,
    question: str,
    reply: str,
    *,
    jev: Jev,
    key_figures_sha256: str | None,
) -> dict[str, Any]:
    """`record`, which the rule scored (`passed`, `matched`, `named`), with the
    judge's verdict as `passed` and the rule's kept as `rule_passed`, scored under
    `key`, a task of the file `key_figures_sha256` names. Where Jev fails, `passed`
    is null and `scoring_error` says why; `score.py` scores it later.
    """
    out = {
        **record,
        "rule_passed": record["passed"],
        "scorer": identity(key_figures_sha256),
    }
    out.pop("scoring_error", None)
    try:
        score = await judge_pass(key, question, reply, jev=jev)
    except (JudgeUnavailableError, JudgeAnswerError) as error:
        return {**out, "passed": None, "judge": None, "scoring_error": str(error)[:300]}
    return {**out, "passed": score.passed, "judge": score.to_json()}
