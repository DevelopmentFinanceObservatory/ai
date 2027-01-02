"""The sentence a user reads for every reason a plan is not made, declined or cut short.

Each table is total over its enum, so a new code without a sentence fails
`tests/cards/plan_card/test_sentences.py`. The tables are separate because the vocabularies share
values: `requirement_unmeetable` is both a referral kind and a compile issue code. Reason clauses
are lower case with no full stop, since longer sentences contain them.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping

from common.mcp.allowance import (
    ALLOWANCE_EXHAUSTED,
    BUILDS_SPENT,
    MODEL_SPEND,
    MODEL_SPEND_SPENT,
)
from common.mcp.refusal import (
    BUILD_OVER_ANONYMOUS_CAP,
    MINTED_FRAME,
    SERIES_COUNTED_TWICE,
    RetryMode,
)
from data_mcp.refusals.codes import ToolErrorCode

from harness.cards.plan_card.sentence_tables import (
    CODE_SENTENCES,
    FAILURE_CLASS,
    FAILURE_SENTENCES,
    MAX_SENTENCE_CHARS,
    MODEL_MAY_CORRECT,
    TRY_AGAIN,
    FailureClass,
    FailureText,
    StopCode,
)
from harness.pipeline.contracts import HarnessCode
from harness.pipeline.execution.classify import ExecutorCode
from harness.pipeline.results import ProblemCode

logger = logging.getLogger(__name__)

_NARROW_SCOPE = FailureText(
    "That asks for more data than one request can fetch",
    "so ask about fewer places or a shorter period",
)

# By the `ceiling_kind` its `fix` names. No tool names `member_cardinality` or `candidate_window`,
# but a stop stored by an earlier release does.
CEILING_SENTENCES: Mapping[str, FailureText] = {
    "rows": _NARROW_SCOPE,
    "bytes": _NARROW_SCOPE,
    "requests": _NARROW_SCOPE,
    "member_cardinality": FailureText(
        "That covers more series than one request can serve",
        "so ask about a narrower topic, such as one sector",
    ),
    "candidate_window": FailureText(
        "That covers too broad a family of series to list in one request",
        "so name the breakdown you want",
    ),
}

_FILL_KEYS: Mapping[str, str] = {
    "binding_invalid": "value",
    HarnessCode.TITLE_QUOTES_ROLLING_PERIOD: "period",
    ExecutorCode.ROLLING_ANCHOR_BEHIND_PLAN: "anchor",
    ExecutorCode.ROLLING_PAIR_UNMATCHED: "sides",
    ProblemCode.NOTHING_TO_PLAN: "because",
    StopCode.PLAN_NOT_READY: "because",
    "series_counted_twice": "amounts",
    "stock_added_over_years": "amounts",
    "share_part_outside": "amounts",
    ALLOWANCE_EXHAUSTED: "resets_in",
}

# Text the Activity log would cut the sentence at, or an identifier.
_UNSAYABLE_FILL = re.compile(r"[.\n\r_/\\{}<>=:]|[0-9a-f]{8,}", re.IGNORECASE)

# What dfo-apis calls a side of a share that has no name.
_NAMELESS_SIDES = ("the numerator", "the denominator")

# For a text that has no advice. A refusal that is not to be retried gives none.
_RETRY_ADVICE: Mapping[RetryMode, str | None] = {
    RetryMode.RETRY_AFTER_DELAY: TRY_AGAIN,
    RetryMode.REFRESH_THEN_RETRY: "so ask again to work from the latest data",
    RetryMode.CORRECT_AND_RETRY: "so change what you ask for and try again",
    RetryMode.DO_NOT_RETRY: None,
}

_NO_CAUSE = FAILURE_SENTENCES[FailureClass.STEP_FAILED].cause

# For a code in no class.
RETRY_MODE_SENTENCES: Mapping[RetryMode, str] = {
    RetryMode.RETRY_AFTER_DELAY: f"{_NO_CAUSE}, {TRY_AGAIN}.",
    RetryMode.REFRESH_THEN_RETRY: (f"{_NO_CAUSE}, {_RETRY_ADVICE[RetryMode.REFRESH_THEN_RETRY]}."),
    RetryMode.CORRECT_AND_RETRY: f"{_NO_CAUSE}, {_RETRY_ADVICE[RetryMode.CORRECT_AND_RETRY]}.",
    RetryMode.DO_NOT_RETRY: f"{_NO_CAUSE}, and asking again the same way will not change that.",
}


def failure_sentence(
    code: object, retry_mode: object = None, fix: Mapping[str, object] | None = None
) -> str:
    """The sentence a user reads for a failure `code`. A code in no class reads the sentence of its
    `retry_mode` and is logged. A value of `fix` fills the cause only when the sentence still
    fits the Activity log.
    """
    known = isinstance(retry_mode, str) and retry_mode in set(RetryMode)
    mode = RetryMode(retry_mode) if known else None
    text = _failure_text(code, fix)
    if text is None:
        logger.warning("no failure sentence for code %r (retry_mode %r)", code, retry_mode)
        return RETRY_MODE_SENTENCES[mode] if mode else f"{_NO_CAUSE}."
    advice = text.advice or (_RETRY_ADVICE[mode] if mode else None)
    tail = f", {advice}." if advice else "."
    return _with_tail(text, tail, str(code), fix)


def advises_asking_again(code: object) -> bool:
    """Whether the sentence for `code` ends in advice written for a model that can correct its call."""
    return CODE_SENTENCES.get(str(code)) is MODEL_MAY_CORRECT


def failure_cause(code: object, fix: Mapping[str, object] | None = None) -> str:
    """One sentence without advice, for a caller that offers another way past the failure."""
    text = _failure_text(code, fix)
    if text is None:
        return f"{_NO_CAUSE}."
    return _with_tail(text, ".", str(code), fix)


def _failure_text(code: object, fix: Mapping[str, object] | None) -> FailureText | None:
    failure_class = FAILURE_CLASS.get(code) if isinstance(code, str) else None
    if failure_class is None:
        return None
    return (
        _kind_text(str(code), fix)
        or CODE_SENTENCES.get(str(code))
        or _ceiling_text(str(code), fix)
        or FAILURE_SENTENCES[failure_class]
    )


_OVER_GUEST_SIZE = FailureText(
    "That asks for more data than a visitor without an account can fetch",
    "so sign in, or ask about fewer places or years",
)

# By the `fix.kind` that says whose failure or limit it is, where the code's text would misstate it.
KIND_SENTENCES: Mapping[tuple[str, str], FailureText] = {
    # Only a stop stored by an earlier release names this kind.
    (ToolErrorCode.UPSTREAM_ERROR, "spec_not_registered"): FailureText(
        "The platform refused this definition of the data", "so ask for it from another source"
    ),
    # The minted copy reads back wrong, and a narrower request mints another.
    (ToolErrorCode.FRAME_INTEGRITY_FAILED, MINTED_FRAME): FailureText(
        "The stored copy of this data failed a check",
        "so ask about fewer places or a shorter period",
    ),
    (ToolErrorCode.ROLLUP_NOT_SUMMABLE, SERIES_COUNTED_TWICE): CODE_SENTENCES[SERIES_COUNTED_TWICE],
    (ToolErrorCode.OVER_CEILING, BUILD_OVER_ANONYMOUS_CAP): _OVER_GUEST_SIZE,
    ("frame_too_large", BUILD_OVER_ANONYMOUS_CAP): _OVER_GUEST_SIZE,
    **{
        (ALLOWANCE_EXHAUSTED, kind): FailureText(spent, filled=f"{spent}, in {{fill}}")
        for kind, spent in {MODEL_SPEND: MODEL_SPEND_SPENT, **BUILDS_SPENT}.items()
    },
}


def _kind_text(code: str, fix: Mapping[str, object] | None) -> FailureText | None:
    kind = (fix or {}).get("kind")
    return KIND_SENTENCES.get((code, kind)) if isinstance(kind, str) else None


def worded_fix(code: object, fix: Mapping[str, object]) -> dict[str, object]:
    """The members of `fix` the sentence for `code` reads, for a caller that keeps a refusal to word
    it later. None of the payload written for the model is kept.
    """
    read = {"kind", "ceiling_kind", _FILL_KEYS.get(str(code), "kind")}
    return {key: value for key, value in fix.items() if key in read}


def _ceiling_text(code: str, fix: Mapping[str, object] | None) -> FailureText | None:
    kind = (fix or {}).get("ceiling_kind")
    if code != ToolErrorCode.OVER_CEILING or not isinstance(kind, str):
        return None
    return CEILING_SENTENCES.get(kind)


def _with_tail(text: FailureText, tail: str, code: str, fix: Mapping[str, object] | None) -> str:
    """The cause is filled from `fix` only where the sentence with `tail` fits the Activity log."""
    match _fills(code, fix):
        case [fill] if text.filled:
            cause = text.filled.format(fill=fill)
        case [one, other] if text.filled_pair:
            cause = text.filled_pair.format(one=one, other=other)
        case _:
            cause = text.cause
    sentence = cause + tail
    return sentence if len(sentence) <= MAX_SENTENCE_CHARS else text.cause + tail


def _fills(code: str, fix: Mapping[str, object] | None) -> list[str]:
    """Empty unless a sentence can say each value and tell them apart."""
    value = (fix or {}).get(_FILL_KEYS.get(code, ""))
    said = [_said(each) for each in (value if isinstance(value, list) else [value])]
    names = [each for each in said if each is not None]
    return names if len(names) == len(said) == len(set(names)) else []


def _said(value: object) -> str | None:
    if isinstance(value, bool) or not isinstance(value, str | int):
        return None
    # A name dfo-apis words crosses fenced (`common.mcp.refusal.fenced_detail`).
    said = str(value).strip().strip("«»").strip()
    if not said or _UNSAYABLE_FILL.search(said) or said.startswith(_NAMELESS_SIDES):
        return None
    return said
