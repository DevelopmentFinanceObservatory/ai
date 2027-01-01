"""The sentence a user reads for every reason a plan is not made, declined or cut short.

One table per vocabulary, each total over its enum, so a new code without a
sentence fails `tests/cards/plan_card/test_sentences.py`:

- `REFERRAL_REASONS`, per `harness.pipeline.translation.referral.ReferralKind`;
- `COMPILE_REASONS`, per `harness.pipeline.compilation.issues.CompileIssueCode`, which a
  `requirement_needs_repair` referral names as its `constraint`;
- `DECLINE_REASONS`, per `harness.plan.model.requirements.UnsupportedOperation`, the reason the
  plan card and `harness.graph.nodes.plan_done` give for an ask the plan declines,
  and `DROPPED_REASON`, the card's for an ask the user's amendment removed;
- `STOP_REASONS`, per `StopCode` and `harness.pipeline.results.ProblemCode`: why
  a revision in code was refused and nothing more, which
  `harness.graph.nodes.switch` shows under the choice a switch did not apply to;
- `STOP_SENTENCES`, per `StopCode` and `harness.pipeline.results.ProblemCode`:
  the whole sentence `harness.agents.host.adapter` answers when an entry into the
  planner, or a revision in code (`PlannerAdapter.revise`), ends without a
  plan, which `harness.graph.nodes.planning` hands the orchestrator to quote and
  `harness.graph.nodes.switch` shows on a switch that did not apply, and the
  final message `harness.turn.budget` writes when a request spends a bound;
- `FAILURE_CLASS`, per code a service, the executor, a direct calculation, the
  harness or a refused plan can fail a step with, naming one of the classes
  `FAILURE_SENTENCES` words. `CODE_SENTENCES` words a code the user can act
  on in place of its class, and `CEILING_SENTENCES` an `over_ceiling` by the
  ceiling it names. `failure_sentence` reads them with the refusal's retry
  mode, and `RETRY_MODE_SENTENCES` words a code no class names.

The first three hold reason clauses, lower case and without a full stop, so a
stop sentence can carry one (`{why}`) and a declined ask reads "not computed
because <reason>". A `STOP_SENTENCES` entry is a template filled by
`refusal_sentence` from the refusal's own `detail`. The tables are separate
because the vocabularies share values: `requirement_unmeetable` is both a
referral kind and a compile issue code, and `discovery_unavailable` both a
referral kind and a stop code. A stop code has two texts: its `STOP_SENTENCES`
template, which the orchestrator reads and quotes, and its `FAILURE_CLASS`
sentence, which the Activity log shows.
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

# The text of an `over_ceiling` refusal, by the `ceiling_kind` its `fix` names.
# Fewer places or a shorter period bring a request under a ceiling on its rows,
# bytes or upstream requests. An `over_ceiling` that names no kind here reads its
# class's text. No tool names `member_cardinality` or `candidate_window` now: a stop
# stored by an earlier release does, and is worded when its turn or run is carried on.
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

# The member of a refusal's `fix` that fills a code's `filled` cause.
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

# A fill-in the Activity log would cut the sentence at, or an identifier (a
# name joined by an underscore or a slash, or a run of hexadecimal digits).
_UNSAYABLE_FILL = re.compile(r"[.\n\r_/\\{}<>=:]|[0-9a-f]{8,}", re.IGNORECASE)

# What dfo-apis calls a side of a share that has no name of its own.
_NAMELESS_SIDES = ("the numerator", "the denominator")

# The advice a refusal's retry mode gives a text that carries none. A refusal
# that is not to be retried gives none.
_RETRY_ADVICE: Mapping[RetryMode, str | None] = {
    RetryMode.RETRY_AFTER_DELAY: TRY_AGAIN,
    RetryMode.REFRESH_THEN_RETRY: "so ask again to work from the latest data",
    RetryMode.CORRECT_AND_RETRY: "so change what you ask for and try again",
    RetryMode.DO_NOT_RETRY: None,
}

_NO_CAUSE = FAILURE_SENTENCES[FailureClass.STEP_FAILED].cause

# The sentence for a code in no class, by the next step its retry mode supports.
RETRY_MODE_SENTENCES: Mapping[RetryMode, str] = {
    RetryMode.RETRY_AFTER_DELAY: f"{_NO_CAUSE}, {TRY_AGAIN}.",
    RetryMode.REFRESH_THEN_RETRY: (f"{_NO_CAUSE}, {_RETRY_ADVICE[RetryMode.REFRESH_THEN_RETRY]}."),
    RetryMode.CORRECT_AND_RETRY: f"{_NO_CAUSE}, {_RETRY_ADVICE[RetryMode.CORRECT_AND_RETRY]}.",
    RetryMode.DO_NOT_RETRY: f"{_NO_CAUSE}, and asking again the same way will not change that.",
}


def failure_sentence(
    code: object, retry_mode: object = None, fix: Mapping[str, object] | None = None
) -> str:
    """The sentence a user reads for a failure `code`.

    A code with a text of its own reads it, an `over_ceiling` reads the text
    of the ceiling its `fix` names, and any other reads its class's. The
    advice is the text's own, or else the retry mode's. A code in no class
    reads the sentence of its `retry_mode`, which names no cause, and is
    logged.

    Args:
        code: The failure's code.
        retry_mode: The refusal's `retry_mode`, when it states one.
        fix: The refusal's `fix`. Its `ceiling_kind` chooses the text of an
            `over_ceiling`, and the member a code's text names, of one value or
            two, fills its cause when the sentence still fits the Activity log
            with it.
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
    """Whether the sentence for `code` ends in advice written for a model that can
    correct its call ("asking for it again may work")."""
    return CODE_SENTENCES.get(str(code)) is MODEL_MAY_CORRECT


def failure_cause(code: object, fix: Mapping[str, object] | None = None) -> str:
    """What happened for a failure `code`, as one sentence without advice.

    The cause `failure_sentence` opens with, for a caller that offers its own
    way past the failure, such as a new plan. A code in no class reads
    `_NO_CAUSE`.
    """
    text = _failure_text(code, fix)
    if text is None:
        return f"{_NO_CAUSE}."
    return _with_tail(text, ".", str(code), fix)


def _failure_text(code: object, fix: Mapping[str, object] | None) -> FailureText | None:
    """The text a failure `code` reads: its kind's, its own, its ceiling's, or
    its class's. A code in no class has none, and the result is None."""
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

# The text of a code by the `fix.kind` that says whose failure, or whose limit, it is
# (`common.mcp.refusal`, `common.mcp.allowance`), where the code's own text would misstate it.
KIND_SENTENCES: Mapping[tuple[str, str], FailureText] = {
    # Only a stop stored by an earlier release names this kind, as in `CEILING_SENTENCES`.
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
    """The text of `code` by the `fix.kind` its refusal names, when it names one."""
    kind = (fix or {}).get("kind")
    return KIND_SENTENCES.get((code, kind)) if isinstance(kind, str) else None


def worded_fix(code: object, fix: Mapping[str, object]) -> dict[str, object]:
    """The members of a refusal's `fix` the sentence for `code` reads: the
    kind (`_kind_text`), the ceiling (`_ceiling_text`) and the fill-in
    (`_FILL_KEYS`). A caller that keeps a refusal to word it later keeps only
    these, and none of the payload written for the model."""
    read = {"kind", "ceiling_kind", _FILL_KEYS.get(str(code), "kind")}
    return {key: value for key, value in fix.items() if key in read}


def _ceiling_text(code: str, fix: Mapping[str, object] | None) -> FailureText | None:
    """The text of the ceiling an `over_ceiling` refusal's `fix` names, when it names one."""
    kind = (fix or {}).get("ceiling_kind")
    if code != ToolErrorCode.OVER_CEILING or not isinstance(kind, str):
        return None
    return CEILING_SENTENCES.get(kind)


def _with_tail(text: FailureText, tail: str, code: str, fix: Mapping[str, object] | None) -> str:
    """The cause of `text` and `tail`, with what `fix` fills it with where the sentence then
    fits the Activity log."""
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
    """The values of `fix` that `code`'s text takes, one or a list of them. Empty unless a
    sentence can say each, and tell them apart."""
    value = (fix or {}).get(_FILL_KEYS.get(code, ""))
    said = [_said(each) for each in (value if isinstance(value, list) else [value])]
    names = [each for each in said if each is not None]
    return names if len(names) == len(said) == len(set(names)) else []


def _said(value: object) -> str | None:
    """`value` as a sentence says it, `None` where it cannot."""
    if isinstance(value, bool) or not isinstance(value, str | int):
        return None
    # A name dfo-apis words crosses fenced (`common.mcp.refusal.fenced_detail`).
    said = str(value).strip().strip("«»").strip()
    if not said or _UNSAYABLE_FILL.search(said) or said.startswith(_NAMELESS_SIDES):
        return None
    return said
