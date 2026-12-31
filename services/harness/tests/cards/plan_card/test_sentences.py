"""Tests for `harness.cards.plan_card.sentences`: every code the user can be told about has its
sentence."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping
from enum import StrEnum
from pathlib import Path
from typing import get_args

import dfo_spec_kit
import pytest
from analysis_mcp.errors.codes import ToolErrorCode as AnalysisCode
from common.mcp.refusal import SERIES_COUNTED_TWICE, RetryMode
from common.mcp.search_gap import GAP_MENDS, Gap
from data_mcp.refusals.codes import CeilingKind
from data_mcp.refusals.codes import ToolErrorCode as DataCode
from data_mcp.refusals.refusal import ToolRefusal as DataRefusal
from harness.cards.plan_card.sentence_tables import (
    _CLASS_CODES,
    CODE_SENTENCES,
    COMPILE_REASONS,
    DECLINE_REASONS,
    FAILURE_CLASS,
    FAILURE_SENTENCES,
    GAP_REASONS,
    MAX_SENTENCE_CHARS,
    NO_SHARED_UNIT,
    ONE_SECTOR,
    REFERRAL_REASONS,
    STOP_REASONS,
    STOP_SENTENCES,
    UNITS_APART,
    UNSPLIT_SECTOR,
    YEARS_APART,
    FailureClass,
    PlanWords,
    StopCode,
    decline_reason,
    declined_because,
    referral_reason,
    refusal_reason,
    refusal_sentence,
)
from harness.cards.plan_card.sentences import (
    _FILL_KEYS,
    _RETRY_ADVICE,
    CEILING_SENTENCES,
    RETRY_MODE_SENTENCES,
    failure_cause,
    failure_sentence,
    worded_fix,
)
from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.pipeline.execution.classify import (
    COMPILER_PROVABLE_CODES,
    METHOD_CHOICE_CODES,
    REDISCOVERY_CODES,
    STOP_CODES,
    TRANSIENT_CODES,
    ExecutorCode,
)
from harness.pipeline.execution.outcomes import RefusalKind
from harness.pipeline.results import ProblemCode
from harness.pipeline.translation.referral import ReferralKind
from harness.pipeline.window_copy import INVALID_ROLE_REF
from harness.plan.model.requirements import UnsupportedOperation
from harness.plan.terms.records import EvidenceIssueCode
from harness.tools.build import TOOL_NAMES
from harness.wire.base import ErrorCode
from testkit.v2_contract import contract, problem_codes

from ...support.public_mcp.presentation_refusal_codes import presentation_refusal_codes


@pytest.mark.parametrize(
    ("table", "codes"),
    [
        (REFERRAL_REASONS, set(ReferralKind)),
        (COMPILE_REASONS, set(CompileIssueCode)),
        (DECLINE_REASONS, set(UnsupportedOperation)),
        (STOP_SENTENCES, set(StopCode) | set(ProblemCode)),
        (STOP_REASONS, set(StopCode) | set(ProblemCode)),
    ],
    ids=["referral", "compile", "decline", "stop", "stop-reason"],
)
def test_every_code_has_exactly_one_sentence(
    table: Mapping[StrEnum, str], codes: Collection[StrEnum]
) -> None:
    assert set(table) == set(codes)


@pytest.mark.parametrize(
    "clause", [*REFERRAL_REASONS.values(), *COMPILE_REASONS.values(), *DECLINE_REASONS.values()]
)
def test_a_reason_is_a_clause_another_sentence_can_carry(clause: str) -> None:
    assert clause[0].islower()
    assert not clause.endswith(".")


_UNIT_REASONS = ("units_apart", "no_shared_unit", "unit_refused: There is no rate for 2024.")


@pytest.mark.parametrize(
    "reason", [*Gap, *_UNIT_REASONS, "unstated", "a_reason_of_a_later_release"]
)
def test_a_kept_decline_reason_says_why_and_claims_no_cause_it_does_not_know(reason: str) -> None:
    code = UnsupportedOperation.UNSUPPORTED_ASK
    said = decline_reason(code, reason)
    declined = {"ask": "debt to exports", "code": code, "reason": reason}
    refused = {"code": ProblemCode.NOTHING_TO_PLAN, "detail": {"declined": [declined]}}

    assert said != DECLINE_REASONS[code]
    assert (said == decline_reason(code, "unstated")) is (reason not in {*Gap, *_UNIT_REASONS})
    assert f"debt to exports ({said})" in refusal_sentence(refused)
    assert declined_because(refused["detail"]) == (
        said if reason in {*Gap, *_UNIT_REASONS} else None
    )
    step = failure_sentence(ProblemCode.NOTHING_TO_PLAN, fix={"because": said})
    assert said in step


# The words that say what the ask needs or names, whose verb is not the clause's.
_ASIDE = re.compile(r"\b(?:a series |the figures )?it (?:needs|names)\b")
_VERB = re.compile(
    r"\b(?:is|are|was|has|have|does|cannot|could|must|matched|covers|ran|calculate|found)\b"
)


@pytest.mark.parametrize(
    "cause",
    [
        *GAP_REASONS.values(),
        *DECLINE_REASONS.values(),
        ONE_SECTOR,
        UNSPLIT_SECTOR,
        UNITS_APART,
        NO_SHARED_UNIT,
        YEARS_APART,
    ],
)
def test_a_decline_reason_reads_as_a_whole_sentence_after_because(cause: str) -> None:
    """A reason with no verb of its own ("no data for a series it needs") reads as broken
    English in each sentence that says "because", and one too long is left out of the
    Activity log."""
    assert cause[0].islower() and not cause.endswith(".")
    assert _VERB.search(_ASIDE.sub("", cause))
    assert (
        failure_sentence(ProblemCode.NOTHING_TO_PLAN, fix={"because": cause})
        == f"What was asked could not be calculated because {cause}."
    )


def test_every_gap_has_a_decline_reason_and_says_whether_a_call_can_put_it_right() -> None:
    assert set(GAP_REASONS) == set(GAP_MENDS) == set(Gap)


@pytest.mark.parametrize("code", [*StopCode, *ProblemCode])
def test_every_stop_sentence_fills_from_an_empty_detail(code: StrEnum) -> None:
    text = refusal_sentence({"code": code})

    assert "{" not in text
    assert text.endswith(".")


def test_a_code_no_table_names_claims_no_budget() -> None:
    text = refusal_sentence({"code": "no_such_code", "detail": {"rounds": 4}})

    assert "budget" not in text
    assert text not in {refusal_sentence({"code": code}) for code in STOP_SENTENCES}


def test_a_repair_referral_reads_the_compile_issue_it_names() -> None:
    repair = ReferralKind.REQUIREMENT_NEEDS_REPAIR

    assert (
        referral_reason(repair, "family_unsummable")
        == (COMPILE_REASONS[CompileIssueCode.FAMILY_UNSUMMABLE])
    )
    assert referral_reason(repair, None) == REFERRAL_REASONS[repair]
    assert referral_reason(repair, "no_such_issue") == REFERRAL_REASONS[repair]
    assert referral_reason("no_data") == REFERRAL_REASONS[ReferralKind.NO_DATA]
    assert referral_reason("no_such_kind") == referral_reason(None)
    unmeetable = ReferralKind.REQUIREMENT_UNMEETABLE
    assert referral_reason(unmeetable, source_mismatch=True) != REFERRAL_REASONS[unmeetable]
    assert referral_reason(unmeetable) == REFERRAL_REASONS[unmeetable]


def test_a_prices_unserved_sentence_names_the_reading_the_orchestrator_searches() -> None:
    """The planner cannot search, so the sentence the orchestrator reads names
    the series the plan pins, by its spec_id, not the part the user priced.
    Whether it may plan again is `plan_done`'s to say, so the sentence does
    not promise it."""
    part, reading = "spec_" + "a" * 32, "spec_" + "b" * 32
    refused = {"code": ProblemCode.PRICES_UNSERVED, "detail": {"part": part, "reading": reading}}

    sentence = refusal_sentence(refused)

    assert reading in sentence
    assert part not in sentence
    assert "plan again" not in sentence
    assert reading not in refusal_reason(refused)


def test_a_plan_not_ready_sentence_carries_the_referral_it_ended_on() -> None:
    text = refusal_sentence(
        {
            "code": StopCode.PLAN_NOT_READY,
            "detail": {
                "kind": "requirement_needs_repair",
                "requirement_id": "aid_by_donor",
                "constraint": "family_unsummable",
            },
        }
    )

    assert "'aid_by_donor'" in text
    assert COMPILE_REASONS[CompileIssueCode.FAMILY_UNSUMMABLE] in text


_REQUIREMENT_ID = "total_aid_dac1"
_STEP_ID = "share_health"


@pytest.mark.parametrize("code", [*StopCode, *ProblemCode])
@pytest.mark.parametrize(
    "where",
    [
        {"requirement_id": _REQUIREMENT_ID},
        {"basis": {"requirement_id": _REQUIREMENT_ID, "step_id": _STEP_ID}},
    ],
    ids=["requirement", "basis"],
)
@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
def test_a_reason_names_a_requirement_by_its_readers_name_and_never_by_its_id(
    code: StrEnum, where: dict[str, object], named: bool
) -> None:
    """A requirement the user's reason is about reads by the name the plan
    card gives it, and with no name it goes unnamed: its id reads as a fault.
    The planner's sentence keeps the id, which a repair cites."""
    words = PlanWords(
        names={_REQUIREMENT_ID: "official development assistance"} if named else {},
        inputs={_STEP_ID: ("health_crs", _REQUIREMENT_ID)},
    )

    text = refusal_reason({"code": code, "detail": where}, words=words)

    assert _REQUIREMENT_ID not in text
    assert not {_STEP_ID, "health_crs"} & set(re.findall(r"[\w']+", text))
    if named and any(f"{{{slot}}}" in STOP_REASONS[code] for slot in ("at", "about", "lead")):
        assert "official development assistance" in text


def test_a_switch_the_plan_could_not_read_says_nothing_of_the_datas_coverage() -> None:
    """An option Search offers for the same data that the revised plan cannot read is a
    failure of the plan. Any other refusal keeps its reason."""
    unmeetable = {"kind": ReferralKind.REQUIREMENT_UNMEETABLE, "requirement_id": None}
    refused = {"code": StopCode.PLAN_NOT_READY, "detail": unmeetable}
    covers = REFERRAL_REASONS[ReferralKind.REQUIREMENT_UNMEETABLE][1:]

    assert covers in refusal_reason(refused)
    assert covers not in refusal_reason(refused, switched=True)
    other = {"code": StopCode.PLAN_NOT_READY, "detail": {"kind": ReferralKind.SOURCE_AMBIGUOUS}}
    assert refusal_reason(other, switched=True) == refusal_reason(other)


@pytest.mark.parametrize("code", [*StopCode, *ProblemCode])
def test_a_reason_is_one_sentence_saying_why_alone(code: StrEnum) -> None:
    reason = refusal_reason({"code": code})

    assert "{" not in reason
    assert reason[0].isupper()
    assert reason.endswith(".")
    assert ". " not in reason
    assert "nothing was recorded" not in reason


def test_a_reason_for_an_input_off_its_calculations_provider_scope_names_both_sides() -> None:
    reason = refusal_reason(
        {
            "code": ProblemCode.OPERATION_UNSUPPORTED,
            "detail": {
                "operation": "unsupported_ask",
                "basis": {
                    "requirement_id": "total",
                    "step_id": "share",
                    "option_ids": ["provider:inclusive"],
                },
            },
        },
        words=PlanWords(
            names={"total": "official development assistance", "health": "health aid"},
            inputs={"share": ("health", "total")},
        ),
    )

    assert reason == (
        "Official development assistance would then count different providers' spending "
        "from health aid."
    )


@pytest.mark.parametrize(
    ("detail", "reason"),
    [
        (
            {"operation": "unsupported_ask", "basis": {"option_ids": ["provider:inclusive"]}},
            "count different providers' spending",
        ),
        (
            {"operation": "unsupported_ask", "basis": {"option_ids": ["measure_basis:net"]}},
            "counted on different measure bases",
        ),
        (
            {"operation": "breakdown_not_kept"},
            DECLINE_REASONS[UnsupportedOperation.BREAKDOWN_NOT_KEPT],
        ),
    ],
    ids=["provider", "measure-basis", "declined-operation"],
)
def test_an_unsupported_calculation_says_why_it_cannot_be_made(
    detail: dict[str, object], reason: str
) -> None:
    text = refusal_sentence(
        {
            "code": ProblemCode.OPERATION_UNSUPPORTED,
            "detail": {**detail, "requirement_id": "total"},
        }
    )

    assert text.startswith("This cannot be calculated as planned for requirement 'total'")
    assert reason in text


def test_the_budget_refusal_is_stated_as_a_per_entry_budget_in_the_user_s_terms() -> None:
    """`MAX_PLAN_ROUNDS` counts the proposals of one entry into the planner, restarts included.

    The plan's own version can read higher than the count (it climbs across
    entries), so the sentence names the budget. It makes no claim about what
    can still be approved: the adapter that writes it has no view of the graph's
    record, and the graph adds that claim where its record supports it.
    """
    text = refusal_sentence(
        {"code": "budget_exhausted", "detail": {"scope": "plan_rounds", "rounds": 4, "version": 9}}
    )

    assert text == (
        "This request has used its budget of 4 plan drafts, so nothing was "
        "recorded. Your next message starts with a fresh budget."
    )


def test_the_question_fixed_refusal_is_stated_as_asking_the_other_question_separately() -> None:
    """A restart while a plan is already recorded spends no budget, so the
    sentence says the other question goes in its own message."""
    text = refusal_sentence({"code": "question_fixed", "outcome": "refused"})

    assert "own message" in text
    assert "budget" not in text


def _spec_kit_presentation_codes() -> set[str]:
    """The refusals the packaged registry maps to a `presentation.*` endpoint."""
    path = Path(dfo_spec_kit.__file__).parent / "registry" / "codes.json"
    return {
        entry["code"]
        for entry in json.loads(path.read_text())["entries"]
        if entry["classification"] == "refusal"
        and any(mapping["endpoint"].startswith("presentation.") for mapping in entry["mappings"])
    }


# Every vocabulary a failed step's code can come from.
_FAILURE_SOURCES: tuple[Collection[str], ...] = (
    DataCode,
    AnalysisCode,
    RefusalKind,
    EvidenceIssueCode,
    ErrorCode,
    ExecutorCode,
    HarnessCode,
    # The code `get_data` relays from route 5 for a place it cannot resolve.
    {INVALID_ROLE_REF},
    METHOD_CHOICE_CODES,
    REDISCOVERY_CODES,
    TRANSIENT_CODES,
    COMPILER_PROVABLE_CODES,
    STOP_CODES,
    _spec_kit_presentation_codes(),
    # What presentation-mcp answers from `/v2`: the registry's refusals, and its own.
    problem_codes(),
    presentation_refusal_codes(),
    # The codes a refused plan's step is worded from.
    StopCode,
    ProblemCode,
)
_TEXTS = {**{str(c): FAILURE_SENTENCES[FAILURE_CLASS[c]] for c in FAILURE_CLASS}, **CODE_SENTENCES}
_MODES = (None, *RetryMode)
_FORBIDDEN = re.compile(r"spec_|dcid|scope\.|_component|trace|[{}]", re.IGNORECASE)


# The codes no service refuses with any more, whose sentence a stored card's refusal reads.
_RETIRED_CODES = {
    "derived_dataset_unavailable",
    "derived_input_unrecoverable",
    "frame_not_served",
    "members_not_held",
    "render_target_mismatch",
    "replay_unavailable",
    "rolling_reanchor_unavailable",
    "schema_invalid",
    "snapshot_not_found",
    "spec_not_exportable",
    "spec_not_found",
    "unsupported_schema_version",
    "verify_not_permitted",
    "version_required",
    "write_refused",
    "write_token_invalid",
    "write_token_required",
}


def test_every_enumerable_failure_code_has_a_class() -> None:
    enumerated = {str(code) for source in _FAILURE_SOURCES for code in source} | _RETIRED_CODES

    assert set(FAILURE_CLASS) == enumerated, {
        "unclassed": sorted(enumerated - set(FAILURE_CLASS)),
        "stale": sorted(set(FAILURE_CLASS) - enumerated),
    }


def test_a_failure_code_sits_in_one_class_and_in_no_other_table() -> None:
    """A compile issue reaches the user as a referral's `constraint`, read from
    `COMPILE_REASONS`, so a name the compiler shares with a service is no
    second sentence for one code. Only a code of `STOP_SENTENCES` has a class
    beside its template. The class words the step, and the template the agent's
    reading."""
    classed = set(FAILURE_CLASS)
    stop_codes = {str(code) for code in STOP_SENTENCES}
    sentenced = {str(code) for enum in (ReferralKind, UnsupportedOperation) for code in enum}

    assert sum(len(codes) for codes in _CLASS_CODES.values()) == len(classed)
    assert set(FAILURE_SENTENCES) == set(FailureClass) == set(_CLASS_CODES)
    assert stop_codes <= classed
    assert not (classed - stop_codes) & (sentenced | {str(code) for code in ProblemCode})
    assert classed & {str(code) for code in CompileIssueCode} == {
        "entity_ambiguous",
        "unknown_tool",
        "requirement_unknown",
    }


def test_a_code_with_a_sentence_of_its_own_is_a_classed_code() -> None:
    assert set(CODE_SENTENCES) <= set(FAILURE_CLASS)
    assert set(_FILL_KEYS) == {
        code for code, text in CODE_SENTENCES.items() if text.filled or text.filled_pair
    }
    assert all(text.filled is None for text in FAILURE_SENTENCES.values())


def test_a_code_in_no_class_reads_the_sentence_of_its_retry_mode() -> None:
    assert set(RETRY_MODE_SENTENCES) == set(RetryMode)
    sentences = {failure_sentence("no_such_code", mode) for mode in _MODES}

    assert len(sentences) == len(_MODES)
    assert failure_sentence(None, "no_such_mode") == failure_sentence("no_such_code")
    assert failure_sentence("no_such_code", {"mode": 1}) == failure_sentence("no_such_code")


def test_only_an_unconfirmed_write_advises_looking_at_the_canvas() -> None:
    """A transient failure that is not to be retried is told to try again
    only where its own text says so, and the canvas is named for one code."""
    unconfirmed = HarnessCode.WRITE_UNCONFIRMED
    plain = _CLASS_CODES[FailureClass.TRANSIENT] - set(CODE_SENTENCES)

    assert plain
    for code in plain:
        assert failure_sentence(code, RetryMode.DO_NOT_RETRY) == failure_sentence(code)
        assert failure_sentence(code, RetryMode.RETRY_AFTER_DELAY) != failure_sentence(code)
    assert len({failure_sentence(unconfirmed, mode) for mode in _MODES}) == 1
    assert [code for code, text in _TEXTS.items() if "canvas" in text.cause] == [unconfirmed]
    assert FAILURE_CLASS[HarnessCode.ROLLING_REPLAY_PENDING] is FailureClass.TRANSIENT
    assert failure_sentence(HarnessCode.ROLLING_REPLAY_PENDING, RetryMode.DO_NOT_RETRY) not in {
        failure_sentence(code, RetryMode.DO_NOT_RETRY) for code in {*plain, unconfirmed}
    }


def test_a_recipe_no_retry_settles_reads_neither_as_gone_data_nor_a_moments_wait() -> None:
    """A frozen recipe refuses every replay of the same card, so asking again to
    fetch the data afresh fails the same way. An unmigrated one waits on an
    operator's run, which no moment's wait outlasts."""
    waiting = RetryMode.RETRY_AFTER_DELAY

    assert FAILURE_CLASS["recipe_frozen"] is FailureClass.CANNOT_CALCULATE
    assert failure_sentence("recipe_not_migrated", waiting) != failure_sentence(
        "service_unavailable", waiting
    )


def test_a_calculation_the_deployment_cannot_run_is_not_blamed_on_the_data() -> None:
    """`derived_dataset_unavailable` refuses a sum of data that was fetched, so it reads
    apart from the codes whose data does not support the calculation."""
    assert failure_cause("derived_dataset_unavailable") != failure_cause("rollup_not_summable")


def test_a_total_that_counts_twice_reads_alike_from_a_retrieval_and_a_calculation() -> None:
    kind = {"kind": SERIES_COUNTED_TWICE}

    assert failure_cause("rollup_not_summable", kind) == failure_cause(SERIES_COUNTED_TWICE)
    assert failure_cause("rollup_not_summable", kind) != failure_cause("rollup_not_summable")


def test_a_share_without_its_part_reads_as_the_compilers_check_of_it() -> None:
    compiled = COMPILE_REASONS[CompileIssueCode.SHARE_PART_OUTSIDE_WHOLE]

    assert failure_cause("share_part_outside").casefold() == f"{compiled}.".casefold()


@pytest.mark.parametrize(
    ("code", "amounts", "said"),
    [
        (
            SERIES_COUNTED_TWICE,
            ['«"Debt"»', '«"Long-term debt"»'],
            '"Debt" and "Long-term debt" share amounts',
        ),
        (SERIES_COUNTED_TWICE, ['«"Debt" in Kenya»'], 'has "Debt" in Kenya in it twice'),
        ("stock_added_over_years", ['«"Debt stocks"»'], 'years of "Debt stocks" counts'),
        (
            "stock_added_over_years",
            ['«"Debt stocks"»', '«"Long-term debt"»'],
            'years of "Debt stocks" counts',
        ),
        (
            "share_part_outside",
            ['«"Debt stocks" in Kenya»', '«"Debt stocks" in Nigeria»'],
            '"Debt stocks" in Kenya is no part of "Debt stocks" in Nigeria',
        ),
    ],
)
def test_the_amounts_of_a_wrong_figure_are_named_without_their_fence(
    code: str, amounts: list[str], said: str
) -> None:
    for mode in _MODES:
        sentence = failure_sentence(code, mode, {"amounts": amounts})
        _assert_fits_the_activity_log(sentence)
        assert said in sentence


@pytest.mark.parametrize(
    "code", [SERIES_COUNTED_TWICE, "stock_added_over_years", "share_part_outside"]
)
@pytest.mark.parametrize(
    "amounts",
    [
        [],
        ["«the numerator»", "«the denominator»"],
        ['«"Debt"»', "«the denominator in Kenya»"],
        ['«"Debt"»', '«"Debt"»'],
        ['«"Debt"»', None],
        ['«"Debt"»', '«"Loans"»', '«"Bonds"»'],
        ['«"Debt"»', "«Amount_DebtStocks»"],
        [f'«"{"x" * MAX_SENTENCE_CHARS}"»', f'«"{"y" * MAX_SENTENCE_CHARS}"»'],
    ],
)
def test_amounts_a_sentence_cannot_name_leave_the_general_words(
    code: str, amounts: list[object]
) -> None:
    assert failure_sentence(code, None, {"amounts": amounts}) == failure_sentence(code)


@pytest.mark.parametrize("cause", contract()["x-problem-registry"]["derive_step_invalid"]["causes"])
def test_each_cause_of_a_refused_calculation_has_words_of_its_kind(cause: str) -> None:
    """A cause the contract gains is placed by the executor and told to the user, and none
    reads as a service that did not answer."""
    placed = METHOD_CHOICE_CODES | REDISCOVERY_CODES | COMPILER_PROVABLE_CODES | STOP_CODES

    assert cause in placed
    assert failure_cause(cause) != failure_cause(DataCode.UPSTREAM_ERROR)
    assert FAILURE_CLASS[cause] not in (FailureClass.TRANSIENT, FailureClass.STEP_FAILED)


def test_the_retry_mode_advises_where_the_text_does_not() -> None:
    unadvised = next(code for code, text in _TEXTS.items() if text.advice is None)

    assert len({failure_sentence(unadvised, mode) for mode in _MODES}) == len(
        {None, *_RETRY_ADVICE.values()}
    )
    assert set(_RETRY_ADVICE) == set(RetryMode)


def _fills(code: str) -> list[Mapping[str, object] | None]:
    """No fix, then fixes whose fill-in fits, overruns the sentence by one
    character or more, or holds what the Activity log cuts at or an identifier."""
    key = _FILL_KEYS.get(code)
    if key is None or CODE_SENTENCES[code].filled is None:
        return [None]
    values: list[object] = ["Kenya", 2023, True, None, "Kenya. Uganda", "a\nb", "country/KEN"]
    values += ["stat_var", "0a1b2c3d4e5f", *("x" * size for size in range(1, MAX_SENTENCE_CHARS))]
    return [None, *({key: value} for value in values)]


def _assert_fits_the_activity_log(sentence: str) -> None:
    internal = {name for name in (*_TEXTS, *TOOL_NAMES) if "_" in name}

    assert len(sentence) <= MAX_SENTENCE_CHARS, sentence
    assert sentence.endswith(".")
    assert not re.search(r"\.\s|\n", sentence), sentence
    assert not _FORBIDDEN.search(sentence), sentence
    assert not [name for name in internal if name in sentence], sentence


@pytest.mark.parametrize("code", sorted(_TEXTS))
def test_a_failure_sentence_fits_the_activity_log_and_names_nothing_internal(code: str) -> None:
    for mode in _MODES:
        plain = failure_sentence(code, mode)
        for fix in _fills(code):
            sentence = failure_sentence(code, mode, fix)
            _assert_fits_the_activity_log(sentence)
            said = next(iter(fix.values())) if fix else None
            if said in ("Kenya", 2023, "x"):
                assert str(said) in sentence and sentence != plain
            elif not (isinstance(said, str) and set(said) == {"x"}):
                assert sentence == plain


# The kinds only a stop stored by an earlier release names.
_STORED_CEILING_KINDS = ("member_cardinality", "candidate_window")


@pytest.mark.parametrize(
    ("code", "kind", "sentence"),
    [
        (
            "over_ceiling",
            {"ceiling_kind": "member_cardinality"},
            "That covers more series than one request can serve, so ask about a narrower topic, "
            "such as one sector.",
        ),
        (
            "over_ceiling",
            {"ceiling_kind": "candidate_window"},
            "That covers too broad a family of series to list in one request, so name the "
            "breakdown you want.",
        ),
        (
            "upstream_error",
            {"kind": "spec_not_registered"},
            "The platform refused this definition of the data, so ask for it from another source.",
        ),
    ],
)
def test_a_stop_an_earlier_release_stored_keeps_its_sentence(
    code: str, kind: dict[str, object], sentence: str
) -> None:
    """A turn's cursor and a run's ledger record keep the refusal's `fix`, and the release
    that carries the turn or run on words it."""
    stored = worded_fix(code, {**kind, "detail": "d"})

    assert stored == kind
    assert failure_sentence(code, "correct_and_retry", stored) == sentence
    _assert_fits_the_activity_log(sentence)


def test_an_over_ceiling_reads_the_sentence_of_the_ceiling_it_names() -> None:
    """Fewer places or a shorter period bring a request under a ceiling its `fix`
    names. One that names none reads its class's sentence."""
    code = DataCode.OVER_CEILING
    by_kind = {
        kind: {failure_sentence(code, mode, {"ceiling_kind": kind}) for mode in _MODES}
        for kind in CEILING_SENTENCES
    }

    assert set(CEILING_SENTENCES) == {*get_args(CeilingKind), *_STORED_CEILING_KINDS}
    for sentences in by_kind.values():
        assert len(sentences) == 1
        _assert_fits_the_activity_log(*sentences)
    assert by_kind["rows"] == by_kind["bytes"] == by_kind["requests"]
    for fix in (None, {}, {"ceiling_kind": "publish_body_bytes"}, {"ceiling_kind": 7}):
        assert failure_sentence(code, fix=fix) == failure_sentence(AnalysisCode.FRAME_TOO_LARGE)
    assert (
        failure_sentence(AnalysisCode.FRAME_TOO_LARGE, fix={"ceiling_kind": "rows"})
        not in (by_kind["rows"])
    )


def test_a_fill_in_reads_only_the_member_its_code_names() -> None:
    fix = {"value": "Kenya", "period": "2023", "detail": "Kenya"}

    assert "Kenya" in failure_sentence("binding_invalid", fix=fix)
    assert "2023" not in failure_sentence("binding_invalid", fix=fix)
    assert failure_sentence("schema_invalid", fix=fix) == failure_sentence("schema_invalid")
    # A frame data-mcp minted that failed its check is read again narrower. Any
    # other is the system's fault.
    minted = DataRefusal.frame_integrity_failed(spec_id="spec_x", content_version="v", reason="r")
    assert FAILURE_CLASS[minted.code] is FailureClass.SYSTEM_FAULT
    assert failure_sentence(minted.code, minted.retry_mode, minted.fix) != failure_sentence(
        minted.code, minted.retry_mode
    )
    # The user is told the latest year the series reach.
    behind = {"anchor": "2022", "planned_anchor": "2023", "remedy": "Ask again."}
    cause = failure_cause(ExecutorCode.ROLLING_ANCHOR_BEHIND_PLAN, behind)
    assert "2022" in cause
    assert "2023" not in cause


@pytest.mark.parametrize("code", list(HarnessCode))
def test_a_harness_refusal_states_its_code_and_retry_mode_as_plain_strings(
    code: HarnessCode,
) -> None:
    refusal = harness_refusal(code=code, message="m")

    assert type(refusal["code"]) is str
    assert refusal["retry_mode"] in set(RetryMode)
    assert type(refusal["retry_mode"]) is str


@pytest.mark.parametrize(
    ("code", "user_caused"),
    [
        (HarnessCode.SELECT_INVALID, "constraint_violation"),
        (HarnessCode.TOOL_ARGUMENTS_INVALID, "internal_error"),
        ("request_invalid", "internal_error"),
    ],
)
def test_what_the_model_wrote_does_not_ask_the_user_to_change_the_question(
    code: str, user_caused: str
) -> None:
    """The model writes a chart's select and a tool call's arguments, so one
    refused as to correct reads neither the advice to change the question nor
    the sentence of another cause: a card the user's request made
    undrawable, or a fault inside the system."""
    mode = RetryMode.CORRECT_AND_RETRY
    sentence = failure_sentence(code, mode)

    assert sentence != failure_sentence(user_caused, mode)
    assert str(_RETRY_ADVICE[mode]) not in sentence
