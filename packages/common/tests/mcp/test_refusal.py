"""`refusal_code` reads the code from the refusal envelope."""

from __future__ import annotations

import logging
from enum import Enum
from typing import Annotated, Any, Literal, Union

import pytest
from common.apis.v2_problem import v2_problem
from common.mcp import refusal as refusal_module
from common.mcp.echoed_text import MAX_DETAIL_CHARS, MAX_LABEL_CHARS
from common.mcp.meta_keys import REFUSAL_META_KEY
from common.mcp.refusal import (
    RefusalEnvelope,
    RetryMode,
    detail_sentence,
    internal_error_message,
    log_unexpected_error,
    refusal_code,
    relayed_problem,
    render_validation_errors_without_input,
    shape_mismatch_detail,
)
from common.mcp.refusal_result import refusal_result
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError
from testkit import v2_contract


@pytest.mark.parametrize(
    ("structured", "code"),
    [
        ({"code": "not_found", "retry_mode": "do_not_retry"}, "not_found"),
        ({"error": "write_refused", "retry": "do_not_retry"}, None),
        ({"type": "Column", "children": []}, None),
        ({"code": ""}, None),
        ({}, None),
        (None, None),
    ],
    ids=["code", "error-field", "no-code", "empty-code", "empty", "none"],
)
def test_refusal_code_reads_the_code_field(
    structured: dict[str, Any] | None, code: str | None
) -> None:
    assert refusal_code(structured) == code


def test_an_unexpected_error_is_logged_with_the_trace_id_and_the_reply_text_has_none(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    trace_id = "0af7651916cd43dd8448eb211c80319c"
    monkeypatch.setattr(refusal_module, "current_trace_id", lambda: trace_id)
    logger = logging.getLogger("test_refusal")

    with caplog.at_level(logging.ERROR, logger=logger.name):
        try:
            raise RuntimeError("secret")
        except RuntimeError:
            log_unexpected_error(logger, "a tool")

    [record] = [r for r in caplog.records if r.name == logger.name]
    assert f"trace_id={trace_id}" in record.getMessage()
    assert record.exc_info is not None
    reply = internal_error_message(subject="a tool")
    assert reply.startswith("a tool failed on the server")
    assert "trace" not in reply.lower()


@pytest.mark.parametrize(
    ("detail", "sentence"),
    [
        ("the frame was not found", "The frame was not found."),
        (
            "frame_ref names ops_1 without its content_version",
            "frame_ref names ops_1 without its content_version.",
        ),
        ("frame_ref.spec_id must be a valid id.", "frame_ref.spec_id must be a valid id."),
        ("  unknown role  ", "Unknown role."),
        ("Already a sentence!", "Already a sentence!"),
        ("", ""),
    ],
    ids=["fragment", "argument-name", "dotted-argument", "padded", "sentence", "empty"],
)
def test_detail_sentence_capitalises_all_but_an_identifier(detail: str, sentence: str) -> None:
    assert detail_sentence(detail) == sentence


def test_refusal_result_carries_the_message_as_text_and_the_envelope_in_meta() -> None:
    result = refusal_result(
        RefusalEnvelope(
            code="op_spec_invalid",
            retry_mode=RetryMode.CORRECT_AND_RETRY,
            message="m",
            fix={"k": 1},
        )
    )

    assert result.is_error is True
    assert [block.text for block in result.content] == ["m"]
    assert result.structured_content == {
        "code": "op_spec_invalid",
        "retry_mode": "correct_and_retry",
        "message": "m",
        "fix": {"k": 1},
    }
    assert result.meta == {
        REFUSAL_META_KEY: {
            "code": "op_spec_invalid",
            "retry_mode": "correct_and_retry",
            "fix": {"k": 1},
        }
    }


def test_refusal_result_adds_the_wait_the_upstream_code_and_the_preamble_from_its_arguments() -> (
    None
):
    result = refusal_result(
        RefusalEnvelope(
            code="upstream_error",
            retry_mode=RetryMode.RETRY_AFTER_DELAY,
            message="m",
            fix={},
            retry_after_s=2.5,
            upstream_code="u_1",
        ),
        preamble="Resolved two of three.",
        structured_extra={"capability_version": "v2"},
    )

    assert result.content[0].text == "Resolved two of three.\n\nm"
    assert list(result.structured_content) == [
        "code",
        "retry_mode",
        "message",
        "fix",
        "retry_after_s",
        "upstream_code",
        "capability_version",
    ]
    assert result.structured_content["retry_after_s"] == 2.5
    assert result.structured_content["upstream_code"] == "u_1"
    assert result.meta == {
        REFUSAL_META_KEY: {
            "code": "upstream_error",
            "upstream_code": "u_1",
            "retry_mode": "retry_after_delay",
            "fix": {},
            "retry_after_s": 2.5,
        }
    }


def test_refusal_result_adds_meta_extra_to_the_refusal_entry() -> None:
    result = refusal_result(
        RefusalEnvelope(
            code="over_ceiling",
            retry_mode=RetryMode.DO_NOT_RETRY,
            message="m",
            fix={},
            upstream_code="u_1",
        ),
        meta_extra={"detail": "d", "limit_name": "MAX"},
    )

    assert result.meta == {
        REFUSAL_META_KEY: {
            "code": "over_ceiling",
            "upstream_code": "u_1",
            "retry_mode": "do_not_retry",
            "fix": {},
            "detail": "d",
            "limit_name": "MAX",
        }
    }


def test_refusal_result_structured_content_replaces_the_envelope_but_not_the_text() -> None:
    view = {"kind": "view", "n": 1}

    result = refusal_result(
        RefusalEnvelope(
            code="over_ceiling",
            retry_mode=RetryMode.RETRY_AFTER_DELAY,
            message="m",
            fix={},
            retry_after_s=4.0,
        ),
        structured_content=view,
    )

    assert result.structured_content == view
    assert result.content[0].text == "m"
    assert result.meta[REFUSAL_META_KEY]["retry_after_s"] == 4.0


def test_refusal_result_refuses_both_structured_content_and_structured_extra() -> None:
    with pytest.raises(ValueError, match="structured_content or structured_extra"):
        refusal_result(
            RefusalEnvelope(code="c", retry_mode=RetryMode.DO_NOT_RETRY, message="m", fix={}),
            structured_content={},
            structured_extra={},
        )


class _Circle(BaseModel):
    kind: Literal["circle"]
    radius: float
    labels: dict[str, int] = {}


class _Square(BaseModel):
    kind: Literal["square"]
    side: float


class _Entry(BaseModel):
    name: str
    count: int
    flag: bool
    ratio: float
    tags: list[int]
    nested: dict[str, int]
    by_number: dict[int, str] = {}
    pair: tuple[int, _Circle] = (0, _Circle(kind="circle", radius=1))
    shape: Annotated[_Circle | _Square, Field(discriminator="kind")] = _Circle(
        kind="circle", radius=1
    )


_LINK = "https://example.org/secret-link"
_VALID = {
    "name": "n",
    "count": 1,
    "flag": True,
    "ratio": 1.0,
    "tags": [1],
    "nested": {"a": 1},
}


def _pairs(payload: dict[str, Any]) -> list[tuple[str, str]]:
    with pytest.raises(ValidationError) as exc_info:
        _Entry.model_validate(payload)
    rendered = render_validation_errors_without_input(exc_info.value, _Entry)
    assert _LINK not in rendered
    assert "errors.pydantic.dev" not in rendered
    return [tuple(pair.split(": ", 1)) for pair in rendered.split("; ")]  # type: ignore[misc]


def _locations(payload: dict[str, Any]) -> list[str]:
    return [location for location, _ in _pairs(payload)]


def test_render_validation_errors_names_the_failing_field() -> None:
    assert _locations({**_VALID, "count": _LINK, "unknown": _LINK}) == ["count"]


@pytest.mark.parametrize(
    ("override", "location"),
    [
        pytest.param({"nested": {_LINK: "x"}}, "nested.<key>", id="str-key"),
        pytest.param({"by_number": {1234: 5}}, "by_number.<key>", id="int-key"),
        pytest.param({"nested": {"[" + _LINK: "x"}}, "nested.<key>", id="bracket-key"),
        pytest.param({"by_number": {_LINK: "x"}}, "by_number.<key>.[key]", id="key-marker"),
        pytest.param({"tags": [1, _LINK]}, "tags.1", id="list-index"),
        pytest.param(
            {"pair": [1, {"kind": "circle", "radius": _LINK}]}, "pair.1.radius", id="tuple"
        ),
        pytest.param(
            {"shape": {"kind": "circle", "radius": 1, "labels": {_LINK: "x"}}},
            "shape.circle.labels.<key>",
            id="union-member-key",
        ),
        pytest.param({"shape": {"kind": "square", "side": _LINK}}, "shape.square.side", id="tag"),
    ],
)
def test_render_validation_errors_renders_a_location_by_the_model_and_no_key(
    override: dict[str, Any], location: str
) -> None:
    assert location in _locations({**_VALID, **override})


def test_render_validation_errors_names_no_tag_of_a_discriminated_union() -> None:
    pairs = _pairs({**_VALID, "shape": {"kind": _LINK}})

    assert pairs == [("shape", pairs[0][1])]
    assert pairs[0][1].startswith("union_tag_invalid")


def test_render_validation_errors_names_the_type_of_a_validator_error_not_its_text() -> None:
    class _Checked(BaseModel):
        link: str

        @field_validator("link")
        @classmethod
        def check(cls, value: str) -> str:
            raise ValueError(f"bad link {value}")

    with pytest.raises(ValidationError) as exc_info:
        _Checked.model_validate({"link": _LINK})

    rendered = render_validation_errors_without_input(exc_info.value, _Checked)

    assert rendered == "link: value_error"


def test_a_custom_error_that_reuses_a_known_type_name_puts_none_of_its_ctx_in() -> None:
    class _Checked(BaseModel):
        link: str

        @field_validator("link")
        @classmethod
        def check(cls, value: str) -> str:
            raise PydanticCustomError(
                "greater_than", "Input should be greater than {gt}", {"gt": value}
            )

    with pytest.raises(ValidationError) as exc_info:
        _Checked.model_validate({"link": _LINK})

    assert render_validation_errors_without_input(exc_info.value, _Checked) == (
        "link: greater_than"
    )


class _A(BaseModel):
    x: int


class _Color(Enum):
    RED = "red"


class _Probe(BaseModel):
    lit: Literal["x", "y"] | int = 0
    enu: _Color | int = 0
    con: Annotated[str, StringConstraints(min_length=2)] | int = 0
    dic: dict[str, Any] | int = 0
    p: int | str
    q: list[int] | dict[str, int]
    rooted: RootModel[list[_A]] | None = None
    renamed: int = Field(validation_alias="other")
    choice: int = Field(validation_alias=AliasChoices("first", "second"))


@pytest.mark.parametrize(
    ("payload", "location"),
    [
        pytest.param({"p": None}, "p.int", id="union-type"),
        pytest.param({"lit": object()}, "lit.literal['x','y']", id="union-literal"),
        pytest.param({"enu": object()}, "enu.enum[_Color]", id="union-enum"),
        pytest.param({"con": object()}, "con.constrained-str", id="union-constrained-str"),
        pytest.param({"dic": object()}, "dic.dict[str,any]", id="union-any-dict"),
        pytest.param({"q": ["x"]}, "q.list[int].0", id="union-list"),
        pytest.param({"q": {_LINK: "x"}}, "q.dict[str,int].<key>", id="union-dict-key"),
        pytest.param({"rooted": [{"x": "a"}]}, "rooted.0.x", id="root-model"),
        pytest.param({"other": "a"}, "other", id="validation-alias"),
        pytest.param({"second": "a"}, "second", id="alias-choice"),
    ],
)
def test_render_validation_errors_follows_union_types_root_models_and_aliases(
    payload: dict[str, Any], location: str
) -> None:
    valid = {"p": 1, "q": [1], "other": 1}
    with pytest.raises(ValidationError) as exc_info:
        _Probe.model_validate({**valid, **payload})

    rendered = render_validation_errors_without_input(exc_info.value, _Probe)

    assert _LINK not in rendered
    assert location in [pair.split(": ")[0] for pair in rendered.split("; ")]


class _Foreign:
    """A type pydantic can validate only with `arbitrary_types_allowed`."""


class _Leaf(BaseModel):
    v: int


class _Awkward(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    x: _Foreign | int = 0
    y: _Foreign | dict[str, _Leaf] = {}


class _Node(RootModel[Union["_Node", list[int]]]):
    pass


class _Holder(BaseModel):
    node: _Node


class _Pathed(BaseModel):
    f: int = Field(validation_alias=AliasPath("outer", 0, "inner"))


def _render(model: type[BaseModel], payload: Any) -> list[str]:
    with pytest.raises(ValidationError) as exc_info:
        model.model_validate(payload)
    rendered = render_validation_errors_without_input(exc_info.value, model)
    assert _LINK not in rendered
    return [pair.split(": ")[0] for pair in rendered.split("; ")]


def test_a_union_with_a_type_pydantic_cannot_build_a_schema_for_still_renders() -> None:
    assert "x.<key>" in _render(_Awkward, {"x": "a"})


def test_a_root_model_that_contains_itself_renders_without_recursing() -> None:
    assert "node.<key>" in _render(_Holder, {"node": "x"})


def test_a_part_that_names_no_union_member_does_not_step_into_a_mapping_value() -> None:
    # The `dict[str, _Leaf]` member's keys and `_Leaf`'s fields share the name `v`.
    assert "y.<key>.<key>.<key>" in _render(_Awkward, {"y": {"v": {"v": "z"}}})


def test_an_alias_path_renders_its_steps_and_then_the_field() -> None:
    assert _render(_Pathed, {"outer": [{"inner": "z"}]}) == ["outer.0.inner"]


def test_an_error_with_no_location_renders_without_a_prefix() -> None:
    class _Whole(BaseModel):
        x: int = 0

        @model_validator(mode="after")
        def check(self) -> _Whole:
            raise ValueError(_LINK)

    with pytest.raises(ValidationError) as exc_info:
        _Whole.model_validate({})

    assert render_validation_errors_without_input(exc_info.value, _Whole) == "value_error"


class _Entries(BaseModel):
    entries: list[_Entry]


def test_render_validation_errors_past_the_cap_count_them_and_name_their_types() -> None:
    # `_Entry` has 6 required fields, so four empty entries fail 24, past the cap of
    # 20: no field is named and none is said to be the rest.
    with pytest.raises(ValidationError) as exc_info:
        _Entries.model_validate({"entries": [{}] * 4})

    rendered = render_validation_errors_without_input(exc_info.value, _Entries)

    assert rendered == "24 errors, of type missing"


def test_render_validation_errors_up_to_the_cap_names_each() -> None:
    with pytest.raises(ValidationError) as exc_info:
        _Entry.model_validate({})

    rendered = render_validation_errors_without_input(exc_info.value, _Entry)

    assert rendered.split("; ") == [
        "name: missing",
        "count: missing",
        "flag: missing",
        "ratio: missing",
        "tags: missing",
        "nested: missing",
    ]


@pytest.mark.parametrize("key", ["retry_after_s", "upstream_code", "message"])
def test_refusal_result_refuses_a_structured_extra_that_overwrites_the_envelope(key: str) -> None:
    with pytest.raises(ValueError, match="structured_extra"):
        refusal_result(
            RefusalEnvelope(code="c", retry_mode=RetryMode.DO_NOT_RETRY, message="m", fix={}),
            structured_extra={key: "other"},
        )


@pytest.mark.parametrize("key", ["code", "upstream_code", "retry_mode", "fix", "retry_after_s"])
def test_refusal_result_refuses_a_meta_extra_that_overwrites_the_envelope(key: str) -> None:
    with pytest.raises(ValueError, match="meta_extra"):
        refusal_result(
            RefusalEnvelope(code="c", retry_mode=RetryMode.DO_NOT_RETRY, message="m", fix={}),
            meta_extra={key: "other"},
        )


@pytest.mark.parametrize("model", [_Entries, None], ids=["model", "no-model"])
@pytest.mark.parametrize(
    ("payload", "said"),
    [
        pytest.param(
            {"entries": [{"name": "a", "count": 1, "flag": True, "ratio": 0.5, "tags": []}]},
            "1 field in the mint response did not match the shape this service expects",
            id="one",
        ),
        pytest.param(
            {"entries": [{}] * 4},
            "24 fields in the mint response did not match the shape this service expects",
            id="many",
        ),
    ],
)
def test_a_shape_mismatch_states_a_count_and_logs_the_field_paths(
    payload: dict[str, Any],
    said: str,
    model: type[BaseModel] | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The field paths concern the upstream response, so the detail a caller reads
    counts them and the log keeps them, with or without the model to render them."""
    with pytest.raises(ValidationError) as exc_info:
        _Entries.model_validate(payload)

    with caplog.at_level(logging.WARNING, logger="common.mcp.refusal"):
        detail = shape_mismatch_detail("mint response", exc_info.value, model)

    assert detail == said
    assert "entries.0.nested: missing" in caplog.text


_CUT = "...(truncated)"


@pytest.mark.parametrize(
    ("code", "action", "relayed"),
    [
        ("unauthenticated", "fix", "stop"),
        ("invalid_api_key", "fix", "stop"),
        ("scope_too_broad", "fix", "fix"),
        ("rate_limited", "retry", "retry"),
        ("forbidden", "stop", "stop"),
    ],
)
def test_a_relayed_problem_asks_for_no_correction_of_a_refused_credential(
    code: str, action: str, relayed: str
) -> None:
    problem = v2_problem(v2_contract.problem(code, action=action))

    assert problem is not None
    assert relayed_problem(problem).action == relayed


@pytest.mark.parametrize(
    ("code", "wait", "relayed"),
    [
        ("rate_limited", 30, "retry"),
        ("rate_limited", 76_523, "stop"),
        ("service_unavailable", 3_600, "stop"),
        ("service_unavailable", None, "retry"),
        # Minutes before midnight the allowance is as spent as at noon.
        ("allowance_exhausted", 120, "stop"),
    ],
)
def test_a_relayed_retry_that_outlasts_the_turn_is_a_stop(
    code: str, wait: int | None, relayed: str
) -> None:
    named = {} if wait is None else {"retry_after": wait}
    problem = v2_problem(v2_contract.problem(code, action="retry", **named))

    assert problem is not None
    assert relayed_problem(problem).action == relayed


def test_a_build_too_large_for_an_anonymous_caller_still_asks_for_a_narrower_one() -> None:
    """The body `dfo_apis.datasets.doors.worker.v2_jobs.limit_problem` answers."""
    problem = v2_problem(
        v2_contract.problem(
            "unauthenticated",
            cause="build_over_anonymous_cap",
            params={"rows_estimated": 120_000, "cap": 100_000},
            detail="A build over 100,000 rows or 40 source requests needs a signed-in "
            "caller. Sign in, or post a narrower definition.",
            next=[
                {"method": "POST", "href": "/v2/datasets", "body_schema": "DatasetCreateRequest"}
            ],
        )
    )

    assert problem is not None
    assert relayed_problem(problem).action == "fix"


# dfo-apis' own words for two refusals a corrected call gets past, each ending in what to
# change: `dfo_data_tools.materialise.facets.facets` and `dfo_apis.v2.derive`.
_SCOPE_TOO_BROAD = (
    "the request's entity-scope groups would probe 48000 stat_var/entity pairs, over the cap "
    "of 20000; a member that binds no place counts every place where it holds data, so name "
    "the places to cover or request fewer members"
)
_KEYS = "provider, recipient, sector, flow_type, finance_type, aid_type, channel, modality, unit"
_ROLE_AMBIGUOUS = (
    f"health has the key columns {_KEYS} and education has {_KEYS}, variable. A compare "
    "matches sides with the same key columns."
)


@pytest.mark.parametrize(
    ("code", "cause", "detail"),
    [
        ("scope_too_broad", None, _SCOPE_TOO_BROAD),
        ("derive_step_invalid", "role_ambiguous", _ROLE_AMBIGUOUS),
    ],
)
def test_a_relayed_detail_keeps_the_instruction_it_ends_in(
    code: str, cause: str | None, detail: str
) -> None:
    members = {} if cause is None else {"cause": cause}
    problem = v2_problem(v2_contract.problem(code, detail=detail, **members))

    assert len(detail) > MAX_LABEL_CHARS
    assert problem is not None
    assert relayed_problem(problem).detail == f"«{detail}»"


def test_a_relayed_problem_caps_its_detail_and_its_labels_apart() -> None:
    offered = {"relation": "edit", "label": "x" * 5_000, "ask": {"question": "y" * 5_000}}
    # The second alternative is outside the contract, which relaying leaves as it is.
    problem = v2_problem(
        {
            "type": "about:blank",
            "status": 422,
            "code": "binding_invalid",
            "action": "fix",
            "detail": "z»\n" * 5_000,
            "alternatives": [offered, {"relation": "ask"}],
        }
    )

    assert problem is not None
    relayed = relayed_problem(problem)

    assert relayed.detail == f"«{'z' * MAX_DETAIL_CHARS}{_CUT}»"
    assert relayed.alternatives == (
        {**offered, "label": f"«{'x' * MAX_LABEL_CHARS}{_CUT}»"},
        {"relation": "ask"},
    )
