"""What a planner request is made of, measured offline for `test_context_budget.py` and `just
context-baseline`.

Composition records bound a request's size, and the canonical forms its stability: Gemini's implicit
caching saves only while the system instruction and tool declarations stay byte-identical.
`plan_record` and `field_limits_record` build the largest legal plans.

Sizes are in characters, which need no tokenizer and move only when the request text moves, as a
checked-in baseline requires. No agent relays into a planner request, so the relay bucket stays
empty.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from google.genai import types
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import (
    MAX_DECISION_DESCRIPTION_CHARS,
    MAX_DECISION_OPTIONS,
    MAX_DECISION_RATIONALE_CHARS,
    MAX_OPTION_CHARS,
    Decision,
    DecisionFixes,
    ResolvedBy,
)
from harness.plan.model.requirements import (
    MAX_ACROSS_WORDS,
    MAX_MEASURE_CHARS,
    MAX_PLAN_DECISIONS,
    MAX_PREDICATES,
    MAX_SOURCE_CHARS,
    AggregateRequirement,
    ComparisonRequirement,
    DatasetRequirement,
    Entity,
    FilterRequirement,
    GrowthRequirement,
    JoinRequirement,
    QuotientRequirement,
    RankRequirement,
    RequirementSide,
    ShareOfRequirement,
    Unit,
)
from harness.plan.model.text import MAX_QUESTION_CHARS
from harness.plan.terms.records import (
    MAX_ENTITIES,
    MAX_ENTITY_NAME_CHARS,
    MAX_ENTITY_ROLE_CHARS,
    DenominatorScope,
    EntityIn,
    GroupBy,
    Period,
    RankAmong,
    RankDirection,
    Reduction,
)
from pydantic import BaseModel

# The fence marker a relaying agent framework puts around another agent's quoted turn.
RELAY_MARKER = "<<<BEGIN_QUOTED_AGENT_CONTENT>>>"

# The preamble of a relayed event has the markers but no author tag. Its bucket is separate because
# it grows with the count of relays, not with what an agent said.
_UNTAGGED = "untagged"
_RELAY_AUTHOR = re.compile(r"^\[([^\]]+)\]")

# Each relaying agent gets its bucket, so a fix to one author's relay cannot hide that another's is
# unmoved.
RELAY_BUCKET = "text(fenced-relay)"
RELAY_BUCKET_PREFIX = RELAY_BUCKET + ":"

# The opening words of the planner's brief. Spelled out, since importing them would hide that the
# text moved.
BRIEF_MARKER = "Question: "
BRIEF_BUCKET = "text(planner-brief)"


class ModelRequest(BaseModel):
    """One request the planner hands the genai client: the model, the
    contents and the config, the three arguments of `generate_content_stream`."""

    model: str
    contents: list[types.Content]
    config: types.GenerateContentConfig


def _json_chars(value: Any) -> int:
    return len(json.dumps(value, default=str, separators=(",", ":")))


def _system_instruction_chars(config: Any) -> int:
    instruction = getattr(config, "system_instruction", None)
    if instruction is None:
        return 0
    parts = getattr(instruction, "parts", None)
    if parts:
        return sum(len(part.text or "") for part in parts)
    return len(str(instruction))


def _compact(value: Any) -> str:
    return json.dumps(value, default=str, sort_keys=True, separators=(",", ":"))


def _declaration_chars(declaration: Any) -> int:
    return len(json.dumps(declaration.model_dump(exclude_none=True), default=str))


def _declarations(config: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = [
        {"name": declaration.name, "chars": _declaration_chars(declaration)}
        for tool in getattr(config, "tools", None) or []
        for declaration in getattr(tool, "function_declarations", None) or []
    ]
    return sorted(found, key=lambda item: (-item["chars"], item["name"]))


def _part_bucket(part: Any) -> tuple[str, str | None]:
    """The bucket a part falls in, and the relayed agent if it is a relay. A thought part also has
    `.text`, and a relayed part is text, so both are tested before plain text.
    """
    if part.function_call is not None:
        return f"functionCall:{part.function_call.name}", None
    if part.function_response is not None:
        return f"functionResponse:{part.function_response.name}", None
    text = part.text
    if text is None:
        return "other", None
    if part.thought:
        return "thought", None
    if RELAY_MARKER in text:
        match = _RELAY_AUTHOR.match(text)
        author = match.group(1) if match else _UNTAGGED
        return f"{RELAY_BUCKET_PREFIX}{author}", author
    return (BRIEF_BUCKET, None) if text.startswith(BRIEF_MARKER) else ("text", None)


def _part_chars(part: Any) -> int:
    if part.function_call is not None:
        call = part.function_call
        return _json_chars({"name": call.name, "args": call.args})
    if part.function_response is not None:
        response = part.function_response
        return _json_chars({"name": response.name, "response": response.response})
    if part.text is not None:
        return len(part.text)
    return len(str(part))


def contents_composition(contents: list[Any]) -> dict[str, Any]:
    buckets: dict[str, dict[str, int]] = {}
    total = 0
    for content in contents or []:
        for part in content.parts or []:
            bucket, _author = _part_bucket(part)
            chars = _part_chars(part)
            total += chars
            entry = buckets.setdefault(bucket, {"count": 0, "chars": 0})
            entry["count"] += 1
            entry["chars"] += chars
    return {
        "total_chars": total,
        "buckets": [
            {"bucket": name, "count": entry["count"], "chars": entry["chars"]}
            for name, entry in sorted(
                buckets.items(), key=lambda item: (-item[1]["chars"], item[0])
            )
        ],
    }


def compose(llm_request: Any, *, agent: str, scenario: str, call_index: int) -> dict[str, Any]:
    """One request's composition record, as the baseline stores it. `total_chars` is the serialised
    request, so a segment that grows while another shrinks still shows.
    """
    config = llm_request.config
    declarations = _declarations(config)
    contents = contents_composition(llm_request.contents)
    return {
        "agent": agent,
        "scenario": scenario,
        "call_index": call_index,
        "total_chars": len(llm_request.model_dump_json(exclude_none=True)),
        "system_instruction_chars": _system_instruction_chars(config),
        "declaration_total_chars": sum(item["chars"] for item in declarations),
        "declarations": declarations,
        "contents": contents,
    }


def prefix_key(model: str, config: types.GenerateContentConfig) -> str | None:
    if config.system_instruction is None and not config.tools:
        return None
    payload = {
        "model": model,
        "system_instruction": config.system_instruction,
        "tools": config.tools,
        "tool_config": config.tool_config,
    }
    canonical = json.dumps(payload, sort_keys=True, default=_jsonable)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _jsonable(value: Any) -> Any:
    return value.model_dump(mode="json", exclude_none=True)


def system_instruction_text(llm_request: Any) -> str:
    instruction = getattr(llm_request.config, "system_instruction", None)
    if instruction is None:
        return ""
    parts = getattr(instruction, "parts", None)
    if parts:
        return "\n".join(part.text or "" for part in parts)
    return str(instruction)


def contents_leading(llm_request: Any) -> tuple[str, ...]:
    return tuple(
        _compact(content.model_dump(exclude_none=True)) for content in llm_request.contents
    )


def relay_buckets(record: dict[str, Any]) -> dict[str, int]:
    found: dict[str, int] = {}
    for entry in record["contents"]["buckets"]:
        if entry["bucket"].startswith(RELAY_BUCKET_PREFIX):
            found[entry["bucket"][len(RELAY_BUCKET_PREFIX) :]] = entry["chars"]
    return found


def bucket_chars(record: dict[str, Any], bucket: str) -> int:
    for entry in record["contents"]["buckets"]:
        if entry["bucket"] == bucket:
            return entry["chars"]
    return 0


# The largest legal plan: `Plan` limits every field, and the record as a whole
# (`MAX_PLAN_RECORD_CHARS`).

# One code point outside the basic plane, which `json.dumps` escapes as twelve characters and `Plan`
# counts as one, so it exposes a size count that escapes.
ASTRAL_CHAR = "\U0001f600"


def padded(prefix: str, length: int, filler: str) -> str:
    """`prefix` followed by `filler`, exactly `length` code points long. The prefix keeps strings a
    plan needs unique distinct at their limit.
    """
    return (prefix + filler * length)[:length]


def record_chars(record: dict[str, Any]) -> int:
    return len(json.dumps(record, separators=(",", ":"), ensure_ascii=False))


def field_limits_record() -> dict[str, Any]:
    """The record of a plan with every field at its limit, dumped.

    Each decision and requirement validates alone. The plan does not: it serialises to far more than
    `MAX_PLAN_RECORD_CHARS`, and `Plan` refuses it for that alone.
    """
    slots = tuple(f"slot_{index:02d}" for index in range(MAX_PLAN_DECISIONS))
    role = ASTRAL_CHAR * MAX_ENTITY_ROLE_CHARS
    across = tuple(
        padded(f"across{index}", MAX_ENTITY_ROLE_CHARS, ASTRAL_CHAR)
        for index in range(MAX_ACROSS_WORDS)
    )
    entities = tuple(
        Entity(name=padded(f"{index:02d}", MAX_ENTITY_NAME_CHARS, ASTRAL_CHAR), role=role)
        for index in range(MAX_ENTITIES)
    )
    names = tuple(entity.name for entity in entities)
    measure = ASTRAL_CHAR * MAX_MEASURE_CHARS
    # Each `entity_in` lists every name under a different role, since `FilterRequirement` refuses a
    # repeated predicate whatever the order of its names. `entity_in` is the largest of the three
    # kinds.
    predicates = tuple(
        EntityIn(names=names, role=padded(f"{index}", MAX_ENTITY_ROLE_CHARS, ASTRAL_CHAR))
        for index in range(MAX_PREDICATES)
    )
    fixes = DecisionFixes(
        entities=entities,
        across=across,
        measure=measure,
        group_by=(GroupBy.PERIOD, GroupBy.ENTITY),
        predicates=predicates,
        reduction=Reduction.SUM,
        among=RankAmong.POPULATION,
        axis=role,
        denominator_scope=DenominatorScope.POOLED,
    )
    decisions = []
    for index, slot in enumerate(slots):
        options = tuple(
            padded(f"{index:02d}{option:02d}", MAX_OPTION_CHARS, "o")
            for option in range(MAX_DECISION_OPTIONS)
        )
        decisions.append(
            Decision(
                slot=slot,
                description="d" * MAX_DECISION_DESCRIPTION_CHARS,
                options=options,
                chosen=options[0],
                resolved_by=ResolvedBy.PLANNER_DEFAULT,
                rationale="r" * MAX_DECISION_RATIONALE_CHARS,
                fixes=fixes,
            )
        )
    requirements: list[Any] = [
        DatasetRequirement(
            id=f"dataset_{index}",
            decision_ids=slots,
            measure=measure,
            entities=entities,
            across=across,
            period=Period(start=2015, end=2024),
            unit=Unit(currency="USD", prices="current"),
            source="s" * MAX_SOURCE_CHARS,
        )
        for index in range(8)
    ]
    requirements += [
        FilterRequirement(
            id=f"filter_{index}",
            decision_ids=slots,
            input_id=f"dataset_{index % 8}",
            predicates=predicates,
        )
        for index in range(9)
    ]
    requirements += [
        AggregateRequirement(
            id="totals",
            decision_ids=slots,
            input_id="dataset_0",
            reduction=Reduction.SUM,
            group_by=(GroupBy.PERIOD, GroupBy.ENTITY),
        ),
        GrowthRequirement(
            id="growth", decision_ids=slots, input_id="totals", window_start=2016, window_end=2020
        ),
        RankRequirement(
            id="rank",
            decision_ids=slots,
            input_id="dataset_1",
            direction=RankDirection.HIGHEST_FIRST,
            among=RankAmong.POPULATION,
            axis=role,
            reduction=Reduction.SUM,
        ),
        ShareOfRequirement(
            id="share",
            decision_ids=slots,
            numerator=RequirementSide(input_id="totals", entity=names[0]),
            denominator=RequirementSide(input_id="filter_0", entity=names[0]),
            axis=role,
            denominator_scope=DenominatorScope.POOLED,
        ),
        QuotientRequirement(
            id="quotient",
            decision_ids=slots,
            numerator=RequirementSide(input_id="totals", entity=names[2]),
            denominator=RequirementSide(input_id="filter_4", entity=names[2]),
            axis=role,
            denominator_axis=role,
        ),
        ComparisonRequirement(
            id="comparison",
            decision_ids=slots,
            minuend=RequirementSide(input_id="filter_1", entity=names[1]),
            subtrahend=RequirementSide(input_id="totals", entity=names[1]),
        ),
        JoinRequirement(id="joined", decision_ids=slots, left_id="filter_2", right_id="filter_3"),
    ]
    return {
        "question": "q" * MAX_QUESTION_CHARS,
        "answer_mode": AnswerMode.COMPUTED.value,
        "decisions": [decision.model_dump(mode="json") for decision in decisions],
        "evidence_requirements": [
            requirement.model_dump(mode="json") for requirement in requirements
        ],
    }


def plan_record(
    chars: int | None = None, *, options: int = 2, cites_all: bool = False
) -> dict[str, Any]:
    """The model-authored part of a plan with every kind of requirement, dumped. Requirement `i`
    cites decision `i`, or every decision when `cites_all`.

    With `chars`, the record serialises to exactly that many characters (`record_chars`), padded in
    the escaping worst case.
    """
    slots = tuple(f"slot_{index:02d}" for index in range(MAX_PLAN_DECISIONS))
    option_names = tuple(f"o{option}" for option in range(options))
    decisions = [
        Decision(
            slot=slot,
            description="d",
            options=option_names,
            chosen=option_names[0],
            resolved_by=ResolvedBy.PLANNER_DEFAULT,
            rationale="r",
        )
        for index, slot in enumerate(slots)
    ]

    def cites(index: int) -> tuple[str, ...]:
        return slots if cites_all else (slots[index],)

    entity = Entity(name="Kenya", role="debtor")
    requirements: list[Any] = [
        DatasetRequirement(
            id=f"dataset_{index}",
            decision_ids=cites(index),
            measure="external debt service paid",
            entities=[entity],
            period=Period(start=2015, end=2024),
        )
        for index in range(8)
    ]
    requirements += [
        FilterRequirement(
            id=f"filter_{index}",
            decision_ids=cites(8 + index),
            input_id=f"dataset_{index % 8}",
            predicates=(EntityIn(names=("Kenya",)),),
        )
        for index in range(9)
    ]
    requirements += [
        AggregateRequirement(
            id="totals",
            decision_ids=cites(17),
            input_id="dataset_0",
            reduction=Reduction.SUM,
            group_by=(GroupBy.PERIOD,),
        ),
        GrowthRequirement(
            id="growth",
            decision_ids=cites(18),
            input_id="totals",
            window_start=2016,
            window_end=2020,
        ),
        RankRequirement(
            id="rank",
            decision_ids=cites(19),
            input_id="dataset_1",
            direction=RankDirection.HIGHEST_FIRST,
            among=RankAmong.POPULATION,
            reduction=Reduction.SUM,
            per_period=True,
        ),
        ShareOfRequirement(
            id="share",
            decision_ids=cites(20),
            numerator=RequirementSide(input_id="totals"),
            denominator=RequirementSide(input_id="filter_0"),
        ),
        QuotientRequirement(
            id="quotient",
            decision_ids=cites(21),
            numerator=RequirementSide(input_id="totals"),
            denominator=RequirementSide(input_id="filter_4"),
        ),
        ComparisonRequirement(
            id="comparison",
            decision_ids=cites(22),
            minuend=RequirementSide(input_id="filter_1"),
            subtrahend=RequirementSide(input_id="totals"),
        ),
        JoinRequirement(
            id="joined", decision_ids=cites(23), left_id="filter_2", right_id="filter_3"
        ),
    ]
    record: dict[str, Any] = {
        "question": "q",
        "answer_mode": AnswerMode.COMPUTED.value,
        "decisions": [decision.model_dump(mode="json") for decision in decisions],
        "evidence_requirements": [
            requirement.model_dump(mode="json") for requirement in requirements
        ],
    }
    if chars is None:
        return record
    return _padded_to(record, chars)


def _padded_to(record: dict[str, Any], chars: int) -> dict[str, Any]:
    if record_chars(record) > chars:
        raise ValueError(f"the smallest plan of this shape is {record_chars(record)} characters")

    def with_names(code_points: int) -> dict[str, Any]:
        grown = json.loads(json.dumps(record))
        names = [
            padded(
                f"{index:02d}",
                min(MAX_ENTITY_NAME_CHARS, code_points - MAX_ENTITY_NAME_CHARS * index),
                ASTRAL_CHAR,
            )
            for index in range(-(-code_points // MAX_ENTITY_NAME_CHARS))
        ]
        grown["evidence_requirements"][0]["entities"] += [
            {"name": name, "role": "debtor"} for name in names if name
        ]
        return grown

    low, high = 0, MAX_ENTITIES * MAX_ENTITY_NAME_CHARS
    while low < high:
        middle = (low + high + 1) // 2
        if record_chars(with_names(middle)) <= chars:
            low = middle
        else:
            high = middle - 1
    grown = with_names(low)
    grown["question"] += "x" * (chars - record_chars(grown))
    assert record_chars(grown) == chars
    return grown


BOUNDING_PATTERNS = {
    r"^[a-z][a-z0-9_]{0,63}$": 64,
    r"^spec_[0-9a-f]{32}$": 37,
    r"^[A-Z]{3}$": 3,
}


def unbounded_paths(schema: dict[str, Any], definitions: dict[str, Any], where: str) -> list[str]:
    """The places under `schema` where a string, an array or a map has no bound. A map is always
    listed, since nothing here bounds its keys.
    """
    found: list[str] = []

    def visit(node: Any, path: str, seen: frozenset[str]) -> None:
        if not isinstance(node, dict):
            return
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            if name not in seen:
                visit(definitions[name], f"{path}<{name}>", seen | {name})
            return
        kind = node.get("type")
        if kind == "string" and not (
            "maxLength" in node
            or "enum" in node
            or "const" in node
            or node.get("pattern") in BOUNDING_PATTERNS
        ):
            found.append(f"{path}: a string with no maxLength")
        if kind == "array" and "maxItems" not in node:
            found.append(f"{path}: an array with no maxItems")
        if kind == "object" and node.get("additionalProperties") not in (None, False):
            found.append(f"{path}: an object whose keys are unbounded")
        for name, child in (node.get("properties") or {}).items():
            visit(child, f"{path}.{name}", seen)
        for key in ("items", "additionalProperties"):
            visit(node.get(key), f"{path}[]", seen)
        for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
            for child in node.get(key) or []:
                visit(child, path, seen)

    visit(schema, where, frozenset())
    return found
