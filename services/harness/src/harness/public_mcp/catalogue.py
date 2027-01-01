"""The `/mcp` catalogue: every op a `run_steps` plan can name, its schema and signature.

The analysis verbs take their schemas from the mounted children's tools, and signatures and the
`run_steps` description are generated from schemas, so the catalogue cannot drift from the server a
step calls.
"""

import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Self

from common.moves.rules import GOAL_DESCRIPTION
from common.reading.sentences import first_sentence as common_first_sentence
from fastmcp import FastMCP
from fastmcp.tools import Tool
from presentation_mcp.assembler.contract import ChartLimits
from presentation_mcp.assembler.holder import held_release
from pydantic import BaseModel, ConfigDict, Field

from harness.plan.terms.records import PlaceType

VERBS = ("filter", "aggregate", "rank", "share_of", "growth", "compare", "join")
MACROS = ("top_n", "share_of_total", "change_over", "total_by")
CHART = "chart"
DESCRIBE = "describe"
GET_METHODOLOGY = "get_methodology"

# What `chart` adds to a refusal when the write's outcome is unknown, or after it was stored.
# presentation-mcp keys a public create on its body, so the identical call answers the stored chart.
MAYBE_STORED = (
    "The chart may already be stored. If it is, repeating the identical call answers the "
    "same chart, and a changed call can store a second one."
)
MAYBE_STORED_FINAL = "The chart may already be stored, and a changed call can store a second one."
STORED = "The chart this call drew is already stored, and a changed call stores a second one."

# `get_data` is not an op: a plan reads frames it returned and never mints one.
OPS = (*VERBS, *MACROS, CHART)

PASSTHROUGH_TOOLS = ("search", "get_data", GET_METHODOLOGY, "download_data")
# The child tool each renamed passthrough runs.
RENAMED_TOOLS = {GET_METHODOLOGY: "get_skill"}
DATA_TOOLS = ("describe", "get_skill", "sources")
PRESENTATION_TOOLS = ("describe_frame", "describe_component", "write_component")

SPEC_ID = re.compile(r"^(?:spec|ops)_[0-9a-f]{32}$")
CONTENT_VERSION = re.compile(r"^(?:cv|ocv)_[0-9a-f]{32}$")


def frame_pair(value: Any) -> dict[str, str] | None:
    """`value` as the `{spec_id, content_version}` pair a result returned, else `None`."""
    if not isinstance(value, Mapping) or value.keys() != {"spec_id", "content_version"}:
        return None
    spec_id, content_version = value["spec_id"], value["content_version"]
    if (
        isinstance(spec_id, str)
        and isinstance(content_version, str)
        and SPEC_ID.match(spec_id)
        and CONTENT_VERSION.match(content_version)
    ):
        return {"spec_id": spec_id, "content_version": content_version}
    return None


TOOL_ORDER = ("search", "get_data", "run_steps", CHART, DESCRIBE, GET_METHODOLOGY, "download_data")

# What the user wants to find out. It orders the `Next:` line of each returned step.
GOAL_ARGUMENT = "goal"

GLOSS = {
    "filter": "keep rows passing every predicate",
    "aggregate": "total or average over groups",
    "rank": "order entities by value, keep the top or bottom limit",
    "share_of": "a side's share of a total that contains it, or any other quotient",
    "growth": "change between two periods, per entity",
    "compare": "right minus left, or their sum, per period",
    "join": "put two results side by side on shared keys and period",
    "top_n": "the n largest members of one side, in the latest year or over a window",
    "share_of_total": "a part's share of the whole of one side, per period",
    "change_over": "growth over a window, summing several measures first",
    "total_by": "sum per period, by the sides named",
    CHART: "as the chart tool",
}

# The refusal that needs it names it.
HIDDEN_FROM_SIGNATURES = frozenset({"allow_sparse_breakdowns"})


_VOCABULARY = re.compile(r"Closed vocabulary: \[([^\]]*)\]")
# An enum of exactly these prints as `place_level`, which the Types line spells out once.
_PLACE_LEVELS = frozenset(level.value for level in PlaceType)


def first_sentence(text: str, *, cap: int = 22) -> str:
    """The first clause of `text`, cut to `cap` words with a trailing ` ...`."""
    return common_first_sentence(text, cap=cap, clause=True)


def trim_descriptions(schema: Any) -> Any:
    """`schema` with only its descriptions cut, so it admits exactly the same arguments."""
    if isinstance(schema, list):
        return [trim_descriptions(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "description" and isinstance(value, str):
            out[key] = first_sentence(value)
        elif key in _ARGUMENT_VALUES:
            out[key] = value
        else:
            out[key] = trim_descriptions(value)
    return out


# Keywords whose values are argument values, which no trimming touches.
_ARGUMENT_VALUES = frozenset({"const", "default", "enum", "examples"})


def trim(schema: Any) -> Any:
    """`trim_descriptions`, with each "Closed vocabulary: [..]" sentence made an enum."""
    if isinstance(schema, list):
        return [trim(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        vocabulary = _VOCABULARY.search(schema.get("description", "")) or None
        if key == "description" and isinstance(value, str):
            if vocabulary and "enum" not in schema:
                out["enum"] = [x.strip().strip("'\"") for x in vocabulary.group(1).split(",")]
                out.pop("maxLength", None)
                out.pop("minLength", None)
            out[key] = first_sentence(value)
        elif key in ("maxLength", "minLength") and vocabulary:
            continue
        else:
            out[key] = trim(value)
    return out


def type_name(schema: dict[str, Any]) -> str:
    if "enum" in schema:
        return _enum_name(schema["enum"])
    if "const" in schema:
        return json.dumps(schema["const"])
    if alternatives := schema.get("anyOf") or schema.get("oneOf"):
        return _union_name(alternatives)
    kind = schema.get("type")
    if kind == "array":
        return "[" + type_name(schema.get("items", {})) + "]"
    if kind == "object":
        return _object_name(schema.get("properties", {}))
    return _SCALARS.get(str(kind), "any")


def _enum_name(values: list[Any]) -> str:
    if set(values) == _PLACE_LEVELS:
        return "place_level"
    return "|".join(map(str, values))


_SCALARS = {"string": "str", "integer": "int", "boolean": "bool", "number": "num"}


def _union_name(alternatives: list[dict[str, Any]]) -> str:
    keys = [set(a.get("properties", {})) for a in alternatives]
    for names, label in (({"anchor", "offset"}, "period"), ({"currency", "prices"}, "unit")):
        if any(names <= k for k in keys):
            return label
    if any("spec_id" in k for k in keys):
        return "frame"
    return " or ".join(type_name(a) for a in alternatives if a.get("type") != "null")


def _object_name(properties: dict[str, Any]) -> str:
    if set(properties) == {"spec_id", "content_version"}:
        return "frame"
    if not properties:
        return "{col:value}"
    return "{" + ",".join(_member(key, prop) for key, prop in properties.items()) + "}"


def _member(key: str, prop: Any, *, optional: bool = False) -> str:
    """An object member as a signature prints it, with the values a closed set takes."""
    name = f"{key}?" if optional else key
    if isinstance(prop, dict) and ("enum" in prop or "const" in prop):
        return f"{name}:{type_name(prop)}"
    return name


def signature(name: str, schema: dict[str, Any], gloss: str, *, hidden: Iterable[str] = ()) -> str:
    """`name(arg: type, optional?: type=default): gloss`, from an object schema."""
    required = set(schema.get("required", []))
    skipped = set(hidden)
    parts = []
    for key, prop in schema["properties"].items():
        if key in skipped:
            continue
        default = prop.get("default")
        shown = ""
        if default not in (None, [], False, {}) and not isinstance(default, list | dict):
            shown = f"={default}"
        parts.append(f"{key}{'' if key in required else '?'}: {type_name(prop)}{shown}")
    return f"{name}({', '.join(parts)}): {gloss}"


def discriminator(branches: Any) -> tuple[str, list[str]] | None:
    """The property every branch fixes with a `const`, and its values in branch order."""
    if not isinstance(branches, list) or not branches:
        return None
    properties = [b.get("properties", {}) if isinstance(b, dict) else {} for b in branches]
    for name in properties[0]:
        values = [p.get(name, {}).get("const") for p in properties]
        if all(isinstance(v, str) for v in values):
            return name, values
    return None


def _name_forms(text: str, schema: dict[str, Any]) -> str:
    """Print each kind of a discriminated array item with its value and its optional members marked."""
    for prop in schema.get("properties", {}).values():
        items = prop.get("items", {}) if isinstance(prop, dict) else {}
        branches = items.get("anyOf") or items.get("oneOf")
        found = discriminator(branches)
        if not found or not branches:
            continue
        name, values = found
        plain, named = [], []
        for branch, value in zip(branches, values, strict=True):
            members = branch.get("properties", {})
            required = set(branch.get("required", [])) | {name}
            plain.append(_object_name(members))
            named.append(
                "{"
                + ",".join(
                    f'{k}:"{value}"' if k == name else _member(k, p, optional=k not in required)
                    for k, p in members.items()
                )
                + "}"
            )
        text = text.replace(" or ".join(plain), " or ".join(named))
    return text


class FrameRef(BaseModel):
    """A frame as a result returns it."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str
    content_version: str | None = None


type Frame = str | FrameRef

_ROLE = "a role word (donor, recipient, creditor, debtor, place) or a column the frame lists"


class TopN(BaseModel):
    """The n largest on one side, in the latest year or over the window."""

    model_config = ConfigDict(extra="forbid")

    frame_ref: Frame
    by: str = Field(description=_ROLE)
    n: int = 10
    # The window and place-level fragments are the live `rank` schema's.
    window_start: Any = None
    window_end: Any = None
    place_level: Any = None


class ShareOfTotal(BaseModel):
    """A part's share of the whole of one side, per period."""

    model_config = ConfigDict(extra="forbid")

    frame_ref: Frame
    part: dict[str, str] = Field(description="{role: id}")
    over: str = Field(description=_ROLE)
    whole_frame_ref: Frame | None = None


class ChangeOver(BaseModel):
    """The change of each line or member from the first year to the latest, or over the window."""

    model_config = ConfigDict(extra="forbid")

    frame_ref: Frame
    window_start: Any = None
    window_end: Any = None
    by: str | None = Field(default=None, min_length=1, description=_ROLE)
    change: Literal["relative", "absolute"] | None = None


class TotalBy(BaseModel):
    """A sum per period, by the sides named."""

    model_config = ConfigDict(extra="forbid")

    frame_ref: Frame
    by: list[str] | None = Field(default=None, description=_ROLE)
    place_level: Any = None


type Recipe = Literal["trend", "ranked_bar", "headline", "table"]


def recipe_caps(limits: ChartLimits) -> dict[Recipe, int]:
    """The most series or bars each chart recipe draws under `limits`.

    A table draws fewer when its series over its window's periods pass `limits.table_rows`.
    """
    return {
        "trend": limits.line_chart_series,
        "ranked_bar": limits.series_per_component,
        "table": limits.series_per_component,
        "headline": 1,
    }


def _recipe_description(limits: ChartLimits) -> str:
    caps = recipe_caps(limits)
    return (
        f"trend: over time, up to {caps['trend']} series; ranked_bar: entities at "
        f"one period, up to {caps['ranked_bar']}; headline: one value and its "
        f"change; table: detail, up to {caps['table']} series and "
        f"{limits.table_rows} rows."
    )


class ChartWindow(BaseModel):
    """Years drawn."""

    model_config = ConfigDict(extra="forbid")

    start: Any = Field(
        default=None, description='The first year, "YYYY" or {anchor: "latest", offset: -N}.'
    )
    end: Any = Field(default=None, description="The last year, in the same form.")


# What a catalogue builds its `chart` op on: a listed `chart_schema`, `None` for no `chart` op, or
# `ADMITTED` for the limits of the release admitted when it is built.
ADMITTED = "admitted"
type ChartSource = Mapping[str, Any] | Literal["admitted"] | None

# Replaced by `chart_schema`, which knows the admitted release's limits.
_RECIPE_STATED_AT_STARTUP = "<recipe caps: chart_schema states them>"


class ChartArgs(BaseModel):
    """The arguments of one chart recipe call."""

    model_config = ConfigDict(extra="forbid")

    frame_ref: Frame | None = None
    recipe: Recipe | None = Field(default=None, description=_RECIPE_STATED_AT_STARTUP)
    compare: str | None = Field(
        default=None,
        description="The dimension drawn as series or bars; the server binds every other one.",
    )
    show: list[str] | Frame | None = Field(
        default=None,
        description=(
            "Values of compare, or a ranked frame's members; omitted, all or past the cap "
            "the first by the frame's ranking, else the largest."
        ),
    )
    window: ChartWindow | None = None
    title: str | None = Field(
        default=None, max_length=120, description="What the chart shows, without a year."
    )


# dfo-apis replays a repeated create for 24 hours, and stores another chart after that.
CHART_DESCRIPTION = (
    "Draws a frame as a chart, table or headline card the user sees. The same call made "
    "again within 24 hours returns the same chart. DFO keeps the chart under an id that "
    "anyone holding it can read."
)

_MACRO_MODELS: dict[str, type[BaseModel]] = {
    "top_n": TopN,
    "share_of_total": ShareOfTotal,
    "change_over": ChangeOver,
    "total_by": TotalBy,
}
_LIVE_FRAGMENTS = {
    "window_start": "growth",
    "window_end": "growth",
    "place_level": "rank",
}


def plain_schema(model: type[BaseModel]) -> dict[str, Any]:
    """`model`'s JSON schema with references inlined, no titles, and no null branches."""
    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})
    schema.pop("description", None)
    return _plain(schema, definitions)


def _plain(node: Any, definitions: Mapping[str, Any]) -> Any:
    if isinstance(node, list):
        return [_plain(item, definitions) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return _plain(definitions[node["$ref"].rsplit("/", 1)[1]], definitions)
    out = {
        key: _plain(value, definitions)
        for key, value in node.items()
        if not (key == "title" and isinstance(value, str))
    }
    if out.get("default") is None:
        out.pop("default", None)
    branches = out.get("anyOf")
    if branches:
        kept = [b for b in branches if b != {"type": "null"}]
        if len(kept) == 1:
            out.pop("anyOf")
            out = {**kept[0], **out}
    return out


STEP_SHAPE = "Each step is {id, op, args}, id a-z then up to 15 of a-z, 0-9, _."
FRAME_BESIDE_OP = {"description": "The step's frame, when args leaves frame_ref out."}
RUN_STEPS_HEAD = (
    "Run a short plan of operations over frames in one call. "
    + STEP_SHAPE
    + " Ops, with named args:"
)

MAX_DESCRIBE_IDS = 8

DESCRIBE_DESCRIPTION = (
    "Explain an id a result prints: a graph id (country/KEN), a spec_id or "
    "{spec_id, content_version} pair, a component id, a dataset id, 'sources' for what "
    "DFO holds, 'skill:<id>', or 'op:<name>' for an operation's input schema."
)
DESCRIBE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ref"],
    "properties": {
        "ref": {
            "description": f"One reference, a frame pair, or up to {MAX_DESCRIBE_IDS} graph ids.",
            "anyOf": [
                {"type": "string", "minLength": 1},
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["spec_id", "content_version"],
                    "properties": {
                        "spec_id": {"type": "string"},
                        "content_version": {"type": "string"},
                    },
                },
                {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": MAX_DESCRIBE_IDS,
                },
            ],
        },
        "dimension": {
            "type": "string",
            "description": "For a frame: list this dimension's values.",
        },
        "query": {"type": "string", "description": "For a frame: filter dimension values by text."},
        "revision": {
            "type": "integer",
            "minimum": 1,
            "description": "For a component: an earlier revision.",
        },
    },
}


@dataclass(frozen=True)
class Catalogue:
    """The `/mcp` operations and tools, read from the mounted children at startup."""

    schemas: Mapping[str, dict[str, Any]]
    tools: Mapping[str, Tool]
    # The listed input schemas `chart` and `describe` check their child calls against.
    child_schemas: Mapping[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_public_tools(cls, tools: Iterable[Tool], *, chart: ChartSource = ADMITTED) -> Self:
        """The catalogue over `tools`, its `chart` op built on `chart`.

        It has no `chart` op with `None`, or with `ADMITTED` and no release admitted, as when
        presentation-mcp starts without its tools.

        Raises:
            ValueError: The mounted children lack a verb or tool, which it names.
        """
        by_name = {tool.name: tool for tool in tools}
        passthrough = {name: RENAMED_TOOLS.get(name, name) for name in PASSTHROUGH_TOOLS}
        missing = [n for n in (*VERBS, *passthrough.values()) if n not in by_name]
        if missing:
            raise ValueError(f"the mounted tools lack {', '.join(missing)}")
        schemas = {verb: by_name[verb].parameters for verb in VERBS}
        live = {name: schemas[verb] for name, verb in _LIVE_FRAGMENTS.items()}
        for macro, model in _MACRO_MODELS.items():
            schemas[macro] = _with_live_fragments(plain_schema(model), live)
        listed = _admitted_chart_schema() if chart == ADMITTED else chart
        if isinstance(listed, Mapping):
            schemas[CHART] = _chart_schema(listed, live)
        return cls(
            schemas=schemas,
            tools={name: by_name[child] for name, child in passthrough.items()},
            child_schemas={
                name: by_name[name].parameters
                for name in (*DATA_TOOLS, *PRESENTATION_TOOLS)
                if name in by_name
            },
        )

    @property
    def ops(self) -> tuple[str, ...]:
        return tuple(op for op in OPS if op in self.schemas)

    def op_schema(self, op: str) -> dict[str, Any]:
        """The schema a step's `args` are checked against and a refusal shows."""
        return self.schemas[op]

    def child_schema(self, tool: str) -> dict[str, Any] | None:
        """The listed input schema of `tool`, `None` when unlisted, as when presentation-mcp is
        degraded.
        """
        return self.child_schemas.get(tool)

    def signature(self, op: str) -> str:
        schema = self.schemas[op]
        if op in VERBS:
            shown = trim(schema)
            line = signature(op, shown, GLOSS[op], hidden=HIDDEN_FROM_SIGNATURES)
            return _name_forms(line, shown)
        return signature(op, schema, GLOSS[op])

    def types_line(self) -> str:
        levels = _place_levels(self.schemas)
        return (
            "Types: frame = a {spec_id, content_version} pair a result returned, or an "
            'earlier step\'s id; period = "YYYY" or {anchor:"latest", offset:-N}; unit = a '
            "ref a mixed-units refusal lists; "
            f"place_level = {'|'.join(levels)}."
        )

    def run_steps_description(self) -> str:
        lines = [self.signature(op) for op in self.ops]
        return "\n".join([RUN_STEPS_HEAD, *lines, self.types_line()])

    def run_steps_schema(self) -> dict[str, Any]:
        step = {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "op", "args"],
            "properties": {
                "id": {"type": "string", "pattern": "^[a-z][a-z0-9_]{0,15}$"},
                "op": {"enum": list(self.ops)},
                "frame_ref": FRAME_BESIDE_OP,
                "args": {
                    "type": "object",
                    "description": "Named arguments as the op's signature lists them.",
                },
            },
        }
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["steps"],
            "properties": {
                "steps": {"type": "array", "minItems": 1, "maxItems": 12, "items": step},
                "return": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Step ids whose full digest to return; default every step no other step reads.",
                },
                GOAL_ARGUMENT: {"type": "string", "description": GOAL_DESCRIPTION},
            },
        }


async def read_catalogue(
    children: Iterable[FastMCP],
    *,
    shape: Callable[[Tool], Tool],
    chart: ChartSource = ADMITTED,
) -> Catalogue:
    """The catalogue over every tool `children` serve, each as `shape` lists it.

    Call this once every child has its tools.
    """
    tools = [tool for child in children for tool in await child.list_tools(run_middleware=False)]
    return Catalogue.from_public_tools((shape(tool) for tool in tools), chart=chart)


# The arguments of each op `/mcp` writes itself. Such an op answers a child's refusal with the
# child's row only where it takes every argument the row names.
OP_ARGUMENTS: Mapping[str, frozenset[str]] = {
    **{
        macro: frozenset(plain_schema(model)["properties"])
        for macro, model in _MACRO_MODELS.items()
    },
    CHART: frozenset(plain_schema(ChartArgs)["properties"]),
}


def _admitted_chart_schema() -> dict[str, Any] | None:
    release = held_release()
    return chart_schema(release.limits) if release is not None else None


def chart_schema(limits: ChartLimits) -> dict[str, Any]:
    """The input schema of `chart`, stating the caps `limits` sets."""
    schema = plain_schema(ChartArgs)
    recipe = schema["properties"]["recipe"]
    recipe["description"] = _recipe_description(limits)
    return schema


def _chart_schema(chart: Mapping[str, Any], live: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """`chart` with the live `growth` window fragments, which a chart is checked against.

    The listed schema keeps the plain form.
    """
    schema = dict(chart)
    window = schema["properties"]["window"]
    bounds = {
        "start": live["window_start"]["properties"]["window_start"],
        "end": live["window_end"]["properties"]["window_end"],
    }
    properties = {**window["properties"], **bounds}
    return {
        **schema,
        "properties": {**schema["properties"], "window": {**window, "properties": properties}},
    }


def _with_live_fragments(
    schema: dict[str, Any], live: Mapping[str, dict[str, Any]]
) -> dict[str, Any]:
    properties = {
        name: live[name]["properties"][name] if name in live else prop
        for name, prop in schema["properties"].items()
    }
    return {**schema, "properties": properties}


def _place_levels(schemas: Mapping[str, dict[str, Any]]) -> list[str]:
    for schema in schemas.values():
        prop = schema.get("properties", {}).get("place_level", {})
        if set(prop.get("enum", ())) == _PLACE_LEVELS:
            return list(prop["enum"])
    raise ValueError("no mounted tool lists a place_level enum")


def compact_json(value: Sequence[Any] | Mapping[str, Any] | str) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
