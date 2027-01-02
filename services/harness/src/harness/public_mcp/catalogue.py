"""The `/mcp` catalogue: every operation a `run_steps` plan can name, its schema and
signature, and the text a client reads.

`/mcp` lists seven tools: `search`, `get_data`, `run_steps`, `chart`, `describe`,
`get_methodology` and `download_data`. `run_steps` carries the analysis operations behind one
step list instead of one tool each.

The seven analysis verbs take their schemas from the mounted children's tools as
`harness.public_mcp.server.middleware.public_tool` lists them, so the catalogue cannot
drift from the server a step finally calls. The macros (`top_n`, `share_of_total`,
`change_over`, `total_by`) and the chart recipes exist only here, so pydantic models
below declare them. Signatures, the op enum and the `run_steps` description are
generated from those schemas at startup; nothing in a signature is typed by hand.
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
# data-mcp's `get_skill` as `/mcp` lists it.
GET_METHODOLOGY = "get_methodology"

# What `chart` adds to a refusal of a write whose outcome is unknown, and to one that came
# after its write was stored. presentation-mcp keys a public create on the body it posts,
# so the identical call answers the chart the first one stored.
MAYBE_STORED = (
    "The chart may already be stored. If it is, repeating the identical call answers the "
    "same chart, and a changed call can store a second one."
)
# The same, after a refusal that asks for no repeat.
MAYBE_STORED_FINAL = "The chart may already be stored, and a changed call can store a second one."
STORED = "The chart this call drew is already stored, and a changed call stores a second one."

# The op enum of `run_steps`. `get_data` is a tool of its own: a plan reads frames it
# returned and never mints one.
OPS = (*VERBS, *MACROS, CHART)

# The tools `/mcp` lists besides `run_steps`, `chart` and `describe`, which mount as the
# children serve them, under the names `/mcp` lists.
PASSTHROUGH_TOOLS = ("search", "get_data", GET_METHODOLOGY, "download_data")
# The child tool each passthrough name `/mcp` gives a child's tool of another name runs.
RENAMED_TOOLS = {GET_METHODOLOGY: "get_skill"}
# The data-mcp tools `describe` sends a reference to.
DATA_TOOLS = ("describe", "get_skill", "sources")
# The presentation-mcp tools `chart` and `describe` call.
PRESENTATION_TOOLS = ("describe_frame", "describe_component", "write_component")

# A frame's ids, as a result returns them.
SPEC_ID = re.compile(r"^(?:spec|ops)_[0-9a-f]{32}$")
CONTENT_VERSION = re.compile(r"^(?:cv|ocv)_[0-9a-f]{32}$")


def frame_pair(value: Any) -> dict[str, str] | None:
    """`value` as the `{spec_id, content_version}` pair a result returned, `None` when
    it is anything else: other keys, or an id no result spells."""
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

# What the user wants to find out, which a plan states once, beside its steps; it orders
# the `Next:` line of each returned step.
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

# Named in the refusal that needs it, so a signature leaves it out.
HIDDEN_FROM_SIGNATURES = frozenset({"allow_sparse_breakdowns"})

# ----------------------------------------------------------------------------
# Trimming and signatures

_VOCABULARY = re.compile(r"Closed vocabulary: \[([^\]]*)\]")
# The place levels a `place_level` argument takes. An enum holding exactly these prints
# as `place_level`, which the Types line spells out once; any other enum prints its
# values.
_PLACE_LEVELS = frozenset(level.value for level in PlaceType)


def first_sentence(text: str, *, cap: int = 22) -> str:
    """The first clause of `text`, cut to `cap` words with a trailing ` ...`
    (`common.reading.sentences.first_sentence`): the one line the public listing keeps
    of each description."""
    return common_first_sentence(text, cap=cap, clause=True)


def trim_descriptions(schema: Any) -> Any:
    """`schema` with each description cut to its first sentence and nothing else
    changed, so it admits exactly the arguments `schema` admits."""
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


# The schema keywords whose values are argument values, which no trimming touches.
_ARGUMENT_VALUES = frozenset({"const", "default", "enum", "examples"})


def trim(schema: Any) -> Any:
    """`schema` with each description cut to its first sentence; types, enums,
    patterns, `required` and bounds stay. A "Closed vocabulary: [..]" sentence
    becomes an enum."""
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
    """The short type a signature prints for `schema`."""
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
    """An object member as a signature prints it: its name, `?` when optional, and the
    values it takes when its schema lists them (`op:gt|gte|lt|lte|eq|ne`,
    `kind:"ordered_threshold"`), so a caller never has to guess a closed set."""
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
    """The property every branch fixes with a `const` (a filter predicate's `kind`),
    and its values in branch order."""
    if not isinstance(branches, list) or not branches:
        return None
    properties = [b.get("properties", {}) if isinstance(b, dict) else {} for b in branches]
    for name in properties[0]:
        values = [p.get(name, {}).get("const") for p in properties]
        if all(isinstance(v, str) for v in values):
            return name, values
    return None


def _name_forms(text: str, schema: dict[str, Any]) -> str:
    """Print a discriminated array item with its kind's value and its optional members,
    as `{kind:"category_match",column,values}`, where `signature` prints
    `{kind:"category_match",column,values}` for every branch alike, with no `?`."""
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


# ----------------------------------------------------------------------------
# Macro and chart schemas, declared in code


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
    # The window and place-level fragments are the live `rank` schema's own.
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
    """The most series or bars each chart recipe draws under `limits`: a `line_chart`
    select's most values, and the most series the assembler draws in one component. A
    table draws fewer when its series over the periods its window draws pass
    `limits.table_rows` rows (`harness.cards.charts.binding.chart_draws`)."""
    return {
        "trend": limits.line_chart_series,
        "ranked_bar": limits.series_per_component,
        "table": limits.series_per_component,
        "headline": 1,
    }


def _recipe_description(limits: ChartLimits) -> str:
    """`ChartArgs.recipe`'s description, stating the caps `limits` sets."""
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


# What a catalogue builds its `chart` op on (`Catalogue.from_public_tools`): a listed
# `chart_schema`, `None` for no `chart` op, or `ADMITTED` for the schema over the
# limits of the release presentation-mcp holds admitted when the catalogue is built.
ADMITTED = "admitted"
type ChartSource = Mapping[str, Any] | Literal["admitted"] | None

# `ChartArgs.recipe`'s description in the model, which `chart_schema` replaces with
# `_recipe_description` over the admitted release's limits.
_RECIPE_STATED_AT_STARTUP = "<recipe caps: chart_schema states them>"


class ChartArgs(BaseModel):
    """The arguments of one chart recipe call."""

    model_config = ConfigDict(extra="forbid")

    frame_ref: Frame | None = None
    # `chart_schema` writes the description, which states the admitted release's limits.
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


CHART_DESCRIPTION = (
    "Draws a frame as a chart, table or headline card the user sees. The same call "
    "returns the same chart. DFO keeps the chart under an id that anyone holding it can "
    "read."
)
# With `V2_COMPONENTS_ENABLED`, dfo-apis answers a repeated create with the chart it stored
# for 24 hours, and stores another after that.
NATIVE_CHART_DESCRIPTION = (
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
# Which verb's schema supplies each macro's live window and place-level fragments.
_LIVE_FRAGMENTS = {
    "window_start": "growth",
    "window_end": "growth",
    "place_level": "rank",
}


def plain_schema(model: type[BaseModel]) -> dict[str, Any]:
    """`model`'s JSON schema as a model reads it: references inlined, no titles, and
    an optional member's `anyOf` with null reduced to its one branch with no default."""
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


# ----------------------------------------------------------------------------
# The catalogue

STEP_SHAPE = "Each step is {id, op, args}, id a-z then up to 15 of a-z, 0-9, _."
FRAME_BESIDE_OP = {"description": "The step's frame, when args leaves frame_ref out."}
RUN_STEPS_HEAD = (
    "Run a short plan of operations over frames in one call. "
    + STEP_SHAPE
    + " Ops, with named args:"
)

# The most graph ids one `describe` call takes.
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
    """The `/mcp` operations and tools, read from the mounted children at startup.

    Build it with `from_public_tools` over the tools `public_tool` lists, or with
    `read_catalogue` over the mounted children."""

    schemas: Mapping[str, dict[str, Any]]
    tools: Mapping[str, Tool]
    # The listed input schema of each child tool `chart` and `describe` call, which the
    # call each builds is checked against; a tool the children did not list is absent.
    child_schemas: Mapping[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_public_tools(cls, tools: Iterable[Tool], *, chart: ChartSource = ADMITTED) -> Self:
        """The catalogue over `tools`, its `chart` op built on `chart`, the listed
        `chart_schema`. `ADMITTED`, the default, builds it from the limits of the release
        presentation-mcp holds admitted now. With `None`, or `ADMITTED` and no release
        admitted, as when presentation-mcp started without its tools, the catalogue has no
        `chart` op: a `chart` step or `describe("op:chart")` refuses as an unknown op does.

        Raises `ValueError` naming each verb or tool the mounted children lack."""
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
        """The `run_steps` op enum: `OPS`, less `chart` when the catalogue has none."""
        return tuple(op for op in OPS if op in self.schemas)

    def op_schema(self, op: str) -> dict[str, Any]:
        """The schema a step's `args` are checked against and a refusal shows."""
        return self.schemas[op]

    def child_schema(self, tool: str) -> dict[str, Any] | None:
        """The listed input schema of the child tool `tool`, `None` when the children
        listed none, as presentation-mcp lists none when it starts degraded."""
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
    """The catalogue over every tool `children` serve, each as `shape` lists it, its
    `chart` op built on `chart` as `Catalogue.from_public_tools` builds it.

    Pass `harness.public_mcp.server.middleware.public_tool` as `shape`, and call this once every
    child has its tools."""
    tools = [tool for child in children for tool in await child.list_tools(run_middleware=False)]
    return Catalogue.from_public_tools((shape(tool) for tool in tools), chart=chart)


# The arguments each op `/mcp` writes itself takes: the macros and `chart`, which answer
# a refusal of a child tool they run with the child's row only where every argument that
# row names is one of these (`harness.public_mcp.ops.refusals.row_of`).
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
    """The input schema of the `chart` tool and of a `chart` step: `ChartArgs`' plain
    schema with `recipe`'s description stating the caps `limits` sets
    (`_recipe_description`). `/mcp` builds it once, when it starts, from the release
    presentation-mcp admitted."""
    schema = plain_schema(ChartArgs)
    recipe = schema["properties"]["recipe"]
    recipe["description"] = _recipe_description(limits)
    return schema


def _chart_schema(chart: Mapping[str, Any], live: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """`chart`, the listed `chart_schema`, with its window's `start` and `end` the live
    `growth` `window_start` and `window_end` fragments, which `describe("op:chart")`
    shows and a chart is checked against. The listed schema keeps the plain form."""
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
    """`value` as compact JSON, the form the token count reads."""
    if isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
