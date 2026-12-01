"""The S2 catalogue: every operation a `run_steps` plan can name, its schema and
signature, and the text a client reads.

S2 lists seven tools: `search`, `get_data`, `run_steps`, `chart`, `describe`,
`get_skill` and `export_data`. `run_steps` carries the analysis operations behind one
step list instead of one tool each.

The seven analysis verbs take their schemas from the mounted children's tools as
`harness.public_parent.public_tool` lists them, less `goal`, so the catalogue cannot
drift from the server a step finally calls. The macros (`top_n`, `share_of_total`,
`change_over`, `total_by`) and the chart recipes exist only here, so pydantic models
below declare them. Signatures, the op enum, the `run_steps` description and the
server instructions are generated from those schemas at startup; nothing in a
signature is typed by hand.
"""

import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self

from common.next_moves import GOAL_DESCRIPTION
from common.public_shape import PublicShape
from fastmcp import FastMCP
from fastmcp.tools import Tool
from pydantic import BaseModel, ConfigDict, Field

VERBS = ("filter", "aggregate", "rank", "share_of", "growth", "compare", "join")
MACROS = ("top_n", "share_of_total", "change_over", "total_by")
CHART = "chart"
DESCRIBE = "describe"

# The op enum of `run_steps`. `get_data` is a tool of its own: a plan reads frames it
# returned and never mints one.
OPS = (*VERBS, *MACROS, CHART)

# The tools S2 lists besides `run_steps`, `chart` and `describe`, which mount as the
# children serve them.
PASSTHROUGH_TOOLS = ("search", "get_data", "get_skill", "export_data")
TOOL_ORDER = ("search", "get_data", "run_steps", CHART, DESCRIBE, "get_skill", "export_data")

# The argument every analysis tool takes that a plan states once, beside its steps, as
# `run_steps`' own `goal`.
HIDDEN_ARGUMENT = "goal"
_GOAL_HIDDEN = PublicShape(hidden=frozenset({HIDDEN_ARGUMENT}))

GLOSS = {
    "filter": "keep rows passing every predicate",
    "aggregate": "total or average over groups",
    "rank": "order entities by value, keep the top or bottom limit",
    "share_of": "a side's share of a whole, or a quotient of two measures",
    "growth": "change between two periods, per entity",
    "compare": "difference or sum of two slices, per period",
    "join": "put two results side by side on shared keys and period",
    "top_n": "the n largest on one side, summed over the window",
    "share_of_total": "part's share of the whole of one side, per period",
    "change_over": "growth over a window, totalling StatVars first when needed",
    "total_by": "sum per group and period",
    CHART: "as the chart tool",
}

# Named in the refusal that needs it, so a signature leaves it out.
HIDDEN_FROM_SIGNATURES = frozenset({"allow_sparse_breakdowns"})

# ----------------------------------------------------------------------------
# Trimming and signatures

# Abbreviations whose full stop ends no sentence: cutting at "e.g." drops the very
# example that shows an argument's shape.
ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "cf.", "viz.", "approx.", "incl.")
_SENTENCE_END = re.compile(r"[.;](?=\s|$)")
_VOCABULARY = re.compile(r"Closed vocabulary: \[([^\]]*)\]")
_INITIALISM = re.compile(r"(?:\b[A-Za-z]\.){2,}$")
_PLACE_LEVEL_MIN_VALUES = 6


def first_sentence(text: str, *, cap: int = 22) -> str:
    """The first sentence of `text`, cut to `cap` words with a trailing ` ...`.

    A full stop after an abbreviation ("e.g.", "etc.") or inside an initialism
    ("U.S.", "U.K.") ends no sentence."""
    text = " ".join(text.split())
    sentence = text
    for match in _SENTENCE_END.finditer(text):
        if match.group() == "." and _ends_in_abbreviation(text[: match.end()]):
            continue
        sentence = text[: match.end()]
        break
    words = sentence.split()
    return " ".join(words[:cap]) + ("" if len(words) <= cap else " ...")


def _ends_in_abbreviation(prefix: str) -> bool:
    word = prefix.rsplit(" ", 1)[-1].lower().lstrip("(\"'`")
    return word.endswith(ABBREVIATIONS) or bool(_INITIALISM.search(word))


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
    if len(values) >= _PLACE_LEVEL_MIN_VALUES:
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
    return "{" + ",".join(properties) + "}" if properties else "{col:value}"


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
    """Print a discriminated array item with its kind's value, as
    `{kind:"category_match",column,values}`, where `signature` prints `{kind,column,values}`
    and hides the kinds."""
    for prop in schema.get("properties", {}).values():
        items = prop.get("items", {}) if isinstance(prop, dict) else {}
        branches = items.get("anyOf") or items.get("oneOf")
        found = discriminator(branches)
        if not found or not branches:
            continue
        name, values = found
        plain, named = [], []
        for branch, value in zip(branches, values, strict=True):
            keys = list(branch.get("properties", {}))
            required = set(branch.get("required", [])) | {name}
            plain.append("{" + ",".join(keys) + "}")
            named.append(
                "{"
                + ",".join(
                    f'{k}:"{value}"' if k == name else (k if k in required else f"{k}?")
                    for k in keys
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
    """The n largest on one side, summed over the window."""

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
    """Growth over a window, totalling StatVars first when needed."""

    model_config = ConfigDict(extra="forbid")

    frame_ref: Frame
    window_start: Any
    window_end: Any
    by: str | None = Field(default=None, description=_ROLE)
    change: Literal["relative", "absolute"] | None = None


class TotalBy(BaseModel):
    """A sum per group and period."""

    model_config = ConfigDict(extra="forbid")

    frame_ref: Frame
    by: list[str] | None = Field(default=None, description=_ROLE)
    per_period: bool = True
    place_level: Any = None


type Recipe = Literal["trend", "ranked_bar", "headline", "table"]
CHART_RECIPES: tuple[str, ...] = ("trend", "ranked_bar", "headline", "table")


class ChartWindow(BaseModel):
    """The years a chart draws."""

    model_config = ConfigDict(extra="forbid")

    start: Any = Field(default=None, description="A period, as growth's window_start takes it.")
    end: Any = Field(default=None, description="A period, as growth's window_end takes it.")


class ChartArgs(BaseModel):
    """The arguments of one chart recipe call."""

    model_config = ConfigDict(extra="forbid")

    frame_ref: Frame | None = None
    recipe: Recipe | None = Field(
        default=None,
        description=(
            "trend: over time, up to 8 series; ranked_bar: entities at one period, up to "
            "30; headline: one value and its change; table: detail."
        ),
    )
    compare: str | None = Field(
        default=None,
        description="The dimension drawn as series or bars; the server binds every other one.",
    )
    show: list[str] | Frame | None = Field(
        default=None,
        description=(
            "Values of compare to draw, or a ranked frame, as frame_ref takes it, whose "
            "members to draw; omitted, the largest at the latest period."
        ),
    )
    window: ChartWindow | None = None
    title: str | None = Field(
        default=None, max_length=120, description="What the chart shows, without a year."
    )
    component_id: str | None = Field(
        default=None, description="Revise this component: send only the fields that change."
    )
    write_token: str | None = Field(
        default=None, description="The token the create returned; required with component_id."
    )


CHART_DESCRIPTION = (
    "Draw a frame as a chart, table or headline card from a recipe; the server picks the "
    "series binding. To change a chart, pass its component_id and write_token with only "
    "the fields that change; a new frame_ref or recipe type draws a new component, with a "
    "new component_id and write_token."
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

STEP_SHAPE = "Each step is {id, op, args}, id a-z then up to 15 of a-z, 0-9, _;"
FRAME_BESIDE_OP = {"description": "args.frame_ref, when args has none"}
HANDLE_SENTENCE = (
    " Call get_data first and read its digest: a step's frame is a frame get_data or an "
    "earlier result returned, or an earlier step's id."
)
RUN_STEPS_HEAD = (
    "Run a short plan of operations over frames in one call. "
    + STEP_SHAPE
    + " a frame_ref may name an earlier step's id. Every step is checked before any runs, "
    "and all problems come back at once with their paths. A step that fails skips only the "
    "steps that read it; the others run, and each returns its handle."
    + HANDLE_SENTENCE
    + " Ops, with named args:"
)

INSTRUCTIONS = (
    "DFO serves development-finance data: aid, debt, investment and economic indicators "
    "from the OECD, World Bank, IMF and others. Work in this order: search, get_data, "
    "run_steps, chart, cite the source a result names. Every id comes from a result. "
    "get_skill('dfo') explains digests, frames and recipes.\n\n"
    "search returns spec_ids; get_data turns one into a frame whose digest gives coverage, "
    "statistics and source, and names the operations and recipes that apply to it next. "
    "run_steps runs analysis over frames and returns new ones; chart draws one; describe "
    "explains any id, frame, component or operation; export_data gives a file. A refusal "
    "names its code, every problem with its path, and the call that fixes it."
)

# The most graph ids one `describe` call takes.
MAX_DESCRIBE_IDS = 8

DESCRIBE_DESCRIPTION = (
    "Explain any DFO reference: a graph id (country/KEN), a frame or ops_ result "
    "(dimensions, values, periods), a component id, a dataset ref, 'sources' for what DFO "
    "holds, 'skill:<id>' for a skill, or 'op:<name>' for an operation's full input schema."
)
DESCRIBE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ref"],
    "properties": {
        "ref": {
            "description": f"One reference, or up to {MAX_DESCRIBE_IDS} graph ids.",
            "anyOf": [
                {"type": "string", "minLength": 1},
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

_READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False}
_PASSTHROUGH_DESCRIPTION_WORDS = 30


@dataclass(frozen=True)
class Catalogue:
    """The S2 operations and tools, read from the mounted children at startup.

    Build it with `from_public_tools` over the tools `public_tool` lists, or with
    `read_catalogue` over the combined server."""

    schemas: Mapping[str, dict[str, Any]]
    tools: Mapping[str, Tool]

    @classmethod
    def from_public_tools(cls, tools: Iterable[Tool]) -> Self:
        """Raises `ValueError` naming each verb or tool the mounted children lack."""
        by_name = {tool.name: tool for tool in tools}
        missing = [n for n in (*VERBS, *PASSTHROUGH_TOOLS) if n not in by_name]
        if missing:
            raise ValueError(f"the mounted tools lack {', '.join(missing)}")
        schemas = {verb: _verb_schema(by_name[verb]) for verb in VERBS}
        live = {name: schemas[verb] for name, verb in _LIVE_FRAGMENTS.items()}
        for macro, model in _MACRO_MODELS.items():
            schemas[macro] = _with_live_fragments(plain_schema(model), live)
        schemas[CHART] = plain_schema(ChartArgs)
        return cls(schemas=schemas, tools={n: by_name[n] for n in PASSTHROUGH_TOOLS})

    @property
    def ops(self) -> tuple[str, ...]:
        """The `run_steps` op enum."""
        return OPS

    def op_schema(self, op: str) -> dict[str, Any]:
        """The schema a step's `args` are checked against and a refusal shows."""
        return self.schemas[op]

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
            "ref a unit_heterogeneous refusal lists; "
            f"place_level = {'|'.join(levels)}."
        )

    def run_steps_description(self) -> str:
        lines = [self.signature(op) for op in OPS]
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
                    "description": "Step ids whose full digest to return; default the last step.",
                },
                HIDDEN_ARGUMENT: {"type": "string", "description": GOAL_DESCRIPTION},
            },
        }

    def instructions(self) -> str:
        return INSTRUCTIONS

    def tools_list(self) -> list[dict[str, Any]]:
        """The seven S2 tools as `tools/list` carries them: the mounted tools with
        trimmed schemas and one-sentence descriptions, `run_steps`, `chart` and
        `describe` as declared here."""
        listed: dict[str, dict[str, Any]] = {
            name: _listed(tool) for name, tool in self.tools.items()
        }
        listed["run_steps"] = {
            "name": "run_steps",
            "title": "Run analysis steps",
            "description": self.run_steps_description(),
            "inputSchema": self.run_steps_schema(),
            "annotations": dict(_READ_ONLY),
        }
        listed[CHART] = {
            "name": CHART,
            "title": "Chart a frame",
            "description": CHART_DESCRIPTION,
            "inputSchema": self.schemas[CHART],
            "annotations": {**_READ_ONLY, "readOnlyHint": False},
        }
        listed[DESCRIBE] = {
            "name": DESCRIBE,
            "title": "Describe a reference",
            "description": DESCRIBE_DESCRIPTION,
            "inputSchema": DESCRIBE_SCHEMA,
            "annotations": dict(_READ_ONLY),
        }
        return [listed[name] for name in TOOL_ORDER]


async def read_catalogue(combined: FastMCP, *, shape: Callable[[Tool], Tool]) -> Catalogue:
    """The catalogue over every tool `combined` mounts, each as `shape` lists it.

    Pass `harness.public_parent.public_tool` as `shape`, and call this once every
    mounted child has its tools, as `harness.next_line.listed_catalogue` does."""
    tools = await combined.list_tools(run_middleware=False)
    return Catalogue.from_public_tools(shape(tool) for tool in tools)


def _verb_schema(tool: Tool) -> dict[str, Any]:
    return _GOAL_HIDDEN.parameters(tool.parameters)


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
        if len(prop.get("enum", ())) >= _PLACE_LEVEL_MIN_VALUES:
            return list(prop["enum"])
    raise ValueError("no mounted tool lists a place_level enum")


def _listed(tool: Tool) -> dict[str, Any]:
    annotations = (
        tool.annotations.model_dump(mode="json", by_alias=True, exclude_none=True)
        if tool.annotations
        else dict(_READ_ONLY)
    )
    return {
        "name": tool.name,
        "title": tool.title or tool.name,
        "description": first_sentence(tool.description or "", cap=_PASSTHROUGH_DESCRIPTION_WORDS),
        "inputSchema": trim(tool.parameters),
        "annotations": annotations,
    }


def compact_json(value: Sequence[Any] | Mapping[str, Any] | str) -> str:
    """`value` as compact JSON, the form the token count reads."""
    if isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
