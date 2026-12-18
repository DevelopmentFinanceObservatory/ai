"""Build the `dfo` skill from its prose templates and the `/mcp` catalogue.

`SKILL.md` is its front matter (`frontmatter_block`, from `FRONTMATTER`) and the prose of
`template/SKILL.md.in`, which names no generated part. `references/operations.md` is
`template/references/operations.md.in` with every part that states the surface generated
from the code that serves it, so the reference cannot drift from it:

- the signature block, one line per op in the catalogue's op order, with its gloss and
  signature, and its types line (`harness.public_mcp.catalogue.Catalogue`);
- the role words the macros take, from `harness.public_mcp.ops.roles.ROLE_WORDS`;
- the plan limits, from `harness.public_mcp.tools.steps.run` and the `run_steps` schema;
- the chart recipes, from the `chart` schema's recipe description;
- what a repeated `chart` call returns, by whether `V2_COMPONENTS_ENABLED` is on;
- the worked plans (`worked_plans`), each a `run_steps` argument object that
  `harness.public_mcp.tools.steps.validate.validate_plan` accepts.

A template names each generated part as `{{name}}`. `fill` refuses a template that
names a part no value fills, or leaves a value unused, so a renamed part fails the
build. The skill is built on its first read from the catalogue the server reads then,
and again when the server reads a new catalogue (`harness.public_mcp.skill.serve.DfoSkill`).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from importlib import resources
from typing import Any

from data_mcp.skills.client import SKILL_MAIN_FILE, Skill, SkillFile
from presentation_mcp.settings import settings as presentation_settings

from harness.public_mcp.catalogue import CHART, MAX_DESCRIBE_IDS, Catalogue
from harness.public_mcp.ops.roles import ROLE_WORDS
from harness.public_mcp.tools.steps.run import CONCURRENCY, DEFAULT_DEADLINE_S
from harness.public_mcp.tools.steps.validate import FRAME_ARGUMENTS

SKILL_ID = "dfo"
OPERATIONS_FILE = "references/operations.md"
# A digest keeps a skill's description to this many characters.
DESCRIPTION_MAX_CHARS = 160
DESCRIPTION = (
    "How to answer development-finance questions with DFO's tools, covering what DFO "
    "holds, which figures to quote, and when to read a methodology guide."
)
FRONTMATTER: dict[str, Any] = {
    "name": SKILL_ID,
    "description": DESCRIPTION,
    "license": "CC-BY-4.0",
    # Marks the skill for every conversation, so the skill listings name it
    # (`data_mcp.skills.client`'s advertised mark).
    "metadata": {"dfo-advertised": "true"},
}
MEDIA_TYPE = "text/markdown"

# Each file of the skill, by path, and its template under `template/`.
_TEMPLATES = {
    SKILL_MAIN_FILE: "SKILL.md.in",
    OPERATIONS_FILE: "references/operations.md.in",
}
# What the same `chart` call returns again: one component for good, or with
# `V2_COMPONENTS_ENABLED` for the 24 hours dfo-apis replays a create.
_CHART_REPEAT = "The same call returns the same chart: the same `component_id` at revision 1."
_NATIVE_CHART_REPEAT = (
    "The same call made again within 24 hours returns the same chart: the same `component_id` "
    "at revision 1."
)
_PACKAGE = "harness.public_mcp.skill"
_PART = re.compile(r"\{\{(\w+)\}\}")


@dataclass(frozen=True)
class BundleFile:
    """One file of the skill, as the Skills API's manifest lists a file."""

    path: str
    text: str

    @cached_property
    def size(self) -> int:
        return len(self.text.encode())

    @cached_property
    def digest(self) -> str:
        return "sha256:" + hashlib.sha256(self.text.encode()).hexdigest()

    def manifest_entry(self) -> SkillFile:
        return SkillFile(path=self.path, size=self.size, digest=self.digest, media_type=MEDIA_TYPE)


@dataclass(frozen=True)
class SkillBundle:
    """The generated skill: `SKILL.md` first, then its other files."""

    files: tuple[BundleFile, ...]

    @property
    def main(self) -> BundleFile:
        return self.files[0]

    def file(self, path: str) -> BundleFile | None:
        return next((file for file in self.files if file.path == path), None)

    def as_skill(self) -> Skill:
        """The skill as the Skills API's skill door would answer it, so data-mcp's
        skill helpers (`skill_entry`, the paging) read it unchanged."""
        return Skill(
            id=SKILL_ID,
            frontmatter=FRONTMATTER,
            # The Skills API marks a skill search can name so; this one is served
            # beside it, on its own endpoint.
            attached=True,
            excluded=False,
            resources=[file.manifest_entry() for file in self.files],
            content_text=self.main.text,
        )


def build_skill(catalogue: Catalogue) -> SkillBundle:
    """The `dfo` skill over `catalogue`.

    Raises `ValueError` when a template and the generated parts disagree."""
    main = frontmatter_block() + fill(_template(SKILL_MAIN_FILE), {})
    operations = fill(_template(OPERATIONS_FILE), operations_parts(catalogue))
    return SkillBundle(
        files=(BundleFile(SKILL_MAIN_FILE, main), BundleFile(OPERATIONS_FILE, operations))
    )


def frontmatter_block() -> str:
    """`FRONTMATTER` as the YAML block `SKILL.md` opens with."""
    metadata = FRONTMATTER["metadata"]
    lines = [
        "---",
        f"name: {FRONTMATTER['name']}",
        # Quoted, so a description holding ": " stays one YAML string.
        f"description: {json.dumps(FRONTMATTER['description'])}",
        f"license: {FRONTMATTER['license']}",
        "metadata:",
        *(f"  {key}: {json.dumps(value)}" for key, value in metadata.items()),
        "---",
        "",
        "",
    ]
    return "\n".join(lines)


def fill(template: str, values: Mapping[str, str]) -> str:
    """`template` with each `{{name}}` replaced by `values[name]`.

    Raises `ValueError` naming each part the template names that `values` lacks, and
    each value the template never names."""
    named = set(_PART.findall(template))
    missing = sorted(named - values.keys())
    unused = sorted(values.keys() - named)
    if missing or unused:
        raise ValueError(f"the skill template names {missing} unfilled and leaves {unused} unused")
    return _PART.sub(lambda match: values[match.group(1)], template)


def operations_parts(catalogue: Catalogue) -> dict[str, str]:
    """Every generated part of `references/operations.md`, by the name its template
    gives it."""
    steps_schema = catalogue.run_steps_schema()["properties"]["steps"]
    # With no `chart` op the recipes part is empty.
    chart = catalogue.schemas.get(CHART)
    recipes = chart["properties"]["recipe"]["description"] if chart is not None else ""
    return {
        "max_steps": str(steps_schema["maxItems"]),
        "step_id_pattern": steps_schema["items"]["properties"]["id"]["pattern"],
        "frame_arguments": "`, `".join(FRAME_ARGUMENTS),
        "concurrency": str(CONCURRENCY),
        "deadline_s": str(int(DEFAULT_DEADLINE_S)),
        "signatures": "\n".join(catalogue.signature(op) for op in catalogue.ops),
        "types": catalogue.types_line(),
        "role_words": "\n".join(role_word_lines()),
        "recipes": recipes,
        "chart_repeat": _NATIVE_CHART_REPEAT
        if presentation_settings().v2_components_enabled
        else _CHART_REPEAT,
        "describe_ids": str(MAX_DESCRIBE_IDS),
        **{f"plan_{name}": plan_json(plan) for name, plan in worked_plans().items()},
    }


def role_word_lines() -> list[str]:
    """The role words, one line per set of columns they name."""
    by_columns: dict[tuple[str, ...], list[str]] = {}
    for word, columns in ROLE_WORDS.items():
        by_columns.setdefault(columns, []).append(word)
    lines = []
    for columns, words in by_columns.items():
        named = ", ".join(f"`{word}`" for word in words)
        if len(columns) == 1:
            lines.append(f"- {named}: `{columns[0]}`")
        else:
            first = ", ".join(f"`{column}`" for column in columns)
            lines.append(f"- {named}: the first of {first} the frame holds")
    return lines


def plan_json(plan: Mapping[str, Any]) -> str:
    """`plan` as JSON, one step a line."""
    steps = ",\n".join(f"  {json.dumps(step)}" for step in plan["steps"])
    tail = f', "return": {json.dumps(plan["return"])}' if "return" in plan else ""
    return f'{{"steps": [\n{steps}\n]{tail}}}'


def example_frame(name: str, *, derived: bool = False) -> dict[str, str]:
    """A frame pair as a result prints one, its hex fixed by `name`."""
    spec, version = ("ops_", "ocv_") if derived else ("spec_", "cv_")
    digest = hashlib.sha256(name.encode()).hexdigest()
    return {"spec_id": spec + digest[:32], "content_version": version + digest[32:]}


def worked_plans() -> dict[str, dict[str, Any]]:
    """The worked plans the skill prints, by the part that prints each."""
    germany = example_frame("oda-germany-kenya")
    all_donors = example_frame("oda-all-donors-kenya")
    donors = example_frame("oda-donors-kenya")
    africa = example_frame("oda-africa-members")
    return {
        "share": {
            "steps": [
                {
                    "id": "s",
                    "op": "share_of_total",
                    "args": {
                        "frame_ref": germany,
                        "part": {"donor": "country/DEU"},
                        "over": "donor",
                        "whole_frame_ref": all_donors,
                    },
                },
                {"id": "g", "op": "change_over", "args": {"frame_ref": "s", "change": "absolute"}},
                {
                    "id": "c",
                    "op": CHART,
                    "args": {
                        "frame_ref": "s",
                        "recipe": "trend",
                        "title": "Germany's share of ODA to Kenya",
                    },
                },
            ],
            "return": ["s", "g", "c"],
        },
        "top": {
            "steps": [
                {"id": "t", "op": "top_n", "args": {"frame_ref": donors, "by": "donor", "n": 5}},
                {
                    "id": "c",
                    "op": CHART,
                    "args": {
                        "frame_ref": donors,
                        "recipe": "trend",
                        "compare": "financingProvider",
                        "show": "t",
                        "title": "Top donors to Kenya",
                    },
                },
            ],
            "return": ["t", "c"],
        },
        "total": {
            "steps": [
                {"id": "y", "op": "total_by", "args": {"frame_ref": africa}},
                {"id": "g", "op": "change_over", "args": {"frame_ref": "y"}},
            ],
            "return": ["y", "g"],
        },
    }


def _template(path: str) -> str:
    return resources.files(_PACKAGE).joinpath("template", _TEMPLATES[path]).read_text()
