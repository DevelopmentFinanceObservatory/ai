"""Build the `dfo` skill from its prose templates and the `/mcp` catalogue.

The templates (`template/SKILL.md.in`, `template/references/operations.md.in`) hold the
prose. Every part that states the surface is generated from the code that serves it,
so the skill cannot drift from it:

- the tool signatures, from the catalogue's mounted tools and its `run_steps`, `chart`
  and `describe` schemas (`harness.public_mcp.catalogue.Catalogue`);
- the operation table and the signature block, one row and one line per op, in the
  catalogue's op order, with its gloss and signature, and its types line;
- the role words the macros take, from `harness.public_mcp.ops.roles.ROLE_WORDS`;
- the plan limits, from `harness.public_mcp.tools.steps.run` and the `run_steps` schema;
- the chart recipes, from the `chart` schema's recipe description;
- the worked plans (`worked_plans`), each a `run_steps` argument object that
  `harness.public_mcp.tools.steps.validate.validate_plan` accepts;
- the source-skill index, one line per skill of the Skills API's listing that search
  can name (`SkillSummary.searchable`, `source_skill_lines`), where `skills/list` names
  the advertised ones. Without a listing the skill has no index.

A template names each generated part as `{{name}}`. `fill` refuses a template that
names a part no value fills, or leaves a value unused, so a renamed part fails the
build. The skill is built on its first read, from the catalogue the server reads then
and the Skills API's listing, and again once that build is `MAX_AGE_S` old
(`harness.public_mcp.skill.serve.DfoSkill`).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from importlib import resources
from typing import Any

from data_mcp.skills.client import SKILL_MAIN_FILE, Skill, SkillFile, SkillSummary

from harness.public_mcp.catalogue import (
    CHART,
    DESCRIBE,
    DESCRIBE_SCHEMA,
    GLOSS,
    MAX_DESCRIBE_IDS,
    PASSTHROUGH_TOOLS,
    TOOL_ORDER,
    Catalogue,
    first_sentence,
    signature,
    trim,
)
from harness.public_mcp.ops.roles import ROLE_WORDS
from harness.public_mcp.tools.steps.run import CONCURRENCY, DEFAULT_DEADLINE_S
from harness.public_mcp.tools.steps.validate import FRAME_ARGUMENTS, RUN_STEPS

SKILL_ID = "dfo"
OPERATIONS_FILE = "references/operations.md"
# A digest keeps a skill's description to this many characters.
DESCRIPTION_MAX_CHARS = 160
DESCRIPTION = (
    "How the Development Finance Observatory's tools fit together, from search to a "
    "cited figure and chart, with ids, digests, plans and source skills."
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


def build_skill(
    catalogue: Catalogue, *, source_skills: Sequence[SkillSummary] | None = None
) -> SkillBundle:
    """The `dfo` skill over `catalogue`, indexing `source_skills`; with `None`, the skill
    has no source-skill index.

    Raises `ValueError` when a template and the generated parts disagree, or a worked
    plan's frame placeholder is malformed."""
    parts = generated_parts(catalogue, source_skills=source_skills)
    main = frontmatter_block() + fill(_template(SKILL_MAIN_FILE), parts[SKILL_MAIN_FILE])
    operations = fill(_template(OPERATIONS_FILE), parts[OPERATIONS_FILE])
    return SkillBundle(
        files=(BundleFile(SKILL_MAIN_FILE, main), BundleFile(OPERATIONS_FILE, operations))
    )


def frontmatter_block() -> str:
    """`FRONTMATTER` as the YAML block `SKILL.md` opens with."""
    metadata = FRONTMATTER["metadata"]
    lines = [
        "---",
        f"name: {FRONTMATTER['name']}",
        f"description: {FRONTMATTER['description']}",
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


def generated_parts(
    catalogue: Catalogue, *, source_skills: Sequence[SkillSummary] | None = None
) -> dict[str, dict[str, str]]:
    """Every generated part of each file, by the name its template gives it."""
    index = source_skill_lines(source_skills or ())
    plans = worked_plans()
    steps_schema = catalogue.run_steps_schema()["properties"]["steps"]
    # With no `chart` op the recipes part is empty.
    chart = catalogue.schemas.get(CHART)
    recipes = chart["properties"]["recipe"]["description"] if chart is not None else ""
    return {
        SKILL_MAIN_FILE: {
            "tools": "\n".join(tool_lines(catalogue)),
            "max_steps": str(steps_schema["maxItems"]),
            "ops_table": "\n".join(f"| `{op}` | {gloss} |" for op, gloss in ops_table(catalogue)),
            "source_skill_index": "\n\n" + "\n".join(index) if index else "",
        },
        OPERATIONS_FILE: {
            "max_steps": str(steps_schema["maxItems"]),
            "step_id_pattern": steps_schema["items"]["properties"]["id"]["pattern"],
            "frame_arguments": "`, `".join(FRAME_ARGUMENTS),
            "concurrency": str(CONCURRENCY),
            "deadline_s": str(int(DEFAULT_DEADLINE_S)),
            "signatures": "\n".join(catalogue.signature(op) for op in catalogue.ops),
            "types": catalogue.types_line(),
            "role_words": "\n".join(role_word_lines()),
            "recipes": recipes,
            "describe_ids": str(MAX_DESCRIBE_IDS),
            **{f"plan_{name}": plan_json(plan) for name, plan in plans.items()},
        },
    }


def ops_table(catalogue: Catalogue) -> list[tuple[str, str]]:
    """The operation table's rows: each op `run_steps` runs, with its gloss."""
    return [(op, GLOSS[op]) for op in catalogue.ops]


def source_skill_lines(skills: Sequence[SkillSummary]) -> list[str]:
    """One line per skill search can name, in listing order: its id and the first
    sentence of its description."""
    lines = []
    for skill in skills:
        if not skill.searchable:
            continue
        description = skill.description
        lines.append(
            f"- `{skill.id}`: {first_sentence(description)}" if description else f"- `{skill.id}`"
        )
    return lines


def tool_lines(catalogue: Catalogue) -> list[str]:
    """One signature per listed tool, in listing order, from the schema it lists; `chart`
    only when the catalogue has its op."""
    declared = {
        RUN_STEPS: catalogue.run_steps_schema(),
        DESCRIBE: DESCRIBE_SCHEMA,
    }
    if CHART in catalogue.schemas:
        declared[CHART] = catalogue.op_schema(CHART)
    lines = []
    for name in TOOL_ORDER:
        if name in PASSTHROUGH_TOOLS:
            schema = trim(catalogue.tools[name].parameters)
        elif name in declared:
            schema = declared[name]
        else:
            continue
        lines.append(signature(name, schema, "").removesuffix(": "))
    return lines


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
