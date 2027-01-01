"""The tool text data-mcp publishes, checked against apis' `GET /api/graph/capabilities`. A claim is
a sentence with the verb "resolve". A negated claim may name no resolvable kind, and an "only"
claim must name every one. The checks read words, so they miss a claim without the verb.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from data_mcp.server import mcp
from fastmcp import Client
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

_FIXTURES = Path(__file__).parent / "fixtures"
_CAPABILITIES = json.loads((_FIXTURES / "upstream" / "graph_api_capabilities.json").read_text())
_SCHEMA = json.loads((_FIXTURES / "upstream" / "graph_api_schema.json").read_text())

_RESOLVABLE = frozenset(_SCHEMA["schemas"]["resolve_request"]["properties"]["kinds"]["default"])
_UNRESOLVABLE = frozenset(_CAPABILITIES["kinds"]) - _RESOLVABLE

# `other` is the kind of a node nothing else classes, which text never names.
_KIND_WORDS: dict[str, tuple[str, ...]] = {
    "country": ("country", "countries"),
    "continent": ("continent", "continents"),
    "subregion": ("subregion", "subregions"),
    "continental_union": ("continental union", "continental unions"),
    "place_other": ("place below a country", "places below a country"),
    "aggregate": ("aggregate", "aggregates"),
    "organisation": (
        "organisation",
        "organisations",
        "organization",
        "organizations",
        "World Bank",
    ),
    "group": ("group", "groups", "G7"),
    "stat_var": ("StatVar", "StatVars", "statistical variable", "statistical variables"),
    "code_system": ("code system", "code systems"),
    "code": ("code", "codes"),
    "unit": ("unit", "units"),
    "source": ("source", "sources"),
    "dataset": ("dataset", "datasets"),
    "provenance": ("provenance", "provenances"),
    "other": (),
}

_CLAIM = re.compile(r"\bresolves?\b", re.IGNORECASE)
_NEGATION = re.compile(r"\b(?:never|not|cannot|can't|won't|doesn't|don't)\b", re.IGNORECASE)
_ONLY = re.compile(r"\bonly\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.;!?])\s+")


def _kind_pattern(kind: str) -> re.Pattern[str]:
    words = "|".join(re.escape(word) for word in _KIND_WORDS[kind])
    return re.compile(rf"\b(?:{words})\b", re.IGNORECASE)


def _claims(text: str) -> list[str]:
    sentences = _SENTENCE_END.split(" ".join(text.replace("`", "").split()))
    return [sentence for sentence in sentences if _CLAIM.search(sentence)]


def _named_kinds(sentence: str) -> set[str]:
    return {
        kind for kind in _KIND_WORDS if _KIND_WORDS[kind] and _kind_pattern(kind).search(sentence)
    }


def _restriction_errors(text: str) -> list[str]:
    errors = []
    for sentence in _claims(text):
        named = _named_kinds(sentence)
        if _NEGATION.search(sentence) and (denied := named & _RESOLVABLE):
            errors.append(f"denies {sorted(denied)}: {sentence!r}")
        elif _ONLY.search(sentence) and named and (left_out := _RESOLVABLE - named):
            errors.append(f"'only' leaves out {sorted(left_out)}: {sentence!r}")
    return errors


def _schema_descriptions(schema: Any) -> list[str]:
    if isinstance(schema, dict):
        own = [schema["description"]] if isinstance(schema.get("description"), str) else []
        return own + [d for value in schema.values() for d in _schema_descriptions(value)]
    if isinstance(schema, list):
        return [d for value in schema for d in _schema_descriptions(value)]
    return []


async def _published_texts() -> dict[str, str]:
    async with Client(mcp) as client:
        tools = await client.list_tools()
    return {
        tool.name: "\n\n".join([tool.description or "", *_schema_descriptions(tool.input_schema)])
        for tool in tools
    }


def test_the_snapshots_agree_on_the_resolvable_kinds() -> None:
    assert _RESOLVABLE
    assert _RESOLVABLE <= set(_CAPABILITIES["resolve_kinds"]) <= set(_CAPABILITIES["kinds"])


def test_every_kind_has_words() -> None:
    assert set(_KIND_WORDS) == set(_CAPABILITIES["kinds"])
    assert all(_KIND_WORDS[kind] for kind in _RESOLVABLE)


async def test_no_tool_text_denies_a_kind_resolve_answers() -> None:
    texts = await _published_texts()

    assert {name: _restriction_errors(text) for name, text in texts.items()} == {
        name: [] for name in texts
    }
