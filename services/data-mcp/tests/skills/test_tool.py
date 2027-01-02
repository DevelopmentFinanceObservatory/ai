"""Tests for the `get_skill` tool: SKILL.md, the file list, the SEP-2640 entry, and refusals."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest
from common.service.supplied_call import HARNESS_MCP_CLIENT, supplying_call
from data_mcp.server import mcp
from data_mcp.skills import client as skills_client
from data_mcp.skills import read_log as skill_read_log
from data_mcp.skills.client import PAGE_CHARS
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.skill_bundle import (
    REFERENCES,
    SKILL_ID,
    SKILL_MD,
    ServeSkills,
    digest_of,
    get_skill,
    refusal_of,
    skill_files,
)
from ..support.upstream_client import text_of

pytestmark = pytest.mark.usefixtures("native_readers")

# `SKILL.md` past its front matter, which `search` gives as the skill's description.
_BODY = "# ODA concepts\n\nRead references/core-oda.md first.\n"


# A served skill


async def test_skill_md_renders_verbatim_past_its_front_matter_then_the_file_list(
    serve_skills: ServeSkills,
) -> None:
    serve_skills()

    result = await get_skill()

    assert result.is_error is False
    assert [block.type for block in result.content] == ["text"]
    assert text_of(result) == (
        _BODY
        + "\n"
        + 'Files in this skill; read one with get_skill(skill_id="oda-concepts", path=…):\n'
        + "- references/core-oda.md (5.5 KB)\n"
        + "- references/donor-groupings.md (32 B)"
    )


async def test_the_structured_result_is_the_sep_2640_skill_entry(
    serve_skills: ServeSkills,
) -> None:
    serve_skills()

    result = await get_skill()

    # The front matter is parsed as YAML, so `version: 1.10` reads as the number `1.1`.
    assert result.structured_content == {
        "uri": "skill://oda-concepts/SKILL.md",
        "frontmatter": {
            "name": SKILL_ID,
            "description": "Core ODA concepts: grant equivalents.",
            "version": 1.1,
        },
        "resources": [
            {
                "uri": f"skill://oda-concepts/{path}",
                "digest": digest_of(text),
                "size": len(text.encode()),
            }
            for path, text in skill_files().items()
        ],
    }


@pytest.mark.parametrize(
    "content_text",
    [
        "# ODA concepts\n\nNo front matter.\n",
        "---\nname: oda-concepts\ndescription: x\ndate: 2026-11-30\n---\n\n# ODA concepts\n",
        "---\nname: other\ndescription: x\n---\n\n# ODA concepts\n",
        "---\nname: oda-concepts\ndescription: " + "x" * 1025 + "\n---\n\n# ODA concepts\n",
    ],
    ids=["no-front-matter", "yaml-date", "other-name", "long-description"],
)
async def test_a_skill_md_fastmcp_cannot_read_still_returns_its_text_without_structured_content(
    serve_skills: ServeSkills,
    content_text: str,
) -> None:
    serve_skills(altered={SKILL_ID: {"content_text": content_text}})

    result = await get_skill()

    assert not result.is_error
    assert text_of(result).startswith("# ODA concepts\n")
    assert result.structured_content is None


async def test_an_unreadable_entry_warns_once_naming_the_tool_and_that_the_text_is_served(
    serve_skills: ServeSkills,
    caplog: pytest.LogCaptureFixture,
) -> None:
    skills_client._warned_unreadable_entries.clear()
    serve_skills(altered={SKILL_ID: {"content_text": "# ODA concepts\n\nNo front matter.\n"}})

    with caplog.at_level(logging.WARNING, logger="data_mcp.skills.client"):
        await get_skill()
        await get_skill()

    [record] = [r for r in caplog.records if r.name == "data_mcp.skills.client"]
    assert isinstance(record.args, tuple)
    assert record.args[:3] == (SKILL_ID, "get_skill", "it serves its text without an entry")


async def test_a_skill_with_no_other_files_renders_skill_md_alone(
    serve_skills: ServeSkills,
) -> None:
    serve_skills({SKILL_ID: skill_files(references={})})

    result = await get_skill()

    assert text_of(result) == _BODY
    assert len(result.content) == 1


async def test_a_long_skill_md_returns_its_first_page_naming_the_next_call(
    serve_skills: ServeSkills,
) -> None:
    line = "x" * 99 + "\n"
    head = "---\nname: oda-concepts\ndescription: x\n"
    # A YAML comment pads the front matter to whole 100-character lines.
    comment = "#" + "x" * (-(len(head) + 6) % 100) + "\n"
    content_text = head + comment + "---\n" + line * (PAGE_CHARS // len(line) + 50)

    serve_skills({SKILL_ID: skill_files(content_text=content_text, references={})})

    result = await get_skill()

    # The page leaves the front matter out, and its offsets count it in.
    page_end = PAGE_CHARS
    body_start = content_text.index("---\n", 4) + 4
    assert text_of(result) == (
        content_text[body_start:page_end]
        + f"\nThis page ends at character {page_end:,} of {len(content_text):,}. Read the rest "
        + f'with get_skill(skill_id="oda-concepts", path="SKILL.md", offset={page_end}, '
        + f'digest="{digest_of(content_text)}").'
    )


# The public description says what a call returns and what `path`, `offset` and
# `digest` do, in a few sentences.
DESCRIPTION_CEILING = 330


async def test_the_description_stays_short() -> None:
    tools = {tool.name: tool for tool in await mcp.list_tools(run_middleware=False)}

    assert len(tools["get_skill"].description or "") <= DESCRIPTION_CEILING
    assert "get_skill_file" not in tools


async def test_the_path_parameter_says_a_refused_file_is_not_retried_under_a_guess() -> None:
    tools = {tool.name: tool for tool in await mcp.list_tools(run_middleware=False)}

    path = tools["get_skill"].parameters["properties"]["path"]
    assert "not retried under a guessed path" in path["description"]


# A file, by path

_CORE = "references/core-oda.md"


def _long_text() -> str:
    """Three pages of 100-character lines, the last one short."""
    line = "y" * 99 + "\n"
    return line * (2 * PAGE_CHARS // len(line) + 7)


async def test_a_reference_is_served_verbatim_with_its_digest_and_size(
    serve_skills: ServeSkills,
) -> None:
    serve_skills()

    result = await get_skill(path=_CORE)

    text = REFERENCES[_CORE]
    assert text_of(result) == text
    assert result.structured_content == {
        "uri": f"skill://{SKILL_ID}/{_CORE}",
        "path": _CORE,
        "size": len(text.encode()),
        "digest": digest_of(text),
        "offset": 0,
        "next_offset": None,
    }


async def test_skill_md_itself_is_accepted(
    serve_skills: ServeSkills,
) -> None:
    serve_skills()

    result = await get_skill(path="SKILL.md")

    assert text_of(result) == _BODY


async def test_a_long_file_pages_by_its_digest_to_the_end_skipping_nothing(
    serve_skills: ServeSkills,
) -> None:
    text = _long_text()
    serve_skills({SKILL_ID: skill_files(references={_CORE: text})})

    digest = digest_of(text)

    first = await get_skill(path=_CORE)
    assert first.structured_content is not None
    assert first.structured_content["next_offset"] == PAGE_CHARS
    assert text_of(first).endswith(
        f'get_skill(skill_id="{SKILL_ID}", path="{_CORE}", offset={PAGE_CHARS}, digest="{digest}").'
    )

    second = await get_skill(path=_CORE, offset=PAGE_CHARS, digest=digest)
    assert second.structured_content is not None
    assert second.structured_content["offset"] == PAGE_CHARS
    assert second.structured_content["next_offset"] == 2 * PAGE_CHARS

    third = await get_skill(path=_CORE, offset=2 * PAGE_CHARS, digest=digest)
    assert third.structured_content is not None
    assert third.structured_content["next_offset"] is None
    assert text_of(third) == text[2 * PAGE_CHARS :]


async def test_a_page_breaks_at_the_last_line_break_in_its_second_half(
    serve_skills: ServeSkills,
) -> None:
    text = "a" * 20_000 + "\n" + "b" * 20_000
    serve_skills({SKILL_ID: skill_files(references={_CORE: text})})

    result = await get_skill(path=_CORE)

    assert result.structured_content is not None
    assert result.structured_content["next_offset"] == 20_001
    assert text_of(result).startswith("a" * 20_000 + "\n\nThis page ends at character 20,001")


async def test_a_page_with_no_line_break_in_its_second_half_cuts_at_the_page_size(
    serve_skills: ServeSkills,
) -> None:
    text = "a" * 10_000 + "\n" + "b" * 30_000
    serve_skills({SKILL_ID: skill_files(references={_CORE: text})})

    result = await get_skill(path=_CORE)

    assert result.structured_content is not None
    assert result.structured_content["next_offset"] == PAGE_CHARS
    assert text_of(result).startswith(text[:PAGE_CHARS] + "\n\nThis page ends")


async def test_an_empty_file_reads_as_one_empty_page(
    serve_skills: ServeSkills,
) -> None:
    serve_skills({SKILL_ID: skill_files(references={_CORE: ""})})

    result = await get_skill(path=_CORE)

    assert result.is_error is False
    assert result.structured_content is not None
    assert result.structured_content["next_offset"] is None


async def test_a_continuation_on_a_changed_file_refuses_with_the_restart_call(
    serve_skills: ServeSkills,
) -> None:
    text = _long_text()

    serve_skills({SKILL_ID: skill_files(references={_CORE: text})})

    result = await get_skill(
        path=_CORE,
        offset=PAGE_CHARS,
        digest="sha256:" + "0" * 64,
    )

    refusal = refusal_of(result)
    restart = f'get_skill(skill_id="{SKILL_ID}", path="{_CORE}", offset=0)'
    assert refusal["code"] == "upstream_version_changed"
    assert refusal["retry_mode"] == "refresh_then_retry"
    assert refusal["fix"]["digest"] == digest_of(text)
    assert refusal["fix"]["restart"] == restart
    assert restart in text_of(result)


async def test_a_path_the_manifest_lacks_refuses_pointing_at_get_skill(
    serve_skills: ServeSkills,
) -> None:
    serve_skills()

    result = await get_skill(path="references/guessed.md")

    refusal = refusal_of(result)
    assert refusal["code"] == "skill_resource_not_found"
    assert refusal["retry_mode"] == "correct_and_retry"
    assert refusal["fix"] == {
        "skill_id": SKILL_ID,
        "path": "references/guessed.md",
        "next_step": "get_skill",
    }
    assert "do not retry under a guessed path" in text_of(result)


async def test_an_unknown_skill_refuses_skill_not_found(
    serve_skills: ServeSkills,
) -> None:
    serve_skills()

    result = await get_skill(skill_id="no-such-skill", path="SKILL.md")

    assert refusal_of(result)["code"] == "skill_not_found"


@pytest.mark.parametrize("offset", [len(SKILL_MD), len(SKILL_MD) + 1])
async def test_an_offset_at_or_past_the_end_refuses_request_invalid(
    serve_skills: ServeSkills, offset: int
) -> None:
    serve_skills()

    result = await get_skill(path="SKILL.md", offset=offset, digest=digest_of(SKILL_MD))

    refusal = refusal_of(result)
    assert refusal["code"] == "request_invalid"
    assert refusal["fix"]["problems"][0].startswith("offset: ")


@pytest.mark.parametrize(
    "path", ["../SKILL.md", "/references/core-oda.md", "references\\core-oda.md", "references/"]
)
async def test_a_malformed_path_refuses_request_invalid(
    serve_skills: ServeSkills, path: str
) -> None:
    serve_skills()

    result = await get_skill(path=path)

    refusal = refusal_of(result)
    assert refusal["code"] == "request_invalid"
    assert refusal["fix"]["problems"][0].startswith("path: ")


async def test_a_continuation_without_a_digest_refuses_request_invalid(
    serve_skills: ServeSkills,
) -> None:
    """Without the digest a continuation could join pages of two revisions of the file."""
    serve_skills()

    result = await get_skill(path=_CORE, offset=PAGE_CHARS)

    refusal = refusal_of(result)
    assert refusal["code"] == "request_invalid"
    assert refusal["fix"]["problems"][0].startswith("digest: ")
    assert f'get_skill(skill_id="{SKILL_ID}", path="{_CORE}", offset=0)' in (refusal["message"])


async def test_a_malformed_digest_refuses_request_invalid(
    serve_skills: ServeSkills,
) -> None:
    serve_skills()

    result = await get_skill(path=_CORE, offset=1, digest="md5:abc")

    refusal = refusal_of(result)
    assert refusal["code"] == "request_invalid"
    assert refusal["fix"]["problems"][0].startswith("digest: ")


async def test_an_offset_without_a_path_refuses_request_invalid(
    serve_skills: ServeSkills,
) -> None:
    serve_skills()

    result = await get_skill(offset=PAGE_CHARS, digest=digest_of(SKILL_MD))

    refusal = refusal_of(result)
    assert refusal["code"] == "request_invalid"
    assert refusal["fix"]["problems"][0].startswith("path: ")


# Refusals


async def test_an_unknown_id_refuses_skill_not_found_pointing_at_search(
    serve_skills: ServeSkills,
) -> None:
    serve_skills()

    result = await get_skill(skill_id="no-such-skill")

    refusal = refusal_of(result)
    assert refusal["code"] == "skill_not_found"
    assert refusal["retry_mode"] == "correct_and_retry"
    assert refusal["fix"] == {"skill_id": "no-such-skill", "next_step": "search"}
    assert "search result" in text_of(result)


@pytest.mark.parametrize("skill_id", ["dc/skill/x", "has space", "..", "ODA-Concepts", "a--b"])
async def test_a_malformed_id_refuses_request_invalid(
    serve_skills: ServeSkills, skill_id: str
) -> None:
    serve_skills()

    result = await get_skill(skill_id=skill_id)

    refusal = refusal_of(result)
    assert refusal["code"] == "request_invalid"
    assert refusal["fix"]["problems"][0].startswith("skill_id: ")


async def test_the_healthz_route_name_refuses_skill_not_found(
    serve_skills: ServeSkills,
) -> None:
    serve_skills()

    result = await get_skill(skill_id="healthz")

    assert refusal_of(result)["code"] == "skill_not_found"


# The skill.read log line


async def test_a_load_logs_one_skill_read_line_from_an_outside_client(
    serve_skills: ServeSkills,
    read_lines: Callable[[], list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(skill_read_log, "current_turn", lambda: "ignored-outside-the-harness")
    monkeypatch.setattr(skill_read_log, "current_mcp_client", lambda: "test-client")

    serve_skills()

    await get_skill()

    assert read_lines() == [
        {
            "event": "skill.read",
            "skill_id": SKILL_ID,
            "path": "SKILL.md",
            "kind": "load",
            "outcome": "ok",
            "surface": "external",
            "caller": None,
            "turn": None,
            "client": "test-client",
            "via": "tool",
        }
    ]


async def test_a_harness_read_logs_studio_and_its_turn(
    serve_skills: ServeSkills,
    read_lines: Callable[[], list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read the harness makes in process, with no HTTP request
    (`common.service.supplied_call`), is Studio's, and names the harness's client."""
    monkeypatch.setattr(skill_read_log, "current_turn", lambda: "turn-1")

    serve_skills()

    with supplying_call(meta=None, on_progress=None):
        await get_skill(path=_CORE)

    [line] = read_lines()
    assert (line["surface"], line["turn"], line["client"], line["kind"], line["path"]) == (
        "studio",
        "turn-1",
        HARNESS_MCP_CLIENT,
        "file",
        _CORE,
    )


async def test_a_paged_read_logs_once_at_offset_zero(
    serve_skills: ServeSkills,
    read_lines: Callable[[], list[dict[str, Any]]],
) -> None:
    serve_skills({SKILL_ID: skill_files(references={_CORE: _long_text()})})

    digest = digest_of(_long_text())

    await get_skill(path=_CORE)
    await get_skill(path=_CORE, offset=PAGE_CHARS, digest=digest)
    await get_skill(path=_CORE, offset=2 * PAGE_CHARS, digest=digest)

    assert [line["outcome"] for line in read_lines()] == ["ok"]


@pytest.mark.parametrize(
    ("skill_id", "path"),
    [
        ("no-such-skill", None),
        ("Not A Skill", None),
        (SKILL_ID, "../etc.md"),
        ("no-such", _CORE),
        (SKILL_ID, "_manifest"),
    ],
    ids=["unknown_id", "malformed_id", "malformed_path", "unknown_id_with_path", "manifest_path"],
)
async def test_a_refused_unresolved_read_logs_null_skill_id_and_path(
    serve_skills: ServeSkills,
    read_lines: Callable[[], list[dict[str, Any]]],
    skill_id: str,
    path: str | None,
) -> None:
    arguments = {"skill_id": skill_id, **({} if path is None else {"path": path})}

    serve_skills()

    await get_skill(**arguments)

    [line] = read_lines()
    assert line["outcome"] in {"skill_not_found", "request_invalid"}
    assert (line["skill_id"], line["path"]) == (None, None)


async def test_a_stale_digest_at_offset_zero_logs_the_skill_id_and_a_null_path(
    serve_skills: ServeSkills,
    read_lines: Callable[[], list[dict[str, Any]]],
) -> None:
    serve_skills({SKILL_ID: skill_files(references={_CORE: _long_text()})})

    await get_skill(
        path=_CORE,
        digest="sha256:" + "0" * 64,
    )

    [line] = read_lines()
    assert line["outcome"] == "upstream_version_changed"
    assert (line["skill_id"], line["path"]) == (SKILL_ID, None)


async def test_a_file_the_skill_lacks_logs_the_skill_id_and_a_null_path(
    serve_skills: ServeSkills,
    read_lines: Callable[[], list[dict[str, Any]]],
) -> None:
    serve_skills()

    await get_skill(path="references/guessed.md")

    [line] = read_lines()
    assert line["outcome"] == "skill_resource_not_found"
    assert (line["skill_id"], line["path"]) == (SKILL_ID, None)


async def test_a_digest_without_a_path_at_offset_zero_logs_a_refused_load(
    serve_skills: ServeSkills,
    read_lines: Callable[[], list[dict[str, Any]]],
) -> None:
    serve_skills()

    result = await get_skill(digest=digest_of(SKILL_MD))

    [line] = read_lines()
    assert refusal_of(result)["code"] == "request_invalid"
    assert (line["kind"], line["outcome"]) == ("load", "request_invalid")
    assert (line["skill_id"], line["path"]) == (None, None)


async def test_a_manifest_path_through_the_tool_logs_kind_file(
    serve_skills: ServeSkills,
    read_lines: Callable[[], list[dict[str, Any]]],
) -> None:
    serve_skills()

    await get_skill(path="_manifest")

    [line] = read_lines()
    assert line["kind"] == "file"


def test_a_guide_whose_files_do_not_open_with_skill_md_is_not_loaded(
    serve_skills: ServeSkills,
) -> None:
    """Digits sort before `SKILL.md`, whose record the manifest must list first."""
    with pytest.raises(ValueError, match=r"the manifest does not open with SKILL\.md"):
        serve_skills({SKILL_ID: skill_files(references={"01-intro.md": "# Intro\n"})})
