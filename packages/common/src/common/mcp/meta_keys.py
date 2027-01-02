"""Every `_meta` key a DFO server or the harness reads or writes, with its audience.

A tool result's content blocks hold text a model reads. A value a machine reader needs
travels in `_meta` under one of these keys, whatever the client and path. Each key has
one audience (`Audience`):

- `harness`: read in process by the harness and the services' own code.
- `host`: reaches the client. MCP hosts keep `_meta` out of the model's context, and an
  MCP Apps renderer or an eval reads it.
- `request`: sent by a caller on a request's `_meta`, never on a result.

The public parent answers at `/mcp/` with the `host` keys of a result alone (`HOST_KEYS`,
`harness.public_mcp.server.middleware.shape_result`), and drops every other key.

A key's name follows the MCP spec's DNS-style namespace, which reserves prefixes whose
second label is `modelcontextprotocol` or `mcp`. `STEPS_META_KEY` keeps its older
`dfo/` form because hosts and the model-view eval read it by that name. No module but
this one spells a key (`packages/common/tests/mcp/test_meta_keys.py`).
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType


class Audience(StrEnum):
    """Who reads a `_meta` key."""

    HARNESS = "harness"
    HOST = "host"
    REQUEST = "request"


# `search`'s `/v2` answer (`data_mcp.search.result`). The public parent renders its
# digest again from it.
SEARCH_ANSWER_META_KEY = "org.one.dfo/search_answer"

# The description of each guide `search`'s `/v2` answer names, as the Skills API list
# serves it, beside `SEARCH_ANSWER_META_KEY` when it names one with a description
# (`data_mcp.search.answer_route.answer_result`). The public parent renders the digest
# again from the two.
SEARCH_SKILL_DESCRIPTIONS_META_KEY = "org.one.dfo/search_skill_descriptions"

# Per part of `search`'s `/v2` request, whether its `time` named a closed range of years,
# beside `SEARCH_ANSWER_META_KEY`: the digest names the served years of a part that did not
# (`data_mcp.search.answer_route.years_asked`). The public parent renders the digest
# again with it.
SEARCH_YEARS_ASKED_META_KEY = "org.one.dfo/search_years_asked"

# The conversation a caller searches in (`data_mcp.search.tool.SearchContext`), sent on
# the request.
SEARCH_CONTEXT_META_KEY = "org.one.dfo/search_context"

# The request mark of a background mint (`data_mcp.get_data.admission`).
MINT_ADMISSION_META_KEY = "org.one.dfo/mint_admission"

# The platform's resolved revision of a component a write_component or
# describe_component reply drew (`presentation_mcp.tools`).
RESOLVED_PAYLOAD_META_KEY = "org.one.dfo/resolved_payload"

# The period members a write_component reply states
# (`presentation_mcp.assembler.contract.period_members`), which the harness reads for
# the website's cards.
PERIOD_META_KEY = "org.one.dfo/period"

# The values an app client's view binds, which the renderer page merges into the view's
# state (`presentation_mcp.views.theme.renderer_html`).
VIEW_STATE_META_KEY = "org.one.dfo/view_state"

# The view shell of a component or a refusal notice: presentation-mcp's write, describe
# and refusal results carry it here for the host, and view_hydration.js moves it into
# `structuredContent` for the view (`liftViewShell`).
VIEW_SHELL_META_KEY = "org.one.dfo/view_shell"

# The moves a frame admits (`common.moves.rules.moves_meta`). The public parent's
# `Next:` line reads them and drops the key (`harness.public_mcp.server.next_line`).
MOVES_META_KEY = "org.one.dfo/moves"

# A refusal's envelope, `{code, retry_mode, fix}` with `retry_after_s` and
# `upstream_code` when set, beside what each server adds (`common.mcp.refusal_result`).
REFUSAL_META_KEY = "org.one.dfo/refusal"

# Every `run_steps` step as `{id, op, state, code, expansion, handle}`
# (`harness.public_mcp.tools.steps.run.StepResult.account`).
STEPS_META_KEY = "dfo/steps"

# A turn's Langfuse session, user and tags, sent to a server on each request
# (`common.telemetry.tracing.turn_call_meta`).
SESSION_META_KEY = "org.one.dfo/langfuse-session"
USER_META_KEY = "org.one.dfo/langfuse-user"
TAGS_META_KEY = "org.one.dfo/langfuse-tags"

# The whole write_component or describe_component payload, the stored intent and
# fact_summary among it, with `write_token` on a create (`presentation_mcp.tools`).
# `chart` and Studio's executor read it.
COMPONENT_REPLY_META_KEY = "org.one.dfo/component_reply"

# `{component_id, revision}` of the component a write_component or describe_component
# reply names, which a view and the model-view eval read.
COMPONENT_META_KEY = "org.one.dfo/component"

# `get_data`'s `{spec_id, content_version}`. The public parent writes the frame line a
# model copies from it (`harness.public_mcp.server.middleware.shape_result`).
FRAME_REF_META_KEY = "org.one.dfo/frame_ref"

# `download_data`'s file: `{link, frame_ref, exported_frame_ref}`, the link as an MCP
# `resource_link` block, the pair the caller passed, and the
# stored version it names (`data_mcp.export.tool`).
EXPORT_META_KEY = "org.one.dfo/export"

# The caveat lines an analysis verb's digest lists under `warnings:`
# (`analysis_mcp.digest.shared.result_warnings_block`), which a `run_steps` step line
# carries for a step whose digest the answer leaves out.
RESULT_CAVEATS_META_KEY = "org.one.dfo/result_caveats"

# The latest year an analysis verb over `/v2` frames counted its relative years from, as
# `{"period", "rule"}` (`analysis_mcp.runner.pipeline`), beside a result whose call states
# one. A Studio run reads the year its rolling steps stand on from it
# (`harness.pipeline.execution.artifacts.declared_latest_year`).
LATEST_YEAR_META_KEY = "org.one.dfo/latest_year"

# How a Studio verb call asks its digest to print lists,
# `{lines: "counts", whole_ranking_rows, whole_ranking_chars}`
# (`analysis_mcp.digest.shared.DigestLists`), sent on the request. The public executor
# calls children with no inbound `_meta`, so no public caller can send it.
DIGEST_LISTS_META_KEY = "org.one.dfo/digest_lists"

# The list lines of a result's digest, as `[start, end)` pairs of 0-based indices into
# `text.splitlines()`, each pair one run of list-body lines (`get_data`'s series lines
# with their estimates sentences, `data_mcp.get_data.statistics_digest.GetDataDigest`, or
# the rows or series of a `/v2` calculation, `analysis_mcp.derive.answer.DerivedDigest`).
# A reader cutting the digest to a bound drops whole runs, the last first, and leaves
# one count in place of runs that touch. The lines outside them (the lead, coverage,
# unit, held, source, caveat and warning lines) are kept up to the reader's ceiling. An
# empty list says the digest holds no list lines. A result without the key leaves the
# reader its own cut.
DIGEST_LIST_LINES_META_KEY = "org.one.dfo/digest_list_lines"

# The role columns of a `/v2` calculation's result that tell none of its rows apart, by its
# definition: a role bound to one member, such as the recipient of a dataset about Kenya, and
# a role that an earlier step cut to one, such as by a filter. dfo-apis keeps them on the rows
# of a rank or a growth, whose call need not name them. A Studio run allows them beside the
# role keys the plan expects (`harness.pipeline.execution.artifacts.holds_the_keys`).
CARRIED_COLUMNS_META_KEY = "org.one.dfo/carried_columns"

DECLARED: Mapping[str, Audience] = MappingProxyType(
    {
        SEARCH_ANSWER_META_KEY: Audience.HARNESS,
        SEARCH_SKILL_DESCRIPTIONS_META_KEY: Audience.HARNESS,
        SEARCH_YEARS_ASKED_META_KEY: Audience.HARNESS,
        SEARCH_CONTEXT_META_KEY: Audience.REQUEST,
        MINT_ADMISSION_META_KEY: Audience.REQUEST,
        RESOLVED_PAYLOAD_META_KEY: Audience.HARNESS,
        PERIOD_META_KEY: Audience.HARNESS,
        VIEW_STATE_META_KEY: Audience.HOST,
        VIEW_SHELL_META_KEY: Audience.HOST,
        MOVES_META_KEY: Audience.HARNESS,
        REFUSAL_META_KEY: Audience.HOST,
        STEPS_META_KEY: Audience.HOST,
        SESSION_META_KEY: Audience.REQUEST,
        USER_META_KEY: Audience.REQUEST,
        TAGS_META_KEY: Audience.REQUEST,
        COMPONENT_REPLY_META_KEY: Audience.HARNESS,
        COMPONENT_META_KEY: Audience.HOST,
        FRAME_REF_META_KEY: Audience.HOST,
        EXPORT_META_KEY: Audience.HOST,
        RESULT_CAVEATS_META_KEY: Audience.HARNESS,
        LATEST_YEAR_META_KEY: Audience.HARNESS,
        DIGEST_LISTS_META_KEY: Audience.REQUEST,
        DIGEST_LIST_LINES_META_KEY: Audience.HARNESS,
        CARRIED_COLUMNS_META_KEY: Audience.HARNESS,
    }
)

# The keys only the harness and the services read.
HARNESS_ONLY: frozenset[str] = frozenset(
    key for key, audience in DECLARED.items() if audience is Audience.HARNESS
)

# The keys the public parent keeps on a result it answers.
HOST_KEYS: frozenset[str] = frozenset(
    key for key, audience in DECLARED.items() if audience is Audience.HOST
)
