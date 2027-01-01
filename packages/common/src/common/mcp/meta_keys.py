"""Every `_meta` key a DFO server or the harness reads or writes, with its audience.

`host` keys reach the client, whose host keeps `_meta` out of the model's context. The public parent
drops every other key of a result. `request` keys are sent by a caller and never stand on a result.

Names follow the MCP spec's DNS-style namespace. `STEPS_META_KEY` keeps its `dfo/` form because
hosts and the model-view eval read it by that name. No other module spells a key.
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


# `search`'s `/v2` answer, from which the public parent renders the digest again.
SEARCH_ANSWER_META_KEY = "org.one.dfo/search_answer"

# The description of each guide `search`'s answer names, for rendering the digest again.
SEARCH_SKILL_DESCRIPTIONS_META_KEY = "org.one.dfo/search_skill_descriptions"

# Per part of the request, whether its `time` named a closed range of years: the digest names the
# served years of a part that did not.
SEARCH_YEARS_ASKED_META_KEY = "org.one.dfo/search_years_asked"

# The conversation a caller searches in.
SEARCH_CONTEXT_META_KEY = "org.one.dfo/search_context"

# Marks a background mint.
MINT_ADMISSION_META_KEY = "org.one.dfo/mint_admission"

# The platform's resolved revision of the component a reply drew.
RESOLVED_PAYLOAD_META_KEY = "org.one.dfo/resolved_payload"

# The period members a write_component reply states, for the website's cards.
PERIOD_META_KEY = "org.one.dfo/period"

# The values an app client's view binds, which the renderer page merges into the view's state.
VIEW_STATE_META_KEY = "org.one.dfo/view_state"

# The view shell of a component or a refusal notice, which view_hydration.js moves into
# `structuredContent` for the view.
VIEW_SHELL_META_KEY = "org.one.dfo/view_shell"

# The moves a frame admits, for the public parent's `Next:` line.
MOVES_META_KEY = "org.one.dfo/moves"

# A refusal's `{code, retry_mode, fix}`, with `retry_after_s` and `upstream_code` when set.
REFUSAL_META_KEY = "org.one.dfo/refusal"

# Every `run_steps` step as `{id, op, state, code, expansion, handle}`.
STEPS_META_KEY = "dfo/steps"

# A turn's Langfuse session, user and tags.
SESSION_META_KEY = "org.one.dfo/langfuse-session"
USER_META_KEY = "org.one.dfo/langfuse-user"
TAGS_META_KEY = "org.one.dfo/langfuse-tags"

# The whole write_component or describe_component payload, with `write_token` on a create.
COMPONENT_REPLY_META_KEY = "org.one.dfo/component_reply"

# `{component_id, revision}`.
COMPONENT_META_KEY = "org.one.dfo/component"

# `{spec_id, content_version}`, from which the public parent writes the frame line a model copies.
FRAME_REF_META_KEY = "org.one.dfo/frame_ref"

# `download_data`'s `{link, frame_ref, exported_frame_ref}`: the last is the stored version that the
# pair the caller passed names.
EXPORT_META_KEY = "org.one.dfo/export"

# The caveat lines under `warnings:` in a verb's digest, for a step whose digest the answer leaves
# out.
RESULT_CAVEATS_META_KEY = "org.one.dfo/result_caveats"

# `{"period", "rule"}`: the year a verb over `/v2` frames counted its relative years from.
LATEST_YEAR_META_KEY = "org.one.dfo/latest_year"

# How a Studio verb call asks its digest to print lists, `{lines: "counts"}`. The public executor
# calls children with no inbound `_meta`, so no public caller can send it.
DIGEST_LISTS_META_KEY = "org.one.dfo/digest_lists"

# `[start, end)` pairs of 0-based indices into `text.splitlines()`, each one run of list-body lines.
#
# A reader cutting the digest to a bound drops whole runs, the last first, and leaves one count in
# place of runs that touch. It keeps the lines outside them. An empty list says the digest has no
# list lines, and a missing key leaves the cut to the reader.
DIGEST_LIST_LINES_META_KEY = "org.one.dfo/digest_list_lines"

# The role columns of a `/v2` calculation that tell no rows apart, such as a role bound to one
# member. dfo-apis keeps them on a rank or a growth whose call does not name them, so a Studio run
# allows them beside the role keys the plan expects.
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

HARNESS_ONLY: frozenset[str] = frozenset(
    key for key, audience in DECLARED.items() if audience is Audience.HARNESS
)

HOST_KEYS: frozenset[str] = frozenset(
    key for key, audience in DECLARED.items() if audience is Audience.HOST
)
