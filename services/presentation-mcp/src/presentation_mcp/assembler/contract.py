"""The platform contract: what this service needs from the assembler.

Interface and boundary types only, no implementation. Intents, patches, and
the describe replies are opaque mappings, forwarded without being read, with
two exceptions. `get_frame_view` reads `frame_ref`'s `spec_id` and
`content_version` to build the platform request, and `server.py` lifts
`resolved_payload` out of a `get_component` reply into the tool result's
`_meta`. Refusals are return values, not exceptions; exceptions mean
malfunction and are `server.py`'s concern.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, Protocol

from common.mcp.refusal import RetryMode

# The tool result `_meta` key under which write_component and
# describe_component carry the platform's resolved revision to clients. MCP
# hosts keep `_meta` out of the model's context.
RESOLVED_PAYLOAD_META_KEY = "org.one.dfo/resolved_payload"

# The tool result `_meta` key under which an app client's write_component and
# describe_component result carries the values its view binds. The renderer
# page merges them into the view's state (`theme.renderer_html`).
VIEW_STATE_META_KEY = "org.one.dfo/view_state"

# The tool result `_meta` key under which `/mcp`'s `describe` carries the view shell a
# component's read returned in `structuredContent`, which `/mcp` drops from a tool
# that declares no view. The renderer page draws it when a re-read's result has no
# view of its own (`theme.renderer_html`).
VIEW_SHELL_META_KEY = "org.one.dfo/view_shell"

# The key under which a describe_frame view or a create's reply names the
# version its frame_ref asked for and the one built in its place, when the
# platform no longer holds the one asked for and the call set
# `rebuild_lost_frames`.
FRAME_NOTE_KEY = "frame_note"

# The tool result `_meta` key under which write_component carries the period
# members the platform's write reply states (`period_members`). The harness reads
# them for the website's cards; they stay out of `content` and
# `structuredContent`, so no model reads them. describe_component passes the
# platform's read body to the model whole and carries none here.
PERIOD_META_KEY = "org.one.dfo/period"

# The members of a platform write or read reply that `period_members` reads.
PERIOD_KEYS: tuple[str, ...] = (
    "period_mode",
    "period_start",
    "period_end",
    "latest_periods",
    "period_grain",
)

type PeriodMode = Literal["fixed", "rolling"]
type PeriodGrain = Literal["year", "month", "day"]

_PERIOD_MODES: frozenset[str] = frozenset({"fixed", "rolling"})
_PERIOD_GRAINS: frozenset[str] = frozenset({"year", "month", "day"})


def period_members(body: Mapping[str, Any]) -> dict[str, Any]:
    """The period members a platform write or read reply states, each kept only when it is
    one this service knows: `period_mode` when it is `fixed` or `rolling`, `period_start` and
    `period_end` when both are strings, `latest_periods` when it is a positive int, and
    `period_grain` when it is `year`, `month` or `day`. A member the reply leaves out, sets to
    null or states otherwise, a list or an object included, is left out."""
    members: dict[str, Any] = {}
    mode, grain = body.get("period_mode"), body.get("period_grain")
    # A list or a dict cannot be tested against a set, so each value is a string first.
    if isinstance(mode, str) and mode in _PERIOD_MODES:
        members["period_mode"] = mode
    start, end = body.get("period_start"), body.get("period_end")
    if isinstance(start, str) and isinstance(end, str):
        members["period_start"] = start
        members["period_end"] = end
    latest = body.get("latest_periods")
    if isinstance(latest, int) and not isinstance(latest, bool) and latest > 0:
        members["latest_periods"] = latest
    if isinstance(grain, str) and grain in _PERIOD_GRAINS:
        members["period_grain"] = grain
    return members


# The four limits `ChartLimits` reads from the release document's `limits` table, by
# the `limit_name` a refusal of each states.
_LIMIT_NAMES = (
    "MAX_LINE_CHART_SERIES",
    "MAX_SERIES_PER_COMPONENT",
    "MAX_TABLE_ROWS",
    "MAX_POINTS_PER_SERIES",
)


@dataclass(frozen=True, kw_only=True)
class ChartLimits:
    """dfo-apis' four chart limits, which every chart the harness counts is
    held within (`harness.cards.charts.binding.over_limits`): the series a `line_chart`
    draws (`MAX_LINE_CHART_SERIES`), the series one component draws
    (`MAX_SERIES_PER_COMPONENT`), the rows a `table` draws, series times
    periods (`MAX_TABLE_ROWS`), and the periods one series draws
    (`MAX_POINTS_PER_SERIES`)."""

    line_chart_series: int
    series_per_component: int
    table_rows: int
    points_per_series: int

    @classmethod
    def from_mapping(cls, limits: Mapping[str, Any]) -> ChartLimits:
        """The table a release document's `limits` states, keyed by limit name.

        Names other than the four are ignored. Raises `ValueError` naming the
        limit when one of the four is missing or is not a positive int (a bool
        is not one)."""
        caps: list[int] = []
        for name in _LIMIT_NAMES:
            cap = limits.get(name)
            if not isinstance(cap, int) or isinstance(cap, bool) or cap <= 0:
                msg = f"limit {name} must be a positive integer, got {cap!r}"
                raise ValueError(msg)
            caps.append(cap)
        line_chart_series, series_per_component, table_rows, points_per_series = caps
        return cls(
            line_chart_series=line_chart_series,
            series_per_component=series_per_component,
            table_rows=table_rows,
            points_per_series=points_per_series,
        )


@dataclass(frozen=True, kw_only=True)
class AdmittedRelease:
    """What this service keeps of the release it admitted at startup: its
    `catalog_version`, which each write reply is checked against, and its chart
    `limits`."""

    catalog_version: str
    limits: ChartLimits


class Caller(StrEnum):
    """Who is calling, determined by transport, never by a client claim."""

    EXTERNAL = "external"
    FIRST_PARTY = "first_party"


@dataclass(frozen=True, kw_only=True)
class Ceiling:
    """The limit an `over_ceiling` refusal crossed: `kind`, the unit the limit counts
    (`rows`, `publish_body_bytes`, ...), `cap`, the limit in that unit, and `count`,
    the size that went over it. `cap` and `count` are `None` when the platform states
    neither."""

    kind: str
    cap: int | None = None
    count: int | None = None


@dataclass(frozen=True, kw_only=True)
class Refusal:
    """A structured refusal, built by the assembler.

    `error` stays an open string: the assembler owns the code vocabulary,
    and an enum here would turn every new refusal into a contract change.
    """

    error: str
    retry: RetryMode
    detail: str
    # How a corrected call can succeed, e.g. the legal values for a refused
    # binding. Absent when there is nothing to correct.
    fix: str | Mapping[str, Any] | None = None
    # A JSON Pointer naming the offending field. For a binding refusal this
    # points into the platform's internal normalized shape, not the intent
    # as submitted; it is passed through as received either way.
    pointer: str | None = None
    # Seconds to wait before repeating the call unchanged, on a
    # `retry_after_delay` refusal that names a wait.
    retry_after_s: float | None = None
    # The limit a `resource_exhausted` refusal names, such as `MAX_LINE_CHART_SERIES`,
    # so a caller tells one limit from another without reading `detail`.
    limit_name: str | None = None
    # The ceiling an `over_ceiling` refusal crossed. It is a fact of the call that
    # went over, which a corrected call cannot set, so it stays out of `fix`.
    ceiling: Ceiling | None = None


@dataclass(frozen=True, kw_only=True)
class WriteReply:
    """The reply to a successful create or revise.

    Every field but `resolved_payload` is model vocabulary.
    """

    component_id: str
    revision: int
    # What the component now shows. The shape is per component type.
    fact_summary: Mapping[str, Any]
    # Edits only: each edited field, as {"field": ..., "prior": ..., "new":
    # ...} (or just {"field": ...} when the value isn't disclosed). Empty on
    # a create.
    changed: tuple[Mapping[str, Any], ...] = ()
    # The platform's resolved revision, the stamped envelope `{schema_version,
    # catalog_version, component_id, revision, provenance, component}`,
    # verbatim. Not model vocabulary. `server.py` moves it into the tool
    # result's `_meta`. `None` when the platform's reply carried none.
    resolved_payload: Mapping[str, Any] | None = None
    # Creates only: the component's write token (`cmw_...`), which the
    # platform returns once and requires on every revise. Model vocabulary on
    # a create result alone. `server.py` keeps it out of `_meta` and out of
    # the Prefab shell. `None` on a revise.
    write_token: str | None = None
    # Creates only: the sentence naming the version the intent's frame_ref
    # asked for and the one built in its place, when the platform no longer
    # held the one asked for. Model vocabulary, under
    # `FRAME_NOTE_KEY`. `None` otherwise.
    frame_note: str | None = None
    # Whether the span of periods the revision draws stays put (`fixed`) or
    # moves with newer data (`rolling`), the window it draws, that window's
    # grain, and for a window of the latest N periods that count, as the
    # platform states them (`period_members`). `server.py` moves them into
    # the tool result's `_meta` under `PERIOD_META_KEY`, out of the model
    # vocabulary. Each is `None` when the platform's reply carried no value
    # this service knows.
    period_mode: PeriodMode | None = None
    period_start: str | None = None
    period_end: str | None = None
    latest_periods: int | None = None
    period_grain: PeriodGrain | None = None


class Assembler(Protocol):
    """The five calls this service makes on the platform."""

    async def create_component(
        self,
        *,
        intent: Mapping[str, Any],
        caller: Caller,
        rebuild_lost_frames: bool = False,
    ) -> WriteReply | Refusal:
        """Resolve a complete intent against its frame and mint revision 1.

        With `rebuild_lost_frames`, a frame_ref the platform no longer holds is
        built again, a `spec_` frame at its newest version when that read holds
        its rows and otherwise at the current frame of its rendering, and an
        `ops_` frame from its recipe on current data. The reply names both pairs
        under `FRAME_NOTE_KEY` when they differ. A `spec_` frame it cannot build
        refuses `rendering_not_recorded`.
        """
        ...

    async def revise_component(
        self,
        *,
        component_id: str,
        patch: Mapping[str, Any],
        write_token: str,
        caller: Caller,
    ) -> WriteReply | Refusal:
        """Merge a patch into the stored intent, re-resolve, mint the next revision.

        `write_token` is the token the component's create returned. The
        platform refuses a missing or wrong one with `write_refused`.
        """
        ...

    async def get_frame_view(
        self,
        *,
        frame_ref: Mapping[str, Any],
        dimension: str | None = None,
        query: str | None = None,
        rebuild_lost_frames: bool = False,
    ) -> Mapping[str, Any] | Refusal:
        """What the frame holds: dimensions, values, coverage.

        Reads `frame_ref["spec_id"]` and `frame_ref["content_version"]` to
        address the platform request. A `spec_` id with no content_version
        reads its newest version, which the view names. With
        `rebuild_lost_frames`, a pair the platform no longer holds is built
        again as `create_component` builds it, and the view names both
        pairs under `FRAME_NOTE_KEY` when they differ.
        `dimension` narrows the view to one dimension's values. `query`
        filters those values.
        """
        ...

    async def get_component(
        self,
        *,
        component_id: str,
        revision: int | None = None,
    ) -> Mapping[str, Any] | Refusal:
        """A stored intent and its facts, current or at an older revision.

        The platform's body also carries that revision's `resolved_payload`
        envelope, which `server.py` moves into the tool result's `_meta`.
        """
        ...

    async def release(self) -> Mapping[str, Any]:
        """The catalog release the assembler is running.

        Its `schema_version` is checked against this deployment's admission
        bound at startup, and its `intent_schemas_tolerant` is what the tool
        schemas are assembled from. Not model-facing: raises on failure
        rather than returning a `Refusal`, the one call on this Protocol
        that does.
        """
        ...
