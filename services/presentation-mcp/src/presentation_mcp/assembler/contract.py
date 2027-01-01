"""What this service needs from the platform. Intents, patches and describe replies are opaque,
except for a `frame_ref`'s pair and a reply's `resolved_payload`. A refusal is a return value,
and an exception means a malfunction.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, Protocol

from common.mcp.refusal import RetryMode

# The key under which a reply names the version its `frame_ref` asked for and the one built in its
# place.
FRAME_NOTE_KEY = "frame_note"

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
    """The period members `body` states. One in a form this service does not know is left out."""
    members: dict[str, Any] = {}
    mode, grain = body.get("period_mode"), body.get("period_grain")
    # A list or a dict cannot be tested against a set.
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


_LIMIT_NAMES = (
    "MAX_LINE_CHART_SERIES",
    "MAX_SERIES_PER_COMPONENT",
    "MAX_TABLE_ROWS",
    "MAX_POINTS_PER_SERIES",
)


@dataclass(frozen=True, kw_only=True)
class ChartLimits:
    """dfo-apis' four chart limits. A table's rows are series times periods."""

    line_chart_series: int
    series_per_component: int
    table_rows: int
    points_per_series: int

    @classmethod
    def from_mapping(cls, limits: Mapping[str, Any]) -> ChartLimits:
        """Raises `ValueError` naming a limit that is missing or is not a positive int. A bool is
        not one.
        """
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
    catalog_version: str
    limits: ChartLimits


class Caller(StrEnum):
    """Who is calling, determined by transport, never by a client claim."""

    EXTERNAL = "external"
    FIRST_PARTY = "first_party"


@dataclass(frozen=True, kw_only=True)
class Refusal:
    """A structured refusal. `error` is an open string, since an enum would make every new refusal
    of the platform a contract change.
    """

    error: str
    retry: RetryMode
    detail: str
    # How a corrected call can succeed, such as the legal values.
    fix: str | Mapping[str, Any] | None = None
    # A JSON Pointer to the offending field. For a binding refusal it points into the platform's
    # normalised shape, not the intent as submitted.
    pointer: str | None = None
    # The query parameter or header a `/v2` problem names in place of a pointer.
    parameter: str | None = None
    retry_after_s: float | None = None


@dataclass(frozen=True, kw_only=True)
class WriteReply:
    """The reply to a create or revise. Every field but `resolved_payload` and `description` is for
    the model.
    """

    component_id: str
    revision: int
    fact_summary: Mapping[str, Any]
    # Each edited field as `{"field", "prior", "new"}`, or `{"field"}` when the value is not
    # disclosed.
    changed: tuple[Mapping[str, Any], ...] = ()
    # The platform's stamped revision, as it came, for the tool result's `_meta`.
    resolved_payload: Mapping[str, Any] | None = None
    # Creates only. The platform returns it once and requires it on every revise. It is kept out of
    # the Prefab shell.
    write_token: str | None = None
    warnings: list[dict[str, Any]] | None = None
    caller_text: Mapping[str, Any] | None = None
    tokenless: bool | None = None
    native_component: Mapping[str, Any] | None = None
    # Creates only: names the version asked for and the one built in its place.
    frame_note: str | None = None
    # The span of periods the revision draws, which moves with newer data when `rolling`. It goes
    # into `_meta`, not to the model.
    period_mode: PeriodMode | None = None
    period_start: str | None = None
    period_end: str | None = None
    latest_periods: int | None = None
    period_grain: PeriodGrain | None = None
    # What the card shows and how its figures were made, in the platform's words. It goes into
    # `_meta`, and no text states it.
    description: Mapping[str, Any] | None = None


class Assembler(Protocol):
    async def create_component(
        self,
        *,
        intent: Mapping[str, Any],
        caller: Caller,
        rebuild_lost_frames: bool = False,
        content_keyed: bool = False,
    ) -> WriteReply | Refusal:
        """Mint revision 1 from a complete intent.

        With `content_keyed`, `frame_ref` must be a whole pair, so that an identical create returns
        the component the first one stored. With `rebuild_lost_frames`, a version the platform no
        longer has is built again.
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
        """Merge a patch into the stored intent and mint the next revision. `write_token` is an
        older component's. A `/v2` component has none, since the platform reads the visitor
        credential.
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
        """What the frame has: dimensions, values and coverage. A `spec_` id with no
        `content_version` reads its newest version, which the view names.
        """
        ...

    async def get_component(
        self,
        *,
        component_id: str,
        revision: int | None = None,
    ) -> Mapping[str, Any] | Refusal: ...

    async def release(self) -> Mapping[str, Any]:
        """The catalog release the assembler is running. It raises on failure, where the other calls
        return a `Refusal`.
        """
        ...
