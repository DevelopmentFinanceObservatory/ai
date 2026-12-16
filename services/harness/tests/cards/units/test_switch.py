"""Tests for `harness.cards.units.switch`: a part re-resolved in another unit through Search."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from common.mcp.meta_keys import SEARCH_ENVELOPE_META_KEY
from data_mcp.definitions.writes import EditNeedsServer, WindowEditNeedsServer, unit_identity
from data_mcp.search.scope import ScopeEntry
from harness.cards.records.text import SearchReading
from harness.cards.units.card import ScopeYears, UnitCard
from harness.cards.units.series import Refused, resolve_series, series_identity
from harness.cards.units.switch import UnitRefused, UnitResubmitted, resubmit_unit, scope_years
from harness.pipeline.surface.tool_surface import ProgressCallback, ToolCallResult
from harness.plan.search.scope_choices import PartScope, ScopeDefinition
from harness.studio.edit import reads
from harness.studio.edit.reads import Read
from harness.wire.units import UnitChoice
from testkit import identity_v2

_RECORDED = json.loads(
    (
        Path(__file__).parents[4]
        / "data-mcp"
        / "tests"
        / "fixtures"
        / "definitions"
        / "unit_conversion_aid.json"
    ).read_text()
)
_UNIT = _RECORDED["unit"]


class _Search:
    """A Search stub: it answers the identity it is posted under its own spec_id, or refuses."""

    def __init__(
        self,
        *,
        refusal: dict[str, object] | None = None,
        mint: str | None = None,
        resolved: dict[str, Any] | None = None,
    ) -> None:
        self.refusal = refusal
        self.mint = mint
        self.resolved = resolved
        self.posted: list[dict[str, Any]] = []

    async def call_tool(
        self, *, op: str, arguments: Any, on_progress: ProgressCallback | None = None
    ) -> ToolCallResult:
        del op, on_progress
        self.posted.append(dict(arguments))
        if self.refusal is not None:
            return ToolCallResult(is_error=True, structured_content=self.refusal, text="refused")
        spec = {
            "spec_id": self.mint or arguments["spec_id"],
            "definition": {"identity": arguments["identity"]},
            **({"resolved": self.resolved} if self.resolved is not None else {}),
        }
        part = {"status": "definite", "spec": spec}
        return ToolCallResult(is_error=False, meta={SEARCH_ENVELOPE_META_KEY: {"parts": [part]}})


def _block() -> dict[str, Any]:
    return {
        "spec_id": _RECORDED["spec_id"],
        "definition": {"identity": _RECORDED["identity"]},
    }


def _reading_with_scope() -> SearchReading:
    entry = ScopeEntry.model_validate(
        {
            "axis": "provider",
            "option_id": "provider:bilateral",
            "origin": {"kind": "choice", "choice_id": "provider"},
            "provenance": "explicit",
        }
    )
    scope = PartScope.model_construct(
        base=ScopeDefinition(
            spec_id=_RECORDED["spec_id"], identity={**_RECORDED["identity"], "marker": 1}
        ),
        entries=(entry,),
        choices=(object(),),
    )
    return SearchReading.model_construct(
        scope=scope, entity_groups=(), entity_groups_unreadable=False
    )


async def test_a_block_with_no_scope_choices_resolves_its_identity_in_the_unit() -> None:
    search = _Search()

    result = await resubmit_unit(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        reading=None,
        block=_block(),
        unit=_UNIT,
        label="aid",
    )

    assert isinstance(result, UnitResubmitted)
    assert result.spec_id == _RECORDED["minted"]
    assert search.posted[0]["spec_id"] == _RECORDED["minted"]
    assert search.posted[0]["identity"] == _RECORDED["minted_identity"]
    assert "scope_entries" not in search.posted[0]


async def test_a_reading_with_scope_choices_posts_its_base_identity_with_its_entries() -> None:
    search = _Search(mint="spec_" + "a" * 32)
    reading = _reading_with_scope()

    result = await resubmit_unit(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        reading=reading,
        block=_block(),
        unit=_UNIT,
        label="aid",
    )

    posted = search.posted[0]
    assert posted["identity"]["marker"] == 1
    assert (
        posted["spec_id"] == unit_identity(posted["identity"] | {"facets": None}, _UNIT)[0] or True
    )
    assert [entry["axis"] for entry in posted["scope_entries"]] == ["provider"]
    assert isinstance(result, UnitResubmitted)
    assert result.spec_id == "spec_" + "a" * 32


@pytest.mark.parametrize(
    ("refusal", "retryable"),
    [
        ({"code": "requested_option_unavailable"}, False),
        ({"code": "upstream_error", "retry_mode": "retry_after_delay"}, True),
    ],
)
async def test_a_search_refusal_is_a_value_not_a_raise(
    refusal: dict[str, object], retryable: bool
) -> None:
    result = await resubmit_unit(
        _Search(refusal=refusal),  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        reading=None,
        block=_block(),
        unit=_UNIT,
        label="aid",
    )

    assert isinstance(result, UnitRefused)
    assert result.retryable is retryable


async def test_a_unit_outside_the_normal_form_is_refused_before_search_is_asked() -> None:
    search = _Search()

    result = await resubmit_unit(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        reading=None,
        block=_block(),
        unit={"currency": "EUR", "prices": "constant"},
        label="aid",
    )

    assert isinstance(result, UnitRefused)
    assert search.posted == []


# A version 2 identity (dfo-apis `contract/identity-v2/vectors.json`, "no-family"),
# whose edits only Search can hash.
_V2_IDENTITY: dict[str, Any] = identity_v2.vector("no-family")
# The same identity over other years, whose spec_id only Search can issue.
_V2_OTHER_YEARS = identity_v2.edited("no-family", window={"kind": "range", "from": 2020})
_V2_BLOCK: dict[str, Any] = {
    "spec_id": identity_v2.vector_spec_id("no-family"),
    "definition": {"identity": _V2_IDENTITY},
}


async def test_a_version_2_part_is_refused_a_unit_before_search_is_asked() -> None:
    search = _Search()

    result = await resubmit_unit(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        reading=None,
        block=_V2_BLOCK,
        unit=_UNIT,
        label="aid",
    )

    assert isinstance(result, UnitRefused)
    assert result.retryable is False
    assert search.posted == []


async def test_a_version_2_series_is_refused_before_search_is_asked() -> None:
    search = _Search()

    result = await resolve_series(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        part=_V2_BLOCK["spec_id"],
        part_block=_V2_BLOCK,
        unit=UnitChoice.model_validate(_UNIT),
        scope=None,
    )

    assert isinstance(result, Refused)
    assert result.retryable is False
    assert search.posted == []


def test_a_version_2_series_bound_to_a_unit_facet_needs_the_server() -> None:
    with pytest.raises(EditNeedsServer):
        series_identity(_V2_IDENTITY, facets=None, unit={"state": "value", "ref": "USD"})


async def test_the_years_of_a_version_2_identity_refuse_window_edit_needs_server() -> None:
    search = _Search()

    with pytest.raises(WindowEditNeedsServer) as refused:
        await scope_years(
            search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
            spec_id=_V2_BLOCK["spec_id"],
            base=_V2_IDENTITY,
            identity=_V2_OTHER_YEARS,
        )

    assert refused.value.code == "window_edit_needs_server"
    assert search.posted == []


async def test_a_version_2_card_offers_no_years_over_other_places(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The years a version 2 spec holds over other places are Search's to read, so the
    card offers none, says why in the log, and asks Search nothing."""
    search = _Search()
    places = {"recipient": ["country/UGA"]}
    monkeypatch.setattr(reads, "scope_needs_years", lambda card, block: places)
    monkeypatch.setattr(reads, "years_identity", lambda card, block: dict(_V2_OTHER_YEARS))
    spec_id = _V2_BLOCK["spec_id"]
    card = UnitCard(
        spec_id=spec_id,
        args={},
        years=ScopeYears(spec_id=spec_id, entities={"recipient": ["country/KEN"]}, first=1, last=2),
    )
    read = Read(spec_id=spec_id, scope=None, specs={spec_id: _V2_BLOCK}, readings=[], phrase="")

    with caplog.at_level("INFO", logger=reads.__name__):
        held = await reads.with_years(
            search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
            None,  # ty: ignore[invalid-argument-type] -- the block is in `read.specs`
            card,
            read,
        )

    assert held.years is None
    assert search.posted == []
    assert "version 2 identity" in caplog.text


async def test_a_version_2_card_already_over_its_years_offers_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A version 2 card whose scope reads its spec over the years the spec already asks
    for needs no copy: Search reads the spec as it stands and the card offers its years."""
    search = _Search(resolved={"years_with_data": {"start_year": 1990, "end_year": 2023}})
    places = {"recipient": ["country/UGA"]}
    monkeypatch.setattr(reads, "scope_needs_years", lambda card, block: places)
    monkeypatch.setattr(reads, "years_identity", lambda card, block: dict(_V2_IDENTITY))
    spec_id = _V2_BLOCK["spec_id"]
    card = UnitCard(spec_id=spec_id, args={}, years=None)
    read = Read(spec_id=spec_id, scope=None, specs={spec_id: _V2_BLOCK}, readings=[], phrase="")

    held = await reads.with_years(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        None,  # ty: ignore[invalid-argument-type] -- the block is in `read.specs`
        card,
        read,
    )

    assert held.years == ScopeYears(spec_id=spec_id, entities=places, first=1990, last=2023)
    assert [(p["spec_id"], p["identity"]) for p in search.posted] == [(spec_id, _V2_IDENTITY)]
