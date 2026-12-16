"""Tests for `data_mcp.upstream.version_description` and the description lines of the manifest digest.

The description bodies are dfo-spec-kit's accepting description vectors, copied
verbatim into `fixtures/descriptions/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from data_mcp.get_data.digest import summed_family
from data_mcp.get_data.manifest import SeriesStatisticsModel, strip_manifest
from data_mcp.get_data.statistics_digest import compose_get_data_digest
from data_mcp.upstream.version_description import VersionDescription, party_kinds
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.get_data_digest import _manifest_payload, _series

# The root conftest.py chdirs every test into a tmp_path, so this must be absolute.
_VECTORS = Path(__file__).resolve().parent.parent / "fixtures" / "descriptions"

_MANIFEST_CITATION_LINE = "Source: OECD DAC2a (OECD DAC2a)."


def _vector(name: str) -> dict[str, Any]:
    return json.loads((_VECTORS / f"{name}.json").read_text())["input"]


def _render(description: VersionDescription) -> str:
    manifest = strip_manifest(_manifest_payload())
    return compose_get_data_digest(
        manifest=manifest,
        entity_labels={},
        dropped_roles=[],
        description=description,
    ).text


def _summed(vector: dict[str, Any]) -> dict[str, Any]:
    """`vector` as a summed version's description: one `sum_variables` step, the shape
    dfo-spec-kit's `steps-mint-choices` vector gives it, with the composer's sentence."""
    return {
        **vector,
        "steps": [
            {
                "id": "m1",
                "op": "sum_variables",
                "policy": "sum_family_members",
                "summed": {
                    "count": 2,
                    "variables": [
                        {"ref": "dfo/ODA_Grants", "label": "ODA grants"},
                        {"ref": "dfo/ODA_Loans", "label": "ODA loans"},
                    ],
                },
                "text": "Summed 2 variables: ODA grants and ODA loans.",
            }
        ],
    }


# Rendering


def test_the_worked_example_renders_its_citation_alone() -> None:
    vector = _vector("description-worked-example")
    digest = _render(VersionDescription.model_validate(vector))

    sections = digest.split("\n\n")
    assert "Source: OECD Creditor Reporting System (CRS) via ONE DFO, retrieved 2026-09-28." in (
        sections
    )
    for source in vector["sources"]:
        assert digest.count(source["label"]) == 1
    assert _MANIFEST_CITATION_LINE not in sections
    assert not [s for s in sections if s.startswith(("Steps:", "Caveats:", "Not known:"))]


def test_a_versions_steps_are_left_out() -> None:
    vector = _vector("description-source-pipeline-steps")
    digest = _render(VersionDescription.model_validate(vector))

    assert vector["steps"]
    assert not [s for s in digest.split("\n\n") if s.startswith("Steps:")]


def test_a_versions_caveats_render_as_their_sentences() -> None:
    vector = _vector("description-computed-quotient")
    digest = _render(VersionDescription.model_validate(vector))

    sections = digest.split("\n\n")
    assert (
        "Source: ONE DFO, computed 2026-10-11 from Gross ODA disbursements and "
        "Gross national income."
    ) in sections
    assert f"Caveats: {vector['caveats'][0]['text']}" in sections
    assert not [s for s in sections if s.startswith("Not known:")]


def test_every_caveat_is_printed() -> None:
    vector = _vector("description-computed-quotient")
    vector["caveats"] = [{**vector["caveats"][0], "text": f"Caveat {n}."} for n in range(7)]
    digest = _render(VersionDescription.model_validate(vector))

    caveats = " ".join(f"Caveat {n}." for n in range(7))
    assert f"Caveats: {caveats}" in digest.split("\n\n")


def test_a_summed_versions_family_is_named_by_its_descriptions_title() -> None:
    spec_id = "spec_" + "a" * 32
    payload = _manifest_payload(
        spec_id=spec_id, dimensions=[{"label": "recipient", "count": 1, "axis": "destination"}]
    )
    payload["series_count"] = 1
    manifest = strip_manifest(payload)
    series_stats = [
        SeriesStatisticsModel.model_validate(
            _series(
                stat_var=f"dcid:{spec_id}", entities=[{"role": "recipient", "ref": "country/NGA"}]
            )
        )
    ]
    description = VersionDescription.model_validate(_summed(_vector("description-worked-example")))
    digest = compose_get_data_digest(
        manifest=manifest,
        entity_labels={},
        dropped_roles=[],
        series_stats=series_stats,
        description=description,
        summed=summed_family(
            manifest, frame_summed=None, series_stats=series_stats, description=description
        ),
    ).text

    lead = digest.split("\n\n")[0]
    assert lead.startswith("Gross disbursements to Nigeria for health to ")
    assert lead.endswith(", summed over its measures into one total per recipient.")
    assert "Steps:" not in digest


@pytest.mark.parametrize(
    "unit",
    [
        pytest.param(
            {
                "numerator": {"ref": "USDollar", "label": "US dollars"},
                "denominator": {"stat_var": "Count_Person", "label": "population"},
            },
            id="per-capita",
        ),
        pytest.param(
            {
                "numerator": {"currency": "USD", "prices": "current", "label": "US dollars"},
                "denominator": {"ref": "USDollar", "label": "US dollars"},
            },
            id="converted-numerator",
        ),
        pytest.param(
            {"currency": "EUR", "prices": "current", "label": "euros"}, id="currency-alone"
        ),
    ],
)
def test_a_description_parses_whatever_shape_its_unit_takes(unit: dict[str, Any]) -> None:
    """The pinned schema allows unit sides with no `ref` (`unit_side`, `simple_unit`);
    the description still reads, title and citation included."""
    vector = _vector("description-worked-example")
    vector["about"] = {**vector.get("about", {}), "unit": unit}
    del vector["freshness"], vector["steps"]

    description = VersionDescription.model_validate(vector)

    assert description.title == vector["title"]
    assert description.cite.text == vector["cite"]["text"]


def test_a_flow_roles_party_kinds_are_read_and_a_role_without_them_reads_none() -> None:
    vector = _vector("description-worked-example")
    example = {"ref": "DACCountriesTotal", "label": "DAC countries", "at_mint": True}
    vector["about"] = {
        **vector.get("about", {}),
        "varies": [
            {
                "property": {"ref": "financingProvider", "label": "provider"},
                "count": 88,
                "more": 86,
                "party_kinds": {
                    "party": 74,
                    "total": 14,
                    "residual": 0,
                    "example_total": example,
                },
            },
            {"property": {"ref": "financingRecipient", "label": "recipient"}, "count": None},
            {"property": {"ref": "crsPurpose", "label": "sector"}, "count": 19},
        ],
    }
    description = VersionDescription.model_validate(vector)

    kinds = party_kinds(description, "financingProvider")
    assert kinds is not None
    assert (kinds.party, kinds.total, kinds.residual) == (74, 14, 0)
    assert kinds.example_total is not None
    assert kinds.example_total.label == "DAC countries"
    assert party_kinds(description, "financingRecipient") is None
    assert party_kinds(description, "crsPurpose") is None
    assert party_kinds(description, "observationAbout") is None
