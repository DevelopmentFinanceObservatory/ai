"""Helpers the sources/test_tool tests share with other test modules."""

from __future__ import annotations

from typing import Any

CRS = "provenance/OECDCreditorReportingSystem"


def _catalogue() -> dict[str, Any]:
    """A source catalogue as `GET /api/graph/sources` serves it: two publishers,
    one with a description-less dataset and an exclusion."""
    return {
        "sources": [
            {
                "source": {
                    "ref": "dc/s/OrganisationForEconomicCo-operationAndDevelopmentOecd",
                    "label": "Organisation for Economic Co-operation and Development (OECD)",
                },
                "data_commons": {"id": "dfo", "label": "Development Finance Observatory"},
                "datasets": [
                    {
                        "ref": CRS,
                        "label": "OECD Creditor Reporting System (CRS)",
                        "origin": "dfo",
                        "provenances": [{"ref": CRS, "label": "OECD CRS", "origin": "dfo"}],
                        "description": (
                            "The Creditor Reporting System (CRS) is the OECD's activity-level "
                            "database of development finance. Each record is a project."
                        ),
                        "license_type": "OECD Terms and Conditions",
                        "update_cadence": "Quarterly",
                        "years_covered": "1973-2024",
                        "source_url": "https://data-explorer.oecd.org/",
                    }
                ],
                "exclusions": [],
            },
            {
                "source": {"ref": "dc/s/WorldBank", "label": "World Bank"},
                "data_commons": {"id": "base", "label": "Data Commons by Google"},
                "datasets": [
                    {
                        "ref": "dc/base/WorldDevelopmentIndicators",
                        "label": "World Development Indicators",
                        "origin": "base",
                        "provenances": [],
                        "description": None,
                        "license_type": "Creative Commons Attribution License",
                        "update_cadence": None,
                        "years_covered": "1960-2024",
                        "source_url": None,
                    }
                ],
                "exclusions": [
                    {"ref": "dc/base/WorldBankIDS", "reason": "superseded_by_dfo"},
                ],
            },
        ]
    }


def _documentation(**overrides: Any) -> dict[str, Any]:
    """A source document as `GET /api/graph/documentation/{dcid}` serves it."""
    doc: dict[str, Any] = {
        "details": {
            "name_of_source": "OECD Creditor Reporting System (CRS)",
            "publisher": "Organisation for Economic Co-operation and Development (OECD)",
            "source": {"ref": "dc/s/Oecd", "label": "OECD"},
            "data_commons": {"id": "dfo", "label": "Development Finance Observatory"},
            "description": "The CRS is the OECD's activity-level database of development finance.",
            "source_url": "https://data-explorer.oecd.org/",
            "source_data_url": "https://webfs-dcd.oecd.org/files/dotStat/DSD_CRS/CRS.parquet",
            "citation": "OECD (2026), Creditor Reporting System (CRS).",
        },
        "licence": {
            "type": "OECD Terms and Conditions",
            "url": "https://www.oecd.org/terms",
            "update_cadence": "Quarterly",
            "last_update": "2026-09-11",
            "next_expected_update": "2026-12",
        },
        "scope_and_units": {
            "countries": [],
            "years_covered": "1973-2024",
            "granularity": "Annual, by provider and recipient",
            "currency": "USD",
        },
        "methodology": {"description": None},
        "data_notes": [],
        "usage": {"api_access": None, "python": None},
        "transformation_log": [
            {
                "transformation": "Download the source data",
                "description": "The complete CRS file is downloaded each run. It replaces the copy.",
            }
        ],
        "version_history": [
            {
                "date": "2026-09-22",
                "title": "Exclude donor core contributions",
                "changes": [{"kind": "changed", "note": "Rows flagged bi_multi = 2 are excluded."}],
            }
        ],
        "gaps": [
            "scope_and_units.countries",
            "methodology.description",
            "data_notes",
            "usage.api_access",
            "usage.python",
        ],
        "document_errors": [],
    }
    doc.update(overrides)
    return doc
