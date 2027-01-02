"""Write replies as `harness.studio.clients.executor.McpExecutor` assembles them.

The platform's fact summary is replayed under the apis service's rules
(`assembler.reply.build_fact_summary`): at most `FACT_SUMMARY_SERIES_CAP` series, each with its
first and last value at three significant figures, and `series_cut` counting the rest.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from harness.studio.clients.summaries import wire_fact_summary

from .resolved_revision import resolved_revision

# Must match the apis service's `FACT_SUMMARY_SERIES_CAP`.
FACT_SUMMARY_SERIES_CAP = 12

STAT_VAR = "dcid:LifeExpectancy_Person"


def series_id(code: str) -> str:
    return f"s_{code.rpartition('/')[2].lower()}"


def coordinates(code: str) -> dict[str, str]:
    return {"observationAbout": code, "stat_var": STAT_VAR, "unit": "Year"}


def stored(codes: Iterable[str]) -> dict[str, dict[str, str]]:
    return {series_id(code): coordinates(code) for code in codes}


def chart(member: str, series: Mapping[str, Mapping[str, float | None]]) -> dict[str, Any]:
    envelope = resolved_revision(member)
    template = envelope["component"]["series"][0]
    envelope["component"]["series"] = [
        {
            **template,
            "id": series_id(code),
            "label": code.rpartition("/")[2],
            "points": [
                {"period": period, "status": "missing"}
                if value is None
                else {"period": period, "value": value}
                for period, value in points.items()
            ],
        }
        for code, points in series.items()
    ]
    return envelope


def table(series: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    envelope = resolved_revision("table")
    template = envelope["component"]["rows"][0]
    envelope["component"]["rows"] = [
        {
            **template,
            "series_id": series_id(code),
            "dimensions": {"recipient": code.rpartition("/")[2]},
            "period": period,
            "value": value,
        }
        for code, points in series.items()
        for period, value in points.items()
    ]
    return envelope


def _platform_series(
    component: Mapping[str, Any], by_id: Mapping[str, Mapping[str, str]]
) -> list[dict[str, Any]]:
    match component["type"]:
        case "stat_card":
            drawn = [
                (
                    next(iter(by_id), None),
                    component["label"],
                    [{"period": component["period"], "value": component["value"]}],
                )
            ]
        case "table":
            grouped: dict[str, list[dict[str, Any]]] = {}
            for row in component["rows"]:
                grouped.setdefault(row["series_id"], []).append(row)
            drawn = [
                (key, " / ".join(rows[0]["dimensions"].values()), rows)
                for key, rows in grouped.items()
            ]
        case _:
            drawn = [(one["id"], one["label"], one["points"]) for one in component["series"]]
    listed = []
    for key, label, points in drawn:
        observed = [point for point in points if point.get("value") is not None]
        listed.append(
            {
                "id": key,
                "label": label,
                "coordinates": by_id.get(key, {}),
                "point_count": len(observed),
                "first_value": f"{observed[0]['value']:.3g}" if observed else None,
                "last_value": f"{observed[-1]['value']:.3g}" if observed else None,
            }
        )
    return listed


def write_reply(
    envelope: dict[str, Any], coordinates: Mapping[str, Mapping[str, str]] | None = None
) -> dict[str, Any]:
    """`coordinates` are those the platform stored, by series id. A series with none is summarised
    with none.
    """
    component = envelope["component"]
    listed = _platform_series(component, coordinates or {})
    platform_facts = {
        "series": listed[:FACT_SUMMARY_SERIES_CAP],
        "series_cut": max(0, len(listed) - FACT_SUMMARY_SERIES_CAP),
        "window": (component.get("x_axis") or {}).get("window"),
        "unit": "Year",
    }
    return {
        "component_id": envelope["component_id"],
        "revision": envelope["revision"],
        "type": component["type"],
        "payload": envelope,
        "fact_summary": wire_fact_summary(
            platform_facts,
            component=component,
            component_id=envelope["component_id"],
            revision=envelope["revision"],
            manifest=None,
            indicator_count=1,
        ),
    }
