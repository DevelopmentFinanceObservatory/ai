"""Tests for `data_mcp.frames.series_statistics`: the continuing method a manifest
names, and the series a `series-statistics/1` table's rows belong to.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from typing import Any

import pyarrow as pa
import pytest
from data_mcp.frames.series_statistics import continuing_method, series_index
from data_mcp.get_data.manifest import strip_manifest

_ENTITIES_TYPE = pa.list_(pa.struct([("role", pa.string()), ("ref", pa.string())]))

_MANIFEST: dict[str, Any] = {
    "schema_version": 1,
    "definition": {"schema_version": 1, "spec_id": "spec_" + "1" * 32, "identity": {}},
    "content_version": "cv_" + "2" * 32,
    "coverage": {"rows": 1, "dimensions": []},
    "citation": {"text": "OECD DAC2a", "sources": []},
    "trace": {},
    "warnings": [],
    "series_count": 1,
    "artifacts": [],
}


@pytest.mark.parametrize(
    ("trace", "method"),
    [
        pytest.param(
            {
                "continuations": [
                    {
                        "axis": "measurementMethod",
                        "method": "Estimated",
                        "periods": ["2025", "2026"],
                    }
                ]
            },
            "Estimated",
            id="continued",
        ),
        pytest.param({"continuations": []}, None, id="nothing-continued"),
        pytest.param({}, None, id="no-continuations-member"),
    ],
)
def test_continuing_method_reads_the_trace(trace: dict[str, Any], method: str | None) -> None:
    manifest = strip_manifest({**_MANIFEST, "trace": trace})

    assert continuing_method(manifest) == method


def _oracle_series_index(table: pa.Table, *, continuing: str | None) -> list[int]:
    """Each row's series head, read row by row. A row's identity is the JSON of
    its stat_var, entities and facet less `measurementMethod`, and the head is
    the first row of that identity whose method is not `continuing`."""

    def identity(
        stat_var: str, entities: Sequence[Mapping[str, str]], facet: Mapping[str, Any]
    ) -> tuple[str, str | None]:
        rest = {key: value for key, value in facet.items() if key != "measurementMethod"}
        method = facet.get("measurementMethod")
        return (
            json.dumps([stat_var, list(entities), rest], sort_keys=True),
            method if isinstance(method, str) else None,
        )

    keys = [
        identity(stat_var, entities, json.loads(text))
        for stat_var, entities, text in zip(
            table.column("stat_var").to_pylist(),
            table.column("entities").to_pylist(),
            table.column("facet").to_pylist(),
            strict=True,
        )
    ]
    leads: dict[str, int] = {}
    for index, (key, method) in enumerate(keys):
        if continuing is None or method != continuing:
            leads.setdefault(key, index)
    return [
        leads.get(key, index) if continuing is not None and method == continuing else index
        for index, (key, method) in enumerate(keys)
    ]


# The three columns `series_index` reads, nullable throughout so a table can
# hold the nulls `SERIES_STATISTICS_ARROW_SCHEMA` refuses.
_INDEX_SCHEMA = pa.schema(
    [("stat_var", pa.string()), ("entities", _ENTITIES_TYPE), ("facet", pa.string())]
)
_ENTITY_POOL: list[dict[str, str | None] | None] = [
    {"role": "provider", "ref": "country/FRA"},
    {"role": "provider", "ref": "country/DEU"},
    {"role": "recipient", "ref": "country/TGO"},
    {"role": "recipient", "ref": "country/FRA"},
    {"role": None, "ref": "country/TGO"},
    {"role": None, "ref": None},
    None,
]
# Spellings that decode to equal facets (key order, whitespace) sit beside
# ones that differ only in method, a null method, a non-string method and no
# method at all.
_FACET_POOL = [
    '{"measurementMethod": "reported", "unit": "dcid:USDollar"}',
    '{"unit": "dcid:USDollar", "measurementMethod": "reported"}',
    '{"unit":"dcid:USDollar","measurementMethod":"estimated"}',
    '{"measurementMethod": "estimated", "unit": "dcid:USDollar"}',
    '{"unit": "dcid:USDollar"}',
    '{"measurementMethod": null, "unit": "dcid:USDollar"}',
    '{"measurementMethod": 3, "unit": "dcid:USDollar"}',
    '{"measurementMethod": "estimated", "unit": "dcid:EUR"}',
    '{"measurementMethod": "reported", "unit": "dcid:EUR", "basis": "net"}',
    '{"unit": "dcid:EUR", "basis": "net", "measurementMethod": "estimated"}',
]


def _random_index_table(seed: int, rows: int, *, stat_vars: int = 4) -> pa.Table:
    """A seeded table of repeated variables, facets and entity lists, the lists
    drawn in varying orders and lengths and with null elements and fields."""
    rng = random.Random(seed)
    stat_var_pool: list[str | None] = [f"dcid:Var{index}" for index in range(stat_vars)]
    stat_var_pool.append(None)
    batch = {
        "stat_var": [rng.choice(stat_var_pool) for _ in range(rows)],
        "entities": [
            [rng.choice(_ENTITY_POOL) for _ in range(rng.choice([0, 1, 2, 2, 2, 3]))]
            for _ in range(rows)
        ],
        "facet": [rng.choice(_FACET_POOL) for _ in range(rows)],
    }
    table = pa.Table.from_pydict(batch, schema=_INDEX_SCHEMA)
    # Several chunks and a sliced start, as a concatenated or filtered read leaves them.
    third = rows // 3
    return pa.concat_tables([table.slice(0, third), table.slice(third)]).slice(1)


@pytest.mark.parametrize("continuing", [None, "estimated", "reported", "unnamed", "3"])
@pytest.mark.parametrize("seed", range(12))
def test_series_index_matches_the_row_by_row_oracle(seed: int, continuing: str | None) -> None:
    table = _random_index_table(seed, rows=200 + 37 * seed)
    expected = _oracle_series_index(table, continuing=continuing)

    assert series_index(table, continuing=continuing).to_pylist() == expected


def test_series_index_matches_the_oracle_at_the_mint_row_cap() -> None:
    """250,000 rows, the mint's row cap. The oracle's row loop takes about 3 s."""
    table = _random_index_table(7, rows=250_000, stat_vars=40)
    expected = _oracle_series_index(table, continuing="estimated")

    assert series_index(table, continuing="estimated").to_pylist() == expected


def test_series_index_of_an_empty_table_is_empty() -> None:
    table = _INDEX_SCHEMA.empty_table()

    assert series_index(table, continuing="estimated").to_pylist() == []


@pytest.mark.parametrize(
    ("column", "value", "error"),
    [
        ("facet", None, TypeError),
        ("entities", None, TypeError),
        ("facet", "not json", ValueError),
        ("facet", '["a JSON array"]', AttributeError),
    ],
)
@pytest.mark.parametrize("continuing", [None, "estimated"])
def test_series_index_refuses_a_row_the_oracle_refuses(
    column: str, value: str | None, error: type[Exception], continuing: str | None
) -> None:
    rows = _random_index_table(3, rows=20).to_pylist()
    rows[11][column] = value
    table = pa.Table.from_pylist(rows, schema=_INDEX_SCHEMA)

    with pytest.raises(error):
        _oracle_series_index(table, continuing=continuing)
    with pytest.raises(error):
        series_index(table, continuing=continuing)
