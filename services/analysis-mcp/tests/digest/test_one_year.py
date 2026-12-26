"""When a change that rests on members with a figure in one year alone is stated, and how."""

from __future__ import annotations

from typing import Any

import pytest
from analysis_mcp.digest.one_year import one_year_warning
from analysis_mcp.digest.shared import cell_label
from analysis_mcp.summary.one_year import OneYearMembers

_NAMES = {
    "gavi": "Gavi, the Vaccine Alliance",
    "country/KEN": "Kenya",
    "country/MLI": "Mali",
    "country/TCD": "Chad",
    "country/NGA": "Nigeria",
}


@pytest.fixture(autouse=True)
def _labels() -> Any:
    token = cell_label.set(lambda _column, value: _NAMES.get(value))
    yield
    cell_label.reset(token)


def _figures(members: dict[str, float], *, more: tuple[int, float] = (0, 0.0)) -> dict[str, Any]:
    count, amount = more
    return {
        "count": len(members) + count,
        "amount": sum(members.values()) + amount,
        "largest": [{"member": member, "amount": value} for member, value in members.items()],
    }


def _group(
    start: float,
    end: float,
    *,
    start_only: dict[str, float] | None = None,
    end_only: dict[str, float] | None = None,
    key: str | None = None,
    more: tuple[int, float] = (0, 0.0),
) -> dict[str, Any]:
    return {
        "key": {} if key is None else {"recipient": key},
        "value_start": start,
        "value_end": end,
        "start_only": _figures(start_only or {}, more=more),
        "end_only": _figures(end_only or {}),
    }


def _entry(*groups: dict[str, Any], **changed: Any) -> OneYearMembers:
    return OneYearMembers.model_validate(
        {
            "frame": {"spec_id": "ops_1", "content_version": "ocv_1"},
            "window_start": "2024",
            "window_end": "2025",
            "end_is_latest": True,
            "role": "financingProvider",
            "unit": "USDollar",
            "groups": groups,
            "groups_omitted": 0,
            **changed,
        }
    )


def _message(*entries: OneYearMembers, role_keys: tuple[str, ...] | None = ("recipient",)) -> str:
    warning = one_year_warning(entries, role_keys=role_keys)
    assert warning is not None
    return warning.message


@pytest.mark.parametrize(
    ("group", "stated"),
    [
        # A tenth of a change of 1,000 is 100.
        pytest.param(_group(5000, 4000, start_only={"a": 99}), False, id="under-change"),
        pytest.param(_group(5000, 4000, start_only={"a": 101}), True, id="over-change"),
        pytest.param(_group(4000, 5000, end_only={"a": 99}), False, id="under-change-end"),
        pytest.param(_group(4000, 5000, end_only={"a": 101}), True, id="over-change-end"),
        # A hundredth of a start of 10,000 is 100, beside a change of 10.
        pytest.param(_group(10000, 9990, start_only={"a": 99}), False, id="under-start"),
        pytest.param(_group(10000, 9990, start_only={"a": 101}), True, id="over-start"),
        pytest.param(_group(10000, 10010, end_only={"a": 99}), False, id="under-start-end"),
        pytest.param(_group(10000, 10010, end_only={"a": 101}), True, id="over-start-end"),
        pytest.param(
            _group(5000, 4000, start_only={"a": 300}, end_only={"b": 290}), False, id="offset"
        ),
    ],
)
def test_a_change_is_stated_at_both_limits(group: dict[str, Any], stated: bool) -> None:
    assert (one_year_warning([_entry(group)], role_keys=()) is not None) is stated


def test_one_total_gives_its_change_both_ways() -> None:
    group = _group(15358.6e6, 10286.7e6, start_only={"gavi": 1528.8e6})

    warning = one_year_warning([_entry(group)], role_keys=())

    assert warning is not None
    assert warning.message == (
        "The change from 2024 to 2025 is -US$5.07 billion (-33.0%), from US$15.36 billion to "
        "US$10.29 billion, with every figure counted. Gavi, the Vaccine Alliance (US$1.53 "
        "billion in 2024) has no figure for 2025. With Gavi, the Vaccine Alliance set aside in "
        "both years, the change is -US$3.54 billion (-25.6%), from US$13.83 billion to "
        "US$10.29 billion. A figure missing for 2025 may not be published yet."
    )
    assert [one.model_dump() for one in warning.series] == [
        {"entities": {"financingProvider": "gavi"}, "missing": "2025"}
    ]


def test_an_end_year_that_is_not_the_latest_is_not_called_unpublished() -> None:
    group = _group(5000, 4000, start_only={"a": 500})

    assert "published" not in _message(_entry(group, end_is_latest=False))


def test_members_of_the_end_year_alone_lack_the_start_year_and_the_rest_are_counted() -> None:
    group = _group(4000, 5000, start_only={"b": 5}, end_only={"a": 500}, more=(4, 5.0))

    message = _message(_entry(group))

    assert "b (US$5.00 in 2024) and 4 other providers have no figure for 2025." in message
    assert "a (US$500 in 2025) has no figure for 2024." in message
    assert "With these 6 providers set aside in both years, the change is +US$510 " in message


def test_a_total_of_one_year_members_alone_leaves_zero() -> None:
    message = _message(_entry(_group(0.1 + 0.2, 0.0, start_only={"a": 0.3})))

    assert message.count("%") == 1


def test_two_roles_of_one_change_are_stated_apart() -> None:
    providers = _entry(_group(5000, 4000, start_only={"a": 500}))
    recipients = _entry(_group(5000, 4000, start_only={"country/KEN": 200}), role="recipient")
    small = _entry(_group(5000, 4000, start_only={"country/KEN": 20}), role="recipient")

    both = _message(providers, recipients)

    assert both.count("with every figure counted") == 1
    assert "With a set aside in both years, the change is -US$500 " in both
    assert "With Kenya set aside in both years, the change is -US$800 " in both
    assert "do not add up" in both
    assert _message(providers, small) == _message(providers)


def test_two_changes_are_each_stated() -> None:
    first = _entry(_group(5000, 4000, start_only={"a": 500}))
    second = _entry(
        _group(5000, 4000, start_only={"a": 500}), window_start="2020", window_end="2021"
    )

    message = _message(first, second)

    assert "from 2024 to 2025" in message
    assert "from 2020 to 2021" in message


_PASSING = ("country/NGA", "country/KEN", "country/MLI")


def _ranked(*, last: float = 10, omitted: int = 0) -> OneYearMembers:
    """Three recipients that pass, and one whose gap is `last` of a change of 1,000."""
    return _entry(
        *(_group(5000, 4000, start_only={"gavi": 500}, key=one) for one in _PASSING),
        _group(200_000, 199_000, start_only={"gavi": last}, key="country/TCD"),
        groups_omitted=omitted,
    )


def test_a_ranking_names_the_few_entities_that_pass() -> None:
    warning = one_year_warning([_ranked()], role_keys=("recipient",))

    assert warning is not None
    assert warning.message == (
        "For 3 of the recipients shown (Nigeria, Kenya, and Mali), setting aside the providers "
        "with a figure for only one of 2024 and 2025, chiefly Gavi, the Vaccine Alliance, would "
        "alter the change by 10% or more. A figure missing for 2025 may not be published yet."
    )
    assert [one.entities["recipient"] for one in warning.series] == list(_PASSING)


@pytest.mark.parametrize(
    ("entry", "role_keys", "opening"),
    [
        # The last one listed is under the limit, as is then every one omitted.
        pytest.param(_ranked(omitted=7), ("recipient",), "For 3 of", id="omitted-under"),
        # The last one listed is over the limit on the change, so an omitted one may pass.
        pytest.param(
            _ranked(last=150, omitted=7), ("recipient",), "For at least 3 of", id="omitted-unknown"
        ),
        pytest.param(_ranked(), (), "For 3 of the recipients compared", id="not-in-the-frame"),
        pytest.param(
            _entry(
                *(_group(5000, 4000, start_only={"a": 500}, key=f"r{at}") for at in range(6)),
            ),
            ("recipient",),
            "For 6 of the recipients shown, ",
            id="too-many-to-name",
        ),
        pytest.param(
            _entry(_group(5000, 4000, start_only={"a": 500}, key="country/KEN")),
            ("recipient",),
            "For Kenya, the change from 2024 to 2025 is ",
            id="one-passes",
        ),
    ],
)
def test_a_count_over_entities_says_what_is_known(
    entry: OneYearMembers, role_keys: tuple[str, ...], opening: str
) -> None:
    assert _message(entry, role_keys=role_keys).startswith(opening)
