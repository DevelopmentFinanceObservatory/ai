"""`common.apis.edit.DatasetEdit`: route 5's edit, closed to keys the `/v2` contract does
not name."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from common.apis.edit import DatasetEdit, EditFacets, EditSet
from jsonschema import Draft202012Validator
from pydantic import ValidationError

# dfo-apis' packaged `/v2` contract, as data-mcp's tests keep it.
_CONTRACT = json.loads(
    (Path(__file__).parents[4] / "services/data-mcp/tests/contract-v2/openapi.json").read_text()
)
_SCHEMAS = _CONTRACT["components"]["schemas"]


def _members(model: type[Any]) -> set[str]:
    return {field.alias or name for name, field in model.model_fields.items()}


def test_the_edit_names_the_members_the_contract_names() -> None:
    # `whole` goes through `post_dataset_whole`, and an edit sets no shape and binds no
    # slot of the base's shape.
    assert _members(DatasetEdit) == set(_SCHEMAS["Edit"]["properties"]) - {"whole"}
    assert _members(EditSet) == set(_SCHEMAS["DefinitionSet"]["properties"]) - {"shape", "slots"}
    facets = _SCHEMAS["DefinitionBase"]["properties"]["facets"]["properties"]
    assert _members(EditFacets) == set(facets)


@pytest.mark.parametrize(
    "edit",
    [
        {"base": "spec_a", "set": {"facets": {"measurementMethod": "OECD"}}},
        {"base": "spec_a", "set": {"roles": {"origin": ["country/FRA"]}}},
        {"base": "spec_a", "set": {"window": {"kind": "range", "start_year": 2015}}},
        {"base": "spec_a", "scope": {"entities": {"recipient": ["Togo"]}}},
        {"base": "spec_a", "clear": ["window"]},
        {"base": "spec_a"},
        {"base": "spec_a", "set": {}},
    ],
    ids=[
        "frame-column-facet",
        "axis-for-role",
        "get-data-window",
        "version-1-scope",
        "unclearable-path",
        "no-change",
        "empty-set",
    ],
)
def test_an_edit_outside_the_contract_fails_where_it_is_built(edit: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        DatasetEdit.model_validate(edit)


def test_the_body_keeps_a_facet_bound_to_no_value_and_names_the_window_ends() -> None:
    edit = DatasetEdit.model_validate(
        {
            "base": "spec_a",
            "set": {
                "roles": {"recipient": ["country/GHA"]},
                "facets": {"measurement_method": None},
                "window": {"kind": "range", "from": 2015},
            },
            "clear": ["open_roles.recipient"],
        }
    )

    assert "slots" not in edit.model_dump()["set"]
    assert edit.body() == {
        "base": "spec_a",
        "set": {
            "roles": {"recipient": ["country/GHA"]},
            "facets": {"measurement_method": None},
            "window": {"kind": "range", "from": 2015},
        },
        "clear": ["open_roles.recipient"],
    }


@pytest.mark.parametrize("slots", [{"sector": "Health"}, {f"p{i}": "code" for i in range(64)}])
def test_an_options_edit_posts_one_code_per_slot(slots: dict[str, str]) -> None:
    edit = {"base": "spec_" + "1" * 32, "set": {"slots": slots}}
    body = DatasetEdit.model_validate(edit).body()
    assert body == edit
    Draft202012Validator({**_CONTRACT, "$ref": "#/components/schemas/Edit"}).validate(body)


@pytest.mark.parametrize(
    "slots",
    [
        None,
        {},
        ["sector"],
        {"sector": None},
        {"sector": ""},
        {"sector": {"set": ["Health", "Education"]}},
        {f"p{i}": "code" for i in range(65)},
    ],
)
def test_a_malformed_slot_edit_fails_before_posting(slots: object) -> None:
    with pytest.raises(ValidationError):
        DatasetEdit.model_validate({"base": "spec_a", "set": {"slots": slots}})


def test_clear_path_patterns_match_the_api_including_excluded_unicode_ranges() -> None:
    paths = DatasetEdit.model_json_schema()["$defs"]["ClearPath"]
    contract = _SCHEMAS["EditClear"]["items"]
    assert {item["pattern"] for item in paths["anyOf"]} == {
        item["pattern"] for item in contract["anyOf"]
    }


@pytest.mark.parametrize(
    ("path", "valid"),
    [
        ("open_roles.debt-creditor", True),
        ("roles.counterpart.area", True),
        ("roles.dc/role", True),
        ("open_roles.Côte", True),
        ("roles." + "a" * 1024, True),
        ("roles." + "a" * 1025, False),
        ("roles.", False),
        ("roles.a:b", False),
        ("roles.a b", False),
        ("roles.a\x00b", False),
        ("roles.a\u200bb", False),
        ("open_roles.a\n", False),
        ("facets.measurement_method", True),
        ("facets.debt-creditor", False),
        ("facets.Côte", False),
    ],
)
def test_clear_paths_match_the_edit_contract(path: str, valid: bool) -> None:
    body = {"base": "spec_" + "1" * 32, "clear": [path]}
    validator = Draft202012Validator({**_CONTRACT, "$ref": "#/components/schemas/Edit"})
    assert validator.is_valid(body) is valid
    if valid:
        assert DatasetEdit.model_validate(body).body() == body
    else:
        with pytest.raises(ValidationError):
            DatasetEdit.model_validate(body)


def test_an_omitted_slot_map_keeps_a_window_edit_hashable() -> None:
    body = {"base": "spec_a", "set": {"window": {"kind": "latest"}}}
    edit = DatasetEdit.model_validate(body)
    assert DatasetEdit.model_validate(body) in {edit}
    assert "slots" not in edit.model_dump()["set"]
