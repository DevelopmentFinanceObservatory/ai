"""The recorded route 5 imports cover every version 1 definition the repo's JSON fixtures hold.

`testkit.harness.data_mcp_definitions.SearchStub` answers `{"import": definition}` from
`imports.json` (`recorded_import`), recorded from dfo-apis for the files its manifest's
`imports.globs` match (`imports.sources`, the files that held one then). The v1 envelopes
among them sit under `fixtures-v2/v1/`. dfo-apis no longer projects these files, so no new
fixture may state a version 1 definition: the stub would refuse one with no recorded answer,
and this test names the file. State a new fixture's data by its version 2 dataset id.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from dfo_spec_kit.identity import IdentityError
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import IMPORTS_PATH, recorded_imports, v1_id

_ROOT = IMPORTS_PATH.parents[4]
_MANIFEST = json.loads((IMPORTS_PATH.parent / "manifest.json").read_text())["imports"]
# The v1 envelopes the projection read, by their path from the repo root.
_V1_ENVELOPES = (IMPORTS_PATH.parent / "v1").relative_to(_ROOT).as_posix() + "/*.json"


def _definitions(value: Any) -> Iterator[Mapping[str, Any]]:
    """Each version 1 definition `value` holds, as the projection reads them: any member
    `identity` that is an object with an object `shape` and an `identity_version` of
    `spec1` or none."""
    if isinstance(value, Mapping):
        identity = value.get("identity")
        if (
            isinstance(identity, Mapping)
            and isinstance(identity.get("shape"), Mapping)
            and identity.get("identity_version") in ("spec1", None)
        ):
            yield identity
        for member in value.values():
            yield from _definitions(member)
    elif isinstance(value, list):
        for member in value:
            yield from _definitions(member)


def _matched() -> dict[str, list[Mapping[str, Any]]]:
    """The version 1 definitions of each file the manifest's globs or `_V1_ENVELOPES`
    match that holds one, by its path from the repo root."""
    held: dict[str, list[Mapping[str, Any]]] = {}
    unreadable = {entry["source"] for entry in _MANIFEST.get("unreadable") or ()}
    for pattern in (*_MANIFEST["globs"], _V1_ENVELOPES):
        for path in sorted(_ROOT.glob(pattern)):
            source = path.relative_to(_ROOT).as_posix()
            try:
                document = json.loads(path.read_text())
            except (UnicodeDecodeError, json.JSONDecodeError):
                assert source in unreadable, f"{source} is no JSON and the manifest lists it not"
                continue
            if definitions := list(_definitions(document)):
                held.setdefault(source, definitions)
    return held


_MATCHED = _matched()


def test_the_manifest_sources_are_the_files_holding_definitions() -> None:
    assert _MANIFEST["file"] == IMPORTS_PATH.name
    vendored = {source for source in _MATCHED if Path(source).match(_V1_ENVELOPES)}
    assert vendored
    # A file re-recorded on `/v2` since the projection holds no definition any more.
    assert sorted(set(_MATCHED) - vendored - set(_MANIFEST["sources"])) == []


def test_every_recorded_dataset_is_one_the_contract_admits() -> None:
    datasets = recorded_imports()["datasets"]
    assert datasets
    for definition in datasets.values():
        identity_v2.validate(definition)


@pytest.mark.parametrize("source", sorted(_MATCHED))
def test_every_definition_has_a_recorded_import(source: str) -> None:
    recorded = recorded_imports()
    invalid = {entry["source"] for entry in recorded["invalid"]}
    missing: list[str] = []
    for definition in _MATCHED[source]:
        try:
            old_id = v1_id(definition)
        except IdentityError:
            assert source in invalid, f"{source} holds a definition the identity core refuses"
            continue
        answer = recorded["imports"].get(old_id)
        if answer is None:
            missing.append(old_id)
        elif answer["status"] == 201:
            assert answer["dataset"] in recorded["datasets"], old_id
    assert missing == []
