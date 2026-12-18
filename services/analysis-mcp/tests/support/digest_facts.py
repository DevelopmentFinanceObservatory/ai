"""The facts a digest renderer reads, as the digest tests build them.

`facts` builds a summary facts model (`analysis_mcp.summary.models.AggregateFacts` and the
rest) from the full result a test names, read through its JSON form and bounded as a
runner summary's full `result` is (`analysis_mcp.summary.checks.result_facts`). A field the
model does not hold, such as a frame, is left out.

`computed` is the facts dfo-apis' engine computes for one verb over a test's
frames, replayed from `fixtures/digest_engine_facts.json`, keyed by the verb, the
grammar's `frame_sha256` of each frame and the RFC 8785 form of the arguments. The
fixture's `recorded_with` entry names the dfo-apis revision that computed it. To
record every request, including those already in the fixture, run the tests with
`DIGEST_FACTS_RECORD=<path>`. Each request is written there with its frames as
base64 Parquet. A missing reply fails the test. Compute the facts in a dfo-apis checkout with
`runner_record/engine_facts.py`, which writes them into the fixture with that
checkout's revision, and run again.
"""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import rfc8785
from analysis_mcp.summary.checks import result_facts
from analysis_mcp.summary.models import (
    FACTS_BY_VERB,
    AggregateFacts,
    QuotientOfFacts,
    RankFacts,
    ShareOfFacts,
)
from common.materialisation.frame_codec import frame_to_parquet_bytes
from dfo_client_contract.analysis_summary import SUMMARY_TABLE
from dfo_frame_grammar import Frame, frame_sha256
from dfo_frame_grammar.grammar import ComposedUnit, UnitRequest
from pydantic import BaseModel

FACTS_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "digest_engine_facts.json"


# The facts model of each verb `computed` replays.
_MODELS: Mapping[str, type[BaseModel]] = {
    "aggregate": AggregateFacts,
    "rank": RankFacts,
    "share_of": ShareOfFacts,
    "quotient_of": QuotientOfFacts,
}


def _json(value: object) -> object:
    """`value` as JSON: a model as its JSON dump, a unit in its pin form."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, UnitRequest | ComposedUnit):
        return value.as_json()
    if isinstance(value, Mapping):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json(item) for item in value]
    return value


# The verb of each facts model.
_VERBS: Mapping[type[BaseModel], str] = {model: verb for verb, model in FACTS_BY_VERB.items()}


# The parameters a summary of each verb must state besides `partition_by`. No cut
# reads them.
_PARAMETERS: Mapping[str, Mapping[str, str]] = {
    "aggregate": {"aggregation": "sum"},
    "growth": {"window_start": "2000", "window_end": "2001"},
}


# The lists dfo-apis' engine states in every full result of a verb, empty when there is
# nothing in them: the lists of what a result leaves out, which a test names only when
# it fills one.
_ALWAYS_STATED = frozenset({"head", "pairs"})


def bounded(verb: str, result: Mapping[str, Any], *, partition_by: tuple[str, ...] = ()) -> Any:
    """The facts of `result`, a full result of `verb` as JSON, bounded as a summary's
    (`result_facts`), for a call ranked within `partition_by`. Each list the engine
    always states and `result` leaves out is stated empty."""
    parameters = {**_PARAMETERS.get(verb, {}), "partition_by": list(partition_by)}
    stated = {
        bound.name: []
        for bound in SUMMARY_TABLE[verb]
        if bound.rule in _ALWAYS_STATED or bound.name == "zero_denominator_cells"
    }
    summary = {"verb": verb, "parameters": parameters, "result": stated | dict(result)}
    return result_facts(summary)


def facts[T: BaseModel](
    model: type[T], *, partition_by: tuple[str, ...] = (), **fields: object
) -> T:
    """`model` holding the full result of `fields`, each through its JSON form, bounded
    (`bounded`). A frame is left out."""
    result = {name: _json(value) for name, value in fields.items() if not isinstance(value, Frame)}
    built = bounded(_VERBS[model], result, partition_by=partition_by)
    assert isinstance(built, model)
    return built


def _key(verb: str, frames: tuple[Frame, ...], arguments: Mapping[str, Any]) -> str:
    body: dict[str, Any] = {
        "frames": [frame_sha256(frame) for frame in frames],
        "arguments": _json(arguments),
    }
    return f"{verb} {rfc8785.dumps(body).decode()}"


def _record(key: str, verb: str, frames: tuple[Frame, ...], arguments: Mapping[str, Any]) -> None:
    """Write the request under `key` to `DIGEST_FACTS_RECORD`, one file per
    pytest-xdist worker."""
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    path = Path(os.environ["DIGEST_FACTS_RECORD"] + (f".{worker}" if worker else ""))
    written = json.loads(path.read_text()) if path.exists() else {}
    written[key] = {
        "verb": verb,
        "frames": [base64.b64encode(frame_to_parquet_bytes(frame)).decode() for frame in frames],
        "arguments": _json(arguments),
    }
    path.write_text(json.dumps(written, indent=1, sort_keys=True))


def computed_json(verb: str, *frames: Frame, **arguments: Any) -> dict[str, Any]:
    """The facts dfo-apis' engine computes for `verb` over `frames` with
    `arguments`, the keyword arguments of its `run_<verb>`, as JSON and whole: a
    facts model holds only the entries a digest shows."""
    key = _key(verb, frames, arguments)
    recorded = json.loads(FACTS_PATH.read_text()) if FACTS_PATH.exists() else {}
    if os.environ.get("DIGEST_FACTS_RECORD"):
        _record(key, verb, frames, arguments)
    if key not in recorded:
        pytest.fail(f"no engine facts are recorded for {key}")
    return recorded[key]


def computed(verb: str, *frames: Frame, **arguments: Any) -> Any:
    """`computed_json`'s facts in the bounded shape (`bounded`), read into `verb`'s
    facts model."""
    whole = computed_json(verb, *frames, **arguments)
    partition_by = tuple(arguments.get("partition_by", ()))
    built = bounded(verb, whole, partition_by=partition_by)
    assert isinstance(built, _MODELS[verb])
    return built
