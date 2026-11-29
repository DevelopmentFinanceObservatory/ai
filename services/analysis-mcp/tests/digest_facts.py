"""The facts a digest renderer reads, as the digest tests build them.

`facts` builds a summary facts model (`analysis_mcp.summary.AggregateFacts` and the
rest) from the full result a test names, read through its JSON form and cut to the
bounded shape as a runner summary's `result` is (`analysis_mcp.summary.reduce_raw`).
A field the model does not hold, such as a frame, is left out.

`computed` is the facts dfo-apis' engine computes for one verb over a test's
frames, replayed from `fixtures/digest_engine_facts.json`, keyed by the verb, the
grammar's `frame_sha256` of each frame and the RFC 8785 form of the arguments. The
fixture's `recorded_with` entry names the dfo-apis revision that computed it. To
record facts a test asks for and the fixture lacks, run the tests with
`DIGEST_FACTS_RECORD=<path>`. Each request is written there with its frames as
base64 Parquet, and the test fails. Compute the facts in a dfo-apis checkout with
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
from analysis_mcp.summary import (
    FACTS_BY_VERB,
    AggregateFacts,
    QuotientOfFacts,
    RankFacts,
    ShareOfFacts,
    reduce_raw,
)
from common.materialisation.frame_codec import frame_to_parquet_bytes
from dfo_frame_grammar import Frame, frame_sha256
from dfo_frame_grammar.grammar import ComposedUnit, UnitRequest
from pydantic import BaseModel

FACTS_PATH = Path(__file__).resolve().parent / "fixtures" / "digest_engine_facts.json"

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


def bounded(
    verb: str, result: Mapping[str, Any], *, partition_by: tuple[str, ...] = ()
) -> dict[str, Any]:
    """`result`, a full result of `verb` as JSON, in the bounded shape the facts models
    hold (`reduce_raw`), for a call ranked within `partition_by`."""
    parameters = {**_PARAMETERS.get(verb, {}), "partition_by": list(partition_by)}
    summary = {"verb": verb, "parameters": parameters, "result": result}
    return dict(reduce_raw(summary)["result"])


def facts[T: BaseModel](
    model: type[T], *, partition_by: tuple[str, ...] = (), **fields: object
) -> T:
    """`model` holding the full result of `fields`, each through its JSON form, in the
    bounded shape (`bounded`). A frame is left out."""
    result = {name: _json(value) for name, value in fields.items() if not isinstance(value, Frame)}
    return model.model_validate(bounded(_VERBS[model], result, partition_by=partition_by))


def _key(verb: str, frames: tuple[Frame, ...], arguments: Mapping[str, Any]) -> str:
    body = {"frames": [frame_sha256(frame) for frame in frames], "arguments": _json(arguments)}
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
    if key not in recorded:
        if os.environ.get("DIGEST_FACTS_RECORD"):
            _record(key, verb, frames, arguments)
        pytest.fail(f"no engine facts are recorded for {key}")
    return recorded[key]


def computed(verb: str, *frames: Frame, **arguments: Any) -> Any:
    """`computed_json`'s facts in the bounded shape (`bounded`), read into `verb`'s
    facts model."""
    whole = computed_json(verb, *frames, **arguments)
    partition_by = tuple(arguments.get("partition_by", ()))
    return _MODELS[verb].model_validate(bounded(verb, whole, partition_by=partition_by))
