"""The full and the bounded summary of one call, as the dfo-apis engine analysis-mcp
pins states them (`bodies`).

The engine states a call's summary bounded (`VerbCall.summary`). `bodies` also keeps
the engine result that summary was bounded from, as its full JSON
(`dfo_analysis_engine.summary.facts_json`): the form a dfo-apis from before bounded
summaries stated under `result`. Both are of one call, so a test holds the full body
and the bounded body of one request.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from unittest import mock

from dfo_analysis_engine import calls
from dfo_analysis_engine.summary import bounded_summary, facts_json
from dfo_client_contract.analysis_summary import FULL_MEMBER
from dfo_frame_grammar import Frame
from runner_record.bounded_summaries import call


def bodies(
    verb: str, frames: Mapping[str, Frame], parameters: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The full and the bounded summary of `verb` over `frames`, by slot, with
    `parameters` (`runner_record.bounded_summaries.call`)."""
    fulls: list[dict[str, Any]] = []

    def bound(header: Mapping[str, Any], result: object, **options: Any) -> dict[str, Any]:
        fulls.append({**header, FULL_MEMBER: facts_json(result, top=True)})
        return bounded_summary(header, result, **options)

    with mock.patch.object(calls, "bounded_summary", bound):
        bounded = call(verb, frames, parameters).summary
    (full,) = fulls
    return full, bounded
