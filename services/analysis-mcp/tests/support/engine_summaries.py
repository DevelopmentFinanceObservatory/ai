"""The full and the served summary of one call, as the dfo-apis engine analysis-mcp pins
states them (`bodies`).

The engine states a call's summary in its normal envelope (`VerbCall.summary`), which
dfo-apis fits within the byte ceiling (`fit_summary`) and serves. `bodies` also states
the call's engine result whole (`runner_record.bounded_summaries.full_summary`): the
form a dfo-apis from before bounded summaries served under `result`. Both are of one
call, so a test holds the full body and the served body of one request.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_analysis_engine.run.calls import VerbCall
from dfo_client_contract.analysis_summary import (
    bound_result,
    check_wire_summary,
    envelope_kind,
    fit_summary,
)
from dfo_frame_grammar import Frame

from ..runner_record.bounded_summaries import call, full_summary


def served_summary(verb_call: VerbCall) -> dict[str, Any]:
    """`verb_call`'s summary as dfo-apis serves it: its normal envelope fitted within the
    byte ceiling, checked as served."""
    served = fit_summary(verb_call.summary())
    check_wire_summary(served)
    return served


def bodies(
    verb: str, frames: Mapping[str, Frame], parameters: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The full and the served summary of `verb` over `frames`, by slot, with
    `parameters` (`runner_record.bounded_summaries.call`). The engine's bound of the
    result is the contract's bound of the full summary (`bound_result`)."""
    verb_call = call(verb, frames, parameters)
    full, served = full_summary(verb_call), served_summary(verb_call)
    assert envelope_kind(full) == "full"
    assert fit_summary(bound_result(full)) == served
    return full, served
