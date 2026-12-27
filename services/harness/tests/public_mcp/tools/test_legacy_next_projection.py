"""Behaviour of the rollback readers."""

from __future__ import annotations

import json
from typing import Any

import pytest
from common.apis.move_facts import MoveFacts
from common.materialisation.frame_ref import FrameRef
from common.moves.rules import (
    FrameFacts,
    frame_moves,
    moves_meta,
)
from harness.public_mcp.catalogue import MACROS, Catalogue
from harness.public_mcp.tools.steps.macros import macro_handlers, stated_facts
from harness.public_mcp.tools.steps.next_projection import fetched_offer, step_line
from harness.public_mcp.tools.steps.run import run_steps
from mcp.types import TextContent

from ...support.public_mcp.public_mcp_macros import (
    DIGEST,
    ETH,
    RENDERING,
    RecordingExecutor,
    apis_path,
    rendering_record,
    snapshot_body,
    snapshot_entry,
)
from . import test_next_projection
from .test_next_projection import (
    _CARRIED,
    _FILE,
    _MACRO_VERB,
    _RANK,
    _RAW,
    PAIR,
    PROVIDER,
    _filter_handler,
    _frame_of,
    _NoteSchema,
    _parts,
    _source,
)

catalogue = test_next_projection.catalogue


@pytest.mark.parametrize(
    ("record", "file_facts", "offered"),
    [
        pytest.param(
            True,
            _FILE,
            ["change_over", "total_by", "compare", "rank", "share_of", "filter", "chart"],
            id="file-facts-differ-from-the-mint-response",
        ),
        pytest.param(False, _FILE, _RAW, id="no-mint-record"),
        pytest.param(True, None, _RAW, id="no-facts-for-the-file"),
    ],
)
async def test_get_datas_line_offers_only_macros_that_send_the_moves_call_through_stated_facts(
    # The catalogue's server sets the process's frame store, so it comes before `records`.
    catalogue: Catalogue,
    apis: Any,  # the fixture imported above
    records: Any,  # the fixture imported above
    record: bool,
    file_facts: MoveFacts | None,
    offered: list[Any],
) -> None:
    """`get_data`'s line reads the frame's facts as the macros do (`stated_facts`): each
    macro step it offers, run through the real handler, sends the move's own call. A
    frame whose facts cannot be read is offered every move under its own verb."""
    if record:
        await records.put_mint_record(rendering_record(RENDERING, DIGEST))
    apis({apis_path(ETH): snapshot_body([snapshot_entry(DIGEST, file_facts)])})
    frame = FrameFacts(frame_ref=FrameRef.model_validate(RENDERING), rows=240, move_facts=_CARRIED)
    carried = frame_moves(json.loads(json.dumps(moves_meta(frame))))
    assert carried is not None

    offer = await fetched_offer(_source(catalogue), facts_of=stated_facts)(carried)
    moves = await offer.projected

    labels = [
        m.label if m.arguments is None or m.label != "growth" else {"op": "growth"} for m in moves
    ]
    assert labels == offered
    stated = {move.op: dict(move.arguments) for move in carried.moves if move.arguments}
    for move in moves:
        if move.label not in MACROS or move.arguments is None:
            continue
        executor = RecordingExecutor()
        handler = macro_handlers(facts_of=stated_facts)[move.label]
        result = await handler(json.loads(json.dumps(dict(move.arguments))), executor)
        assert result.ok, result.refusal
        verb = _MACRO_VERB[move.label]
        assert executor.calls == [(verb, stated[verb])]


async def test_a_returned_frames_line_reads_the_facts_a_later_call_reads(
    catalogue: Catalogue,
    apis: Any,  # the fixture imported above
) -> None:
    """Inside the plan, `top_n` over step `a`'s frame reads the facts `a`'s result
    carried, in which the rank runs, and asks dfo-apis for nothing. The line ending `a`'s
    returned digest reads `stated_facts` once the plan has ended: the frame's derived
    manifest, which a macro over the frame in a later call reads, and in which the rank
    refuses. So the line offers no `top_n` step, and names `rank`."""
    noted = _NoteSchema.of(catalogue)
    frame = _frame_of("a")
    requested = apis(
        {apis_path(frame, derived=True): {**frame, "move_facts": _FILE.model_dump(mode="json")}}
    )

    async def source() -> Catalogue:
        return noted

    executor = RecordingExecutor()
    plan = {
        "steps": [
            {"id": "a", "op": "filter", "args": {"frame_ref": PAIR, "note": "a"}},
            {"id": "b", "op": "top_n", "args": {"frame_ref": "a", "by": PROVIDER}},
        ],
        "return": ["a"],
    }
    result = await run_steps(
        plan,
        catalogue=noted,
        handlers={"filter": _filter_handler(_CARRIED), **macro_handlers(facts_of=stated_facts)},
        executor=executor,
        line=step_line(source, facts_of=stated_facts),
    )

    assert result.is_error is False, result.content
    assert executor.calls == [("rank", {"frame_ref": frame, **_RANK, "limit": 10})]
    assert requested == [apis_path(frame, derived=True)]
    [block] = result.content
    assert isinstance(block, TextContent)
    line = block.text.splitlines()[-1]
    labels = [
        name
        for part in _parts(line)
        for name in (
            part.removeprefix("also: ").split(", ")
            if part.startswith("also: ")
            else [part.partition("(")[0]]
        )
    ]
    assert labels == ["change_over", "total_by", "compare", "rank", "share_of", "filter", "chart"]
