"""The orchestrator's `recall` tool and the replies its `remove_cards` gives."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from types import FunctionType
from typing import TYPE_CHECKING, Any

from common.mcp.echoed_text import quoted_value
from common.reading.lists import joined
from data_mcp.refusals.codes import ToolErrorCode

from harness.pipeline.contracts import HarnessCode
from harness.tools.budgets import failed, spend
from harness.tools.call import OrchestratorCall
from harness.turn.conversation.state import RecallPart, RecallRefusedError

if TYPE_CHECKING:
    from harness.tools.build import ToolContext


def nothing_removed_note(
    component_ids: Sequence[str],
    *,
    kept_pinned: Collection[str],
    already_off: Collection[str],
    missing: Collection[str],
    all_cards: bool,
) -> str:
    """What a `remove_cards` call that took nothing off met, a sentence per
    outcome: cards the user pinned, named cards already off the canvas, ids
    this conversation never held, and, for `all_cards`, a canvas with no
    card left to take off."""
    sentences: list[str] = []
    if kept_pinned:
        sentences.append(
            "The user pinned the cards in kept_pinned, so they stay on the canvas. The user "
            "can unpin one from the card's menu (Unpin from Canvas) and then ask again."
        )
    if already_off:
        sentences.append(
            "Those cards were already off the canvas."
            if len(already_off) == len(set(component_ids))
            else "The cards in already_off were already off the canvas."
        )
    if missing:
        sentences.append("No card of this conversation has the ids in not_in_conversation.")
    if all_cards and not kept_pinned:
        sentences.append("The canvas was already empty.")
    return " ".join(sentences)


REMOVAL_KEYS = frozenset({"removed", "kept_pinned", "titles", "note"})


def quoted_list(titles: Sequence[str]) -> str:
    """`titles` quoted and joined: "A", "A" and "B", or "A", "B", and "C"."""
    return joined([quoted_value(title, cap=False) for title in titles])


def build_recall(ctx: ToolContext) -> FunctionType:
    """The orchestrator's `recall` tool over `ctx`."""
    recall_part = ctx.recall_part

    async def recall(
        part: RecallPart,
        call: OrchestratorCall,
        turn: int | None = None,
        component_id: str | None = None,
    ) -> dict[str, Any]:
        """Read back what an earlier turn of this conversation did: the
        sources and decisions of a plan, what a search read, or the user's
        canvas. A long plan or reading comes with its detail shortened.

        `part`: "plan" for the plan records of a turn, "readings" for the
        search readings of a turn, "canvas" for the conversation's cards, or,
        with `component_id`, that one card's stored entry. A card that draws
        more than its entry lists says so: `entities_truncated` and
        `series_truncated` give how many are listed and how many it draws, and
        make_charts on the same card reads any other. The canvas listing
        ranks cards by the turn that drew them and holds no card's place on
        the canvas. Each card it lists names its `turn`:
        - `blocks`: cards with their facts, while places remain:
          this turn's cards on the canvas, then the pinned ones, then the
          other cards on the canvas, newest turn first.
        - `titles`: the next cards of those three groups, by id, title and
          type.
        - `off_canvas`: cards off the canvas by id, title and type, a whole
          turn at a time, this turn's first, then newest turn first.
        - `counted`: for each turn with cards no list holds, how many are on
          the canvas (`on_canvas`) and how many off it (`off_canvas`).
        - `counted_rest`: the same two counts for older turns' cards and
          cards of no recorded turn.
        For a plan or readings, `turn` is the turn's number as the
        conversation digest counts them; leave it out for the newest turn
        that has the part. A target that does not exist is refused with the
        values that do.
        """
        listing = part == "canvas" and component_id is None
        spent = spend(call, "recall_canvas" if listing else "recall")
        if spent:
            return spent
        if recall_part is None:
            return failed(HarnessCode.TOOL_NOT_CONFIGURED, "recall is not available on this server")
        try:
            return await recall_part(part=part, turn=turn, component_id=component_id)
        except RecallRefusedError as exc:
            return {
                "refusal": str(exc),
                "code": ToolErrorCode.REQUEST_INVALID.value,
                "legal": exc.legal,
            }

    return recall
