"""Studio quotes a user's words, a card title or a plan label through
`common.mcp.echoed_text.quoted_value`, so a quote inside them cannot close the
quotation a model reads."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from harness.agents.planner.prompt.brief import _reading_line
from harness.cards.records.plan import PlanAsk, PlanRecord
from harness.cards.records.text import SearchReading, _reading_lines
from harness.graph.answer import _total_sentence
from harness.graph.seeds import seeds_hand_back
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.phrasing import denominator_scope_phrase
from harness.plan.terms.records import DenominatorScope
from harness.tools.asks import removal_reply
from harness.tools.recall import quoted_list

_WORDS = 'aid to "Kenya"'
_QUOTED = '"aid to \\"Kenya\\""'


def _record() -> str:
    return PlanRecord(
        question=_WORDS,
        status=PlanStatus.DRAFT,
        revision="r1",
        approved_revision=None,
        periods=(),
        sources=(),
        decisions=(),
        asks=(PlanAsk(ask=_WORDS),),
        warnings=(),
        outputs=(),
        steps=(),
    ).render(budget=10_000)


@pytest.mark.parametrize(
    "rendered",
    [
        pytest.param(lambda: quoted_list([_WORDS]), id="tools.recall"),
        pytest.param(
            lambda: removal_reply({"removed": [], "kept_pinned": ["c1"], "titles": {"c1": _WORDS}}),
            id="tools.asks",
        ),
        pytest.param(
            lambda: denominator_scope_phrase(
                DenominatorScope.POOLED,
                measure="ODA",
                step=_WORDS,
                narrowed_by=None,
                entity="Kenya",
            ),
            id="plan.model.phrasing",
        ),
        pytest.param(
            lambda: _total_sentence(_WORDS, 3, set_by=None, across_recipients=None),
            id="graph.answer",
        ),
        pytest.param(
            lambda: seeds_hand_back([], [{"name": _WORDS, "reason": "stale"}], budgets={}),
            id="graph.seeds",
        ),
        pytest.param(
            lambda: _reading_line(SearchReading(text=_WORDS, status="no_data"), None),
            id="agents.planner.prompt.brief",
        ),
        pytest.param(
            lambda: "\n".join(
                _reading_lines(
                    1, SearchReading(text=_WORDS, status="no_data"), detail=0, folded=False
                )
            ),
            id="cards.records.text",
        ),
        pytest.param(_record, id="cards.records.plan"),
    ],
)
def test_a_quote_in_the_users_words_cannot_close_their_quotation(
    rendered: Callable[[], str | None],
) -> None:
    text = rendered()

    assert text is not None
    assert _QUOTED in text, text
    assert '"aid to "Kenya""' not in text
