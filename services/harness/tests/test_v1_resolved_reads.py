"""The modules that read a spec block's version 1 `resolved` member are the ones listed.

A version 1 resolve envelope's block states what Search resolved under `resolved`; a `/v2`
part states it on the part itself, which `harness.plan.search.answer.spec_block_view` keeps
whole and restates under `resolved` for the readers that read blocks. Studio reads `/v2`
parts, so a new reader of `resolved` reads the version 1 shape. This test finds every read
of the member, `x["resolved"]` or `x.get("resolved")`, in the harness source and holds the
modules reading it to `_READERS`, so a module added to the list is a choice made in review.
"""

from __future__ import annotations

import ast
from pathlib import Path

_SRC = Path(__file__).parents[1] / "src"
_MEMBER = "resolved"

# Each module reading a block's `resolved` member, by its path under `src`.
_READERS = frozenset(
    {
        "harness/agents/planner/draft/model.py",
        "harness/agents/planner/submit/alignment/bases.py",
        "harness/agents/planner/submit/chain.py",
        "harness/agents/planner/submit/pins.py",
        "harness/cards/records/text.py",
        "harness/cards/units/card.py",
        "harness/cards/units/changes.py",
        "harness/cards/units/offer.py",
        "harness/cards/units/place_options.py",
        "harness/cards/units/prices.py",
        "harness/pipeline/contracts.py",
        "harness/pipeline/prices.py",
        "harness/plan/search/envelope.py",
        "harness/plan/search/groups.py",
        "harness/plan/search/scope_choices.py",
        "harness/plan/state/plan_slots.py",
        "harness/plan/terms/licence.py",
        "harness/studio/edit/titles.py",
        "harness/studio/translate/details.py",
        "harness/turn/slots/searches.py",
        "harness/turn/slots/units.py",
    }
)


def _reads_member(tree: ast.AST) -> bool:
    """Whether `tree` reads `_MEMBER` by subscript or by `.get`."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.slice, ast.Constant)
            and node.slice.value == _MEMBER
        ):
            return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == _MEMBER
        ):
            return True
    return False


def test_only_the_listed_modules_read_a_block_s_resolved_member() -> None:
    readers = {
        path.relative_to(_SRC).as_posix()
        for path in sorted(_SRC.rglob("*.py"))
        if _reads_member(ast.parse(path.read_text(), filename=str(path)))
    }

    assert readers == _READERS
