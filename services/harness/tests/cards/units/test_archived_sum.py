from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from common.materialisation.frame_ref import FrameRef
from harness.cards.frames.provenance import CardLineage, ProvenanceInput
from harness.cards.units import card as card_unit
from harness.cards.units.card import unit_card

from ...support.pipeline.version_results import version_facts, version_result
from .test_card import (
    _CV,
    _LEFT_OUT,
    _OPS,
    _ROOT_NODE,
    _SPEC,
    _SUM,
    _component,
    _lineage,
    _root,
    _sum_node,
    _sum_recipe,
)

pytestmark = pytest.mark.usefixtures("native_readers")

_INPUT = {"frame_ref": _ROOT_NODE}


@pytest.mark.parametrize(
    ("recipe", "summed"),
    [
        (_sum_recipe(), True),
        (
            _sum_recipe(
                tree=_sum_node(
                    _SUM
                    | {
                        "leave_out": [
                            _LEFT_OUT
                            | {
                                "covered": {
                                    "country/USA": {"refs": ["country/USA"], "group": False}
                                }
                            }
                        ]
                    },
                    {"frame_ref": _ROOT_NODE},
                )
            ),
            True,
        ),
        (_sum_recipe(roots=[_root(), _root("spec_" + "f" * 32)]), False),
        (_sum_recipe(anchor={"period": "2023", "rule": "half", "left_out": []}), False),
        (
            _sum_recipe(
                tree=_sum_node(
                    {"aggregation": "sum", "group_by": ["financingRecipient"]},
                    {"frame_ref": _ROOT_NODE},
                )
            ),
            False,
        ),
        (
            _sum_recipe(tree=_sum_node(_SUM | {"aggregation": "mean"}, {"frame_ref": _ROOT_NODE})),
            False,
        ),
        (
            _sum_recipe(
                tree=_sum_node(_SUM, {"frame_ref": _sum_node(_SUM, {"frame_ref": _ROOT_NODE})})
            ),
            False,
        ),
        (
            _sum_recipe(tree=_sum_node(_SUM | {"anchor_key": "k"}, {"frame_ref": _ROOT_NODE})),
            False,
        ),
        (_sum_recipe(roots=[_root() | {"scope": {"columns": ["party_kind"]}}]), False),
        (_sum_recipe(tree=_sum_node(_SUM | {"unit": "dcid:CurrencyUSD"}, _INPUT)), True),
        (
            _sum_recipe(
                tree=_sum_node(_SUM | {"unit": {"base": "CurrencyUSD", "year": 2020}}, _INPUT)
            ),
            False,
        ),
        (
            _sum_recipe(
                tree=_sum_node(
                    _SUM,
                    {
                        "frame_ref": _ROOT_NODE
                        | {"frame": {"spec_id": _OPS[0], "content_version": _OPS[1]}}
                    },
                )
            ),
            False,
        ),
    ],
    ids=[
        "one-sum-by-year",
        "leaves-one-out",
        "two-roots",
        "anchor",
        "no-period",
        "another-function",
        "two-nodes",
        "unknown-parameter",
        "unknown-root-scope",
        "unit-ref-pin",
        "converted-unit-pin",
        "input-names-another-frame",
    ],
)
async def test_only_one_sum_by_year_of_one_retrieval_can_change(
    monkeypatch: pytest.MonkeyPatch, recipe: dict[str, Any], summed: bool
) -> None:
    """The card keeps the sum where a release that reads no sum finds no arguments."""
    read: list[object] = []

    async def recipe_of(ref: object) -> dict[str, Any]:
        read.append(ref)
        return recipe

    monkeypatch.setattr(card_unit, "derived_recipe", recipe_of)
    lineage = _lineage(_OPS)

    total = await card_unit.read_summed_frame(lineage)
    card = unit_card(_component(_OPS[0]), lineage, total=total)

    assert len(read) == 1
    assert (card is not None) is summed
    if card is not None:
        recorded = recipe["tree"]["op_spec"]["parameters"]
        sent = recorded | ({"leave_out": [_LEFT_OUT]} if "leave_out" in recorded else {})
        assert (card.spec_id, card.args, card.total) == (
            _SPEC,
            {},
            card_unit.SummedFrame(
                frame=_OPS,
                root=(_SPEC, _CV),
                served=(_SPEC, _CV),
                parameters=sent,
            ),
        )
        stored = card.as_json()
        assert "args" not in stored
        assert card_unit.UnitCard.from_json(stored) == card


_RECORDED_SUM = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "cards" / "recorded_summed_manifest.json").read_text()
)


async def test_the_recorded_sum_of_health_aid_to_kenya_reads_as_one_sum_by_year(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The manifest's root is stored under a pair beside the one the data API serves, and the card's
    lineage has a third (`cv_28dd…`). The retrieval is matched by the served pair.
    """
    manifest = _RECORDED_SUM
    tree, (root,) = manifest["recipe"]["tree"], manifest["recipe"]["roots"]
    assert tree["inputs"]["frame_ref"] == {"root": 0, "frame": root["frame"]}
    assert root["frame"] != root["dataset"]
    ops = (manifest["spec_id"], manifest["content_version"])
    stored = (root["frame"]["spec_id"], root["frame"]["content_version"])
    served = (root["dataset"]["spec_id"], root["dataset"]["content_version"])

    async def recipe_of(ref: FrameRef) -> dict[str, Any]:
        assert (ref.spec_id, ref.content_version) == ops
        return manifest["recipe"]

    monkeypatch.setattr(card_unit, "derived_recipe", recipe_of)
    retrieval = version_result(version_facts(dataset=served[0], version=served[1]))
    keyed = (served[0], "cv_28dd5e9a76102736b2088a5eb928979a")
    assert keyed not in {stored, served}
    lineage = CardLineage(
        component_id="cmp_1", frame=ops, lineage=(ProvenanceInput(*keyed, retrieval),)
    )

    total = await card_unit.read_summed_frame(lineage)

    assert total == card_unit.SummedFrame(
        frame=ops, root=stored, served=served, parameters=tree["op_spec"]["parameters"]
    )
