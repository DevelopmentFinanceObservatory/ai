"""Coverage that exercises the rollback readers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from harness.cards.frames.legacy import derived as derived_frames
from harness.cards.frames.provenance import (
    CardLineage,
    ProvenanceInput,
    lineage_from_json,
)
from harness.cards.units import card as card_unit
from harness.cards.units.card import unit_card
from harness.db import version_1
from harness.studio.translate.recording import RecordingExecutor
from harness.studio.translate.translator import Translator
from harness.turn.conversation.state import ConversationState
from harness.wire.frames import component_created
from testkit.harness.turn_driver import unconnected_store

from ...support.pipeline.version_results import version_facts, version_result
from .test_card import (
    _CV,
    _KENYA,
    _LEFT_OUT,
    _OPS,
    _ROOT_NODE,
    _SPEC,
    _SUM,
    _component,
    _lineage,
    _part_block,
    _root,
    _sum_node,
    _sum_recipe,
)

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
    """A card on a derived frame reads its recipe once, and changes only when
    the recipe is one `aggregate` sum by year over the card's one retrieval:
    the card then reads the retrieval as a plain card does, keeping the sum,
    and stores it where a release that reads no sum finds no arguments."""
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
    """The recorded manifest of the sum by year and recipient of health aid
    to Kenya. Its tree names each node's frame, the root node's
    among them, and its root is stored under a pair of its own beside the
    pair the data API serves (`dataset`). The card's lineage holds the
    retrieval under the frame key the harness recorded for it
    (`cv_28dd…`), a third pair. The card reads it as one sum of that
    retrieval, matched by the served pair, and keeps the served pair to
    describe it by."""
    manifest = _RECORDED_SUM
    tree, (root,) = manifest["recipe"]["tree"], manifest["recipe"]["roots"]
    assert tree["inputs"]["frame_ref"] == {"root": 0, "frame": root["frame"]}
    assert root["frame"] != root["dataset"]
    ops = (manifest["spec_id"], manifest["content_version"])
    stored = (root["frame"]["spec_id"], root["frame"]["content_version"])
    served = (root["dataset"]["spec_id"], root["dataset"]["content_version"])

    async def manifest_of(ref: Any) -> dict[str, Any]:
        assert (ref.spec_id, ref.content_version) == ops
        return manifest

    monkeypatch.setattr(derived_frames, "read_derived_manifest", manifest_of)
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


_PLAN_SUM_CARD = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "cards" / "recorded_plan_sum_card.json").read_text()
)


@pytest.mark.xfail(
    strict=True,
    reason="summed frame recipe: the recorded derived manifest's root names the version 1 "
    "pair its retrieval was served under, which a converted lineage serves under the /v2 "
    "dataset; sums on /v2 are a route 5 derive, not yet built",
)
async def test_a_plan_runs_recorded_sum_offers_its_years_and_its_one_recipient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plan run drew the sum by year of health aid to Kenya. The runner
    recorded the retrieval it summed under a frame pair of its own, which
    differs from the lineage's frame key and from the store's, and all three
    name the pair the data API serves. The card is read as the plan path reads it
    (`read_summed_frame`, then `harness.studio.translate.translator.Translator._changeable_card`)
    and offers
    its years and its one recipient."""
    recorded = _PLAN_SUM_CARD
    manifest = recorded["derived_manifest"]
    (root,) = manifest["recipe"]["roots"]
    (stored,) = lineage_from_json(recorded["lineage"])
    # The lineage as a load converts it: its dataset imported to a `/v2` dataset.
    imported = "spec_" + "9" * 32
    member = ProvenanceInput(
        imported,
        stored.content_version,
        version_1.version_result(
            stored.manifest, dataset_id=imported, aliases={str(stored.spec_id): imported}
        ),
    )
    assert (member.spec_id, member.content_version) != tuple(root["frame"].values())
    assert member.served_ref == root["dataset"]
    ops = (manifest["spec_id"], manifest["content_version"])

    async def manifest_of(ref: Any) -> dict[str, Any]:
        assert (ref.spec_id, ref.content_version) == ops
        return manifest

    monkeypatch.setattr(derived_frames, "read_derived_manifest", manifest_of)
    component = recorded["component"]
    lineage = CardLineage(component_id=component["component_id"], frame=ops, lineage=(member,))
    # The recorded resolve block's dataset, its recipient and the years it holds, as
    # the block of a route 4 part describing it.
    recorded_block = recorded["search_block"]
    held = recorded_block["resolved"]["years_with_data"]
    block = _part_block(
        recorded_block["spec_id"],
        _KENYA,
        years=(held["start_year"], held["end_year"]),
    )
    conversation = ConversationState(conversation_id="c1")
    conversation.turn.specs = {block["spec_id"]: block}
    translator = Translator(
        conversation=conversation,
        recorder=RecordingExecutor(_no_call, store=unconnected_store()),
        places=True,
    )
    created = component_created(component, step_id="s1")

    card = translator._changeable_card(
        component,
        lineage,
        created=created,
        intent=recorded["stored_intent"],
        total=await card_unit.read_summed_frame(lineage),
    )

    assert card is not None and created.card_changes is not None
    window = created.card_changes.window
    drawn = component["fact_summary"]["window"]
    assert window is not None
    assert (str(window.start_year), str(window.end_year)) == (drawn["start"], drawn["end"])
    (places,) = created.card_changes.places or ()
    assert [place.id for place in places.chosen] == recorded_block["definition"]["identity"][
        "entities"
    ]["destination"]


async def _no_call(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
    raise AssertionError(f"no tool call expected, got {tool}")
