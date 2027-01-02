"""`harness.cited_frames_export` over seeded conversation, card lineage and turn rows."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import UTC, datetime
from typing import Any

import pytest
from harness import cited_frames_export
from harness.turn.slots.keys import ORCHESTRATOR_FRAMES_KEY
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

NOW = datetime(2026, 12, 15, 9, 30, 5, tzinfo=UTC)
CARD_AT = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
TURN_AT = datetime(2026, 12, 2, 8, 0, tzinfo=UTC)
OPEN_AT = datetime(2026, 12, 3, 8, 0, tzinfo=UTC)
PERSONAL = ("principal-alice", "conversation-one", "principal-bob", "conversation-two")


class _Blob:
    def __init__(self, bucket: _Bucket, name: str) -> None:
        self.bucket, self.name = bucket, name

    def upload_from_string(self, data: bytes, *, content_type: str, if_generation_match: int):
        assert if_generation_match == 0
        assert content_type == "application/x-ndjson"
        self.bucket.objects[self.name] = data


class _Bucket:
    name = "ai-frames"

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def blob(self, name: str) -> _Blob:
        return _Blob(self, name)


def _member(spec_id: str, content_version: str, *, served: tuple[str, str] | None = None) -> dict:
    manifest = (
        {"definition": {"spec_id": served[0]}, "content_version": served[1]} if served else {}
    )
    return {"spec_id": spec_id, "content_version": content_version, "manifest": manifest}


def _version_member(served: tuple[str, str], **version: Any) -> dict:
    """A member the version 1 conversion wrote: a version result under its own frame key."""
    facts = {
        "id": served[1],
        "dataset": {"id": served[0]},
        "built_at": "2026-12-01T00:00:00Z",
        **version,
    }
    frame = {"spec_id": f"spec_{2:032x}", "content_version": f"cv_{2:032x}"}
    manifest = {"version": facts, "frame_ref": frame, "role_keys": [], "stat_var_count": 1}
    return {**frame, "manifest": manifest}


# The pair a version result names, as dfo-apis writes its ids.
VERSION_PAIR = (f"spec_{1:032x}", f"cv_{1:032x}")


async def _conversation(engine: AsyncEngine, principal: str, conversation_id: str) -> int:
    async with engine.begin() as conn:
        return (
            await conn.execute(
                text(
                    "INSERT INTO conversations (principal, conversation_id) "
                    "VALUES (:p, :c) RETURNING id"
                ),
                {"p": principal, "c": conversation_id},
            )
        ).scalar_one()


async def _card(
    engine: AsyncEngine,
    pk: int,
    component_id: str,
    *,
    frame: tuple[str | None, str | None],
    requested: tuple[str | None, str | None] = (None, None),
    members: Any,
) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO conversation_card_lineage (conversation, component_id, spec_id, "
                "content_version, requested_spec_id, requested_content_version, members, "
                "created_at) VALUES (:pk, :cid, :s, :v, :rs, :rv, CAST(:m AS json), :at)"
            ),
            {
                "pk": pk,
                "cid": component_id,
                "s": frame[0],
                "v": frame[1],
                "rs": requested[0],
                "rv": requested[1],
                "m": json.dumps(members),
                "at": CARD_AT,
            },
        )


async def _turn(
    engine: AsyncEngine,
    pk: int,
    turn_index: int,
    *,
    status: str,
    frames: Any,
    at: datetime,
    user_text: str = "what did Kenya receive?",
) -> int:
    state = {ORCHESTRATOR_FRAMES_KEY: frames, "orchestrator:user_message": user_text}
    async with engine.begin() as conn:
        return (
            await conn.execute(
                text(
                    "INSERT INTO turn_cursors (conversation, turn_index, node, status, inputs, "
                    "state, updated_at) VALUES (:pk, :i, 'plan', :status, CAST(:inputs AS json), "
                    "CAST(:state AS json), :at) RETURNING id"
                ),
                {
                    "pk": pk,
                    "i": turn_index,
                    "status": status,
                    "inputs": json.dumps({"message": user_text}),
                    "state": json.dumps(state),
                    "at": at,
                },
            )
        ).scalar_one()


async def _turn_lineage(
    engine: AsyncEngine, turn: int, frame: tuple[str, str], members: Any
) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO turn_frame_lineage (turn, spec_id, content_version, members) "
                "VALUES (:t, :s, :v, CAST(:m AS json))"
            ),
            {"t": turn, "s": frame[0], "v": frame[1], "m": json.dumps(members)},
        )


async def _export(engine: AsyncEngine) -> tuple[int, _Bucket, str, str]:
    bucket, out, err = _Bucket(), io.StringIO(), io.StringIO()
    status = await cited_frames_export.run(engine, bucket=bucket, now=NOW, out=out, err=err)
    return status, bucket, out.getvalue(), err.getvalue()


async def test_the_export_holds_each_cited_pair_once_with_no_personal_field(
    pg_engine: AsyncEngine,
) -> None:
    one = await _conversation(pg_engine, "principal-alice", "conversation-one")
    two = await _conversation(pg_engine, "principal-bob", "conversation-two")
    # A card in conversation one: its served pair, the pair its write named,
    # and a member held under its own key but served under another pair.
    await _card(
        pg_engine,
        one,
        "cmp_a",
        frame=("spec_x", "cv_x"),
        requested=("spec_req", "cv_req"),
        members=[
            _member("spec_held", "cv_held", served=("spec_m", "cv_m")),
            _version_member(VERSION_PAIR),
        ],
    )
    # Conversation two has no card: a closed turn's registry names the same
    # frame and one with a store pair of its own, and its open turn's lineage
    # names a fetched frame and its member.
    await _turn(
        pg_engine,
        two,
        0,
        status="done",
        at=TURN_AT,
        frames={
            "f000001": {"ref": {"spec_id": "spec_x", "content_version": "cv_x"}, "view": {}},
            "f000002": {
                "ref": {"spec_id": "spec_f", "content_version": "cv_f"},
                "store_ref": {"spec_id": "spec_f", "content_version": "cv_store"},
                "view": {},
            },
        },
    )
    open_turn = await _turn(pg_engine, two, 1, status="running", at=OPEN_AT, frames={})
    await _turn_lineage(pg_engine, open_turn, ("spec_open", "cv_open"), [_member("spec_r", "cv_r")])

    status, bucket, out, err = await _export(pg_engine)

    assert (status, err) == (0, "")
    name = "exports/conversation-frames/v1/20261215T093005Z.jsonl"
    data = bucket.objects[name]
    assert out.splitlines() == [
        f"object: gs://ai-frames/{name}",
        "pairs: 8",
        f"sha256: {hashlib.sha256(data).hexdigest()}",
    ]
    lines = [json.loads(line) for line in data.decode().splitlines()]
    assert lines[0] == {
        "export_version": 1,
        "generated_at": "2026-12-15T09:30:05Z",
        "conversations": 2,
        "pairs": 8,
    }

    def pair(spec_id: str, cv: str, roles: list[str], n: int, at: datetime) -> dict[str, Any]:
        seen = at.isoformat().replace("+00:00", "Z")
        return {
            "spec_id": spec_id,
            "content_version": cv,
            "roles": roles,
            "conversations": n,
            "last_seen": seen,
        }

    assert lines[1:] == [
        pair(*VERSION_PAIR, ["member"], 1, CARD_AT),
        pair("spec_f", "cv_f", ["fetched"], 1, TURN_AT),
        pair("spec_f", "cv_store", ["fetched"], 1, TURN_AT),
        pair("spec_m", "cv_m", ["member"], 1, CARD_AT),
        pair("spec_open", "cv_open", ["fetched"], 1, OPEN_AT),
        pair("spec_r", "cv_r", ["member"], 1, OPEN_AT),
        pair("spec_req", "cv_req", ["requested"], 1, CARD_AT),
        pair("spec_x", "cv_x", ["fetched", "served"], 2, TURN_AT),
    ]
    assert all(
        set(line) == {"spec_id", "content_version", "roles", "conversations", "last_seen"}
        for line in lines[1:]
    )
    assert not any(value.encode() in data for value in (*PERSONAL, "Kenya"))


@pytest.mark.parametrize(
    ("seed", "refusal"),
    [
        pytest.param(
            lambda e, pk: _card(e, pk, "cmp_bad", frame=("spec_x", "cv_x"), members={}),
            "conversation_card_lineage conversation={pk} component_id='cmp_bad'",
            id="card members not a list",
        ),
        pytest.param(
            lambda e, pk: _card(
                e, pk, "cmp_half", frame=("spec_x", None), members=[_member("spec_x", "cv_x")]
            ),
            "conversation_card_lineage conversation={pk} component_id='cmp_half'",
            id="card pair missing a member",
        ),
        pytest.param(
            lambda e, pk: _card(
                e,
                pk,
                "cmp_version",
                frame=("spec_x", "cv_x"),
                members=[_version_member(VERSION_PAIR, built_at=None)],
            ),
            "a version result does not parse",
            id="card version result with no build time",
        ),
        pytest.param(
            lambda e, pk: _card(
                e,
                pk,
                "cmp_dataset",
                frame=("spec_x", "cv_x"),
                members=[_version_member(("not-a-dataset", VERSION_PAIR[1]))],
            ),
            "component_id='cmp_dataset': a version result does not parse",
            id="card version result whose dataset id is malformed",
        ),
        pytest.param(
            lambda e, pk: _turn(e, pk, 0, status="done", at=TURN_AT, frames={"f1": "spec_x"}),
            f"{ORCHESTRATOR_FRAMES_KEY}: entry 0 is a str, not a mapping",
            id="registry entry not a mapping",
        ),
        pytest.param(
            lambda e, pk: _turn(e, pk, 0, status="done", at=TURN_AT, frames={"f1": {"view": {}}}),
            "entry 0 names no frame",
            id="registry entry naming no frame",
        ),
        pytest.param(
            lambda e, pk: _turn(e, pk, 0, status="done", at=TURN_AT, frames=["spec_x"]),
            "the registry is a list",
            id="registry not a mapping",
        ),
    ],
)
async def test_a_row_that_does_not_decode_refuses_the_export(
    pg_engine: AsyncEngine, seed: Any, refusal: str
) -> None:
    pk = await _conversation(pg_engine, "principal-alice", "conversation-one")
    await _card(pg_engine, pk, "cmp_good", frame=("spec_ok", "cv_ok"), members=[_member("a", "b")])
    await seed(pg_engine, pk)

    status, bucket, out, err = await _export(pg_engine)

    assert (status, bucket.objects, out) == (1, {}, "")
    assert refusal.format(pk=pk) in err
    assert "1 row(s) do not decode; nothing was written" in err
    assert not any(value in err for value in ("not-a-dataset", "spec_x", "f1"))
