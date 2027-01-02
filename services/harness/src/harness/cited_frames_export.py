"""Exports the frame pairs the stored conversations cite, for dfo-apis' cited-frame backfill.

`python -m harness.cited_frames_export --bucket BUCKET` reads three sources in one read-only,
repeatable-read transaction, each through the decoder the harness itself reads it with:

- `conversation_card_lineage`: each card's served pair (`spec_id`, `content_version`), the pair
  its write named (`requested_spec_id`, `requested_content_version`), and the served pair of each
  member of its lineage (`harness.cards.frames.provenance.lineage_from_json`, `_served_pair`);
- `turn_frame_lineage`: each frame an open turn's state names, and the served pair of each member
  of its lineage;
- the frames registry in each turn's state (`turn_cursors.state` under
  `harness.turn.slots.keys.ORCHESTRATOR_FRAMES_KEY`), each entry's `ref` and `store_ref`
  (`harness.turn.slots.frames.frame_store_keys`). A closed turn keeps the registry: closing drops
  only `harness.turn.store.WAITING_HISTORY_KEY` from the state, and nothing deletes a closed
  `turn_cursors` row but its conversation's deletion. `serialize.stored_in` does not list the
  registry because it names the keys of the `conversations` row, and the registry lives in the
  turn's own row.

It writes JSON Lines to `gs://BUCKET/exports/conversation-frames/v1/<UTC timestamp>.jsonl`,
create-only: a header `{"export_version": 1, "generated_at", "conversations", "pairs"}`, then one
line per distinct pair, sorted, `{"spec_id", "content_version", "roles", "conversations",
"last_seen"}`. `roles` lists how the conversations name the pair (`Role`), `conversations` counts
the conversations that name it, and `last_seen` is the latest time one did: the card row's
`created_at`, or the turn's `updated_at`. The export holds no principal, conversation id, message
text or any other field of a conversation. It prints the object's URL, the pair count and the
SHA-256 of the bytes written.

A row it cannot decode refuses the run: a card lineage whose members do not decode or whose pair
names one member and not the other, a registry that is not a mapping or holds an entry that is
not a mapping or names no frame, or a pair member that is not text. Every such row is printed to
stderr by its table and database key, with no stored value, and nothing is written.

The module sits outside the harness layers, beside `harness.langfuse_export`, because it reads
with the decoders of `harness.cards` and `harness.turn`, which `harness.db` sits below. It connects
as the harness does (`harness.db.engine.run_job`). The identity that runs it
needs object create on the bucket's `exports/conversation-frames/` prefix.

Exit status: 0 when the export was written, 1 when a row does not decode or the write failed, and
2 on a usage error or with no or an invalid database configuration.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol, TextIO

from common.service.job import job
from google.cloud import storage
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from harness.cards.frames.provenance import (
    CardLineageDecodeError,
    ProvenanceInput,
    lineage_from_json,
)
from harness.db import version_1
from harness.db.engine import run_job
from harness.turn.slots.frames import frame_store_keys
from harness.turn.slots.keys import ORCHESTRATOR_FRAMES_KEY

EXPORT_VERSION = 1
PREFIX = "exports/conversation-frames/v1"
_CONTENT_TYPE = "application/x-ndjson"

_CARD_ROWS = text(
    "SELECT conversation, component_id, spec_id, content_version, requested_spec_id, "
    "requested_content_version, members, created_at FROM conversation_card_lineage "
    "ORDER BY conversation, component_id"
)
_TURN_LINEAGE_ROWS = text(
    "SELECT l.turn, t.conversation, l.spec_id, l.content_version, l.members, t.updated_at "
    "FROM turn_frame_lineage l JOIN turn_cursors t ON t.id = l.turn "
    "ORDER BY l.turn, l.spec_id, l.content_version"
)
_REGISTRY_ROWS = text(
    "SELECT id, conversation, updated_at, state -> CAST(:key AS text) AS frames "
    "FROM turn_cursors WHERE state -> CAST(:key AS text) IS NOT NULL ORDER BY id"
)


class Role(StrEnum):
    """How a conversation names a pair."""

    # A card's frame, the pair the platform's resolved revision names.
    SERVED = "served"
    # The pair a card's write named when that was another pair.
    REQUESTED = "requested"
    # A retrieval a card's or a fetched frame's lineage rests on, by the pair apis serves it under.
    MEMBER = "member"
    # A frame a turn fetched or built, by its registry `ref` or `store_ref`.
    FETCHED = "fetched"


type Pair = tuple[str, str]


@dataclass
class _Seen:
    roles: set[Role] = field(default_factory=set)
    conversations: set[int] = field(default_factory=set)
    last_seen: datetime | None = None


@dataclass
class Collected:
    """The pairs the conversations cite and the rows that did not decode."""

    pairs: dict[Pair, _Seen] = field(default_factory=dict)
    refusals: list[str] = field(default_factory=list)

    def note(self, pair: Pair, role: Role, *, conversation: int, at: datetime) -> None:
        seen = self.pairs.setdefault(pair, _Seen())
        seen.roles.add(role)
        seen.conversations.add(conversation)
        if seen.last_seen is None or at > seen.last_seen:
            seen.last_seen = at

    @property
    def conversations(self) -> int:
        return len({pk for seen in self.pairs.values() for pk in seen.conversations})


class _UndecodablePairError(ValueError):
    pass


def _pair(spec_id: object, content_version: object) -> Pair | None:
    """The pair of two stored members, `None` when both are null.

    Raises:
        _UndecodablePairError: one member is null and not the other, or a member is not text.
    """
    if spec_id is None and content_version is None:
        return None
    if not isinstance(spec_id, str) or not isinstance(content_version, str):
        kinds = f"{type(spec_id).__name__}, {type(content_version).__name__}"
        raise _UndecodablePairError(f"a pair of ({kinds}) is not two strings")
    return spec_id, content_version


def _served_pair(member: ProvenanceInput) -> Pair | None:
    """The pair dfo-apis serves a lineage member under, from either stored form.

    A conversation the version 1 conversion has not reached holds version 1 `get_data`
    manifests, each naming its own pair. One that names none was minted under its frame key.
    Every other member holds a version result (`ProvenanceInput.served_ref`).

    Raises:
        _UndecodablePairError: the pair is not two strings, or a version result does not parse.
    """
    if "version" in member.manifest:
        try:
            served = member.served_ref
        except ValueError as exc:  # `RetrievedError`, or an id that is not a frame's
            raise _UndecodablePairError("a version result does not parse") from exc
        return _pair(served["spec_id"], served["content_version"])
    spec_id = version_1.manifest_spec_id(member.manifest)
    content_version = member.manifest.get("content_version")
    if spec_id and content_version:
        return _pair(spec_id, content_version)
    return _pair(member.spec_id, member.content_version)


def _member_pairs(members: object) -> list[Pair]:
    """The pair apis serves each member of a stored lineage under.

    Raises:
        CardLineageDecodeError: `members` is not a stored lineage.
        _UndecodablePairError: a member's served pair is not two strings.
    """
    pairs = []
    for member in lineage_from_json(members):
        pair = _served_pair(member)
        if pair is None:
            raise _UndecodablePairError("a lineage member names no pair")
        pairs.append(pair)
    return pairs


def _reason(exc: CardLineageDecodeError | _UndecodablePairError) -> str:
    """Why a row does not decode, with no stored value: a decoder's own message can quote one."""
    if isinstance(exc, _UndecodablePairError):
        return str(exc)
    behind = f" ({type(exc.__cause__).__name__})" if exc.__cause__ is not None else ""
    return f"the stored lineage does not decode{behind}"


def _add_card(collected: Collected, row: Any) -> None:
    where = (
        f"conversation_card_lineage conversation={row.conversation} "
        f"component_id={row.component_id!r}"
    )
    try:
        served = _pair(row.spec_id, row.content_version)
        requested = _pair(row.requested_spec_id, row.requested_content_version)
        members = _member_pairs(row.members)
    except (CardLineageDecodeError, _UndecodablePairError) as exc:
        collected.refusals.append(f"{where}: {_reason(exc)}")
        return
    seen = {"conversation": row.conversation, "at": row.created_at}
    if served is not None:
        collected.note(served, Role.SERVED, **seen)
    if requested is not None and requested != served:
        collected.note(requested, Role.REQUESTED, **seen)
    for pair in members:
        collected.note(pair, Role.MEMBER, **seen)


def _add_turn_lineage(collected: Collected, row: Any) -> None:
    where = f"turn_frame_lineage turn={row.turn} spec_id={row.spec_id!r}"
    try:
        members = _member_pairs(row.members)
    except (CardLineageDecodeError, _UndecodablePairError) as exc:
        collected.refusals.append(f"{where}: {_reason(exc)}")
        return
    seen = {"conversation": row.conversation, "at": row.updated_at}
    collected.note((row.spec_id, row.content_version), Role.FETCHED, **seen)
    for pair in members:
        collected.note(pair, Role.MEMBER, **seen)


def _add_registry(collected: Collected, row: Any) -> None:
    where = f"turn_cursors id={row.id} {ORCHESTRATOR_FRAMES_KEY}"
    frames = row.frames
    if frames is None:
        return
    if not isinstance(frames, Mapping):
        collected.refusals.append(f"{where}: the registry is a {type(frames).__name__}")
        return
    keys = []
    for position, (frame_id, entry) in enumerate(frames.items()):
        named = frame_store_keys({ORCHESTRATOR_FRAMES_KEY: {frame_id: entry}})
        if named.skipped:
            collected.refusals.append(
                f"{where}: entry {position} is a {type(entry).__name__}, not a mapping"
            )
            return
        if not named.keys:
            collected.refusals.append(f"{where}: entry {position} names no frame")
            return
        keys.extend(named.keys)
    for pair in keys:
        collected.note(pair, Role.FETCHED, conversation=row.conversation, at=row.updated_at)


async def collect(conn: AsyncConnection) -> Collected:
    """The pairs every stored conversation cites, read on `conn`."""
    collected = Collected()
    async for row in await conn.stream(_CARD_ROWS):
        _add_card(collected, row)
    async for row in await conn.stream(_TURN_LINEAGE_ROWS):
        _add_turn_lineage(collected, row)
    async for row in await conn.stream(_REGISTRY_ROWS, {"key": ORCHESTRATOR_FRAMES_KEY}):
        _add_registry(collected, row)
    return collected


def _timestamp(at: datetime) -> str:
    return at.astimezone(UTC).isoformat().replace("+00:00", "Z")


def encode(collected: Collected, *, generated_at: datetime) -> bytes:
    """The export's JSON Lines: the header, then one line per pair in sorted order."""
    header = {
        "export_version": EXPORT_VERSION,
        "generated_at": _timestamp(generated_at),
        "conversations": collected.conversations,
        "pairs": len(collected.pairs),
    }
    lines = [header]
    for (spec_id, content_version), seen in sorted(collected.pairs.items()):
        assert seen.last_seen is not None  # `Collected.note` sets it with the first role
        lines.append(
            {
                "spec_id": spec_id,
                "content_version": content_version,
                "roles": sorted(seen.roles),
                "conversations": len(seen.conversations),
                "last_seen": _timestamp(seen.last_seen),
            }
        )
    return "".join(json.dumps(line, separators=(",", ":")) + "\n" for line in lines).encode()


def object_name(at: datetime) -> str:
    """The export's object name for a run at `at`."""
    return f"{PREFIX}/{at.astimezone(UTC).strftime('%Y%m%dT%H%M%SZ')}.jsonl"


class Blob(Protocol):
    def upload_from_string(
        self, data: bytes, *, content_type: str, if_generation_match: int
    ) -> object: ...


class Bucket(Protocol):
    """The slice of `google.cloud.storage.Bucket` the export writes through."""

    name: str

    def blob(self, name: str) -> Blob: ...


async def run(
    engine: AsyncEngine,
    *,
    bucket: Bucket,
    now: datetime,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
) -> int:
    """Read the cited pairs, write the export to `bucket` and print where. Returns the exit status."""
    repeatable = engine.execution_options(isolation_level="REPEATABLE READ")
    async with repeatable.connect() as conn, conn.begin():
        await conn.execute(text("SET TRANSACTION READ ONLY"))
        collected = await collect(conn)
    if collected.refusals:
        for refusal in collected.refusals:
            print(f"cited_frames_export: {refusal}", file=err)
        print(
            f"cited_frames_export: {len(collected.refusals)} row(s) do not decode; "
            "nothing was written",
            file=err,
        )
        return 1
    data = encode(collected, generated_at=now)
    name = object_name(now)
    await asyncio.to_thread(
        bucket.blob(name).upload_from_string,
        data,
        content_type=_CONTENT_TYPE,
        if_generation_match=0,
    )
    print(f"object: gs://{bucket.name}/{name}", file=out)
    print(f"pairs: {len(collected.pairs)}", file=out)
    print(f"sha256: {hashlib.sha256(data).hexdigest()}", file=out)
    return 0


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m harness.cited_frames_export",
        description="Write the frame pairs the stored conversations cite to the frame bucket, "
        f"under {PREFIX}/, as JSON Lines with no personal data.",
    )
    parser.add_argument("--bucket", required=True, help="the frame bucket to write the export to")
    return parser.parse_args(argv)


@job("cited_frames_export")
def main(argv: Sequence[str] | None = None) -> int:
    """Run the export and print where it went. Returns the exit status."""
    arguments = _arguments(argv)

    async def work(engine: AsyncEngine) -> int:
        bucket = storage.Client().bucket(arguments.bucket)
        return await run(engine, bucket=bucket, now=datetime.now(UTC))

    return run_job("cited_frames_export", work)


if __name__ == "__main__":
    sys.exit(main())
