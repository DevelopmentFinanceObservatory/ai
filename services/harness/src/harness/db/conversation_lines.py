"""Where a maintenance job writes its lines about single conversations.

A conversation's public id (`conversations.conversation_id`) opens a guest's
conversation, so no job prints it: its output is kept in a log. A line that
prints names the row id (`conversations.id`), which opens nothing. A `--count`
prints no such line, and `--ids-to` writes them, each with the public id, to
a new file or a new `gs://` object.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, TextIO

from google.cloud import storage
from pydantic import JsonValue

IDS_TO_HELP: Final = (
    "with --count, write each conversation's line, its public id included, to this "
    "new local file or new gs:// object; a public id opens a guest's conversation, "
    "so delete the file after use"
)
_CONTENT_TYPE: Final = "application/x-ndjson"


def report(out: TextIO, line: Mapping[str, JsonValue]) -> None:
    print(json.dumps(line), file=out, flush=True)


@dataclass(frozen=True)
class ConversationLines:
    """One run's lines about single conversations. They print to `out`, or, when
    `counting`, go to `ids` alone, each with its public id, and nowhere when `ids`
    is `None`."""

    out: TextIO
    counting: bool
    ids: TextIO | None = None
    # Each conversation's public id by its row id, held for `ids` alone.
    public_ids: dict[int, str] = field(default_factory=dict)
    _written: set[int] = field(default_factory=set)

    def write(self, pk: int, line: Mapping[str, JsonValue]) -> None:
        if not self.counting:
            report(self.out, line)
        elif self.ids is not None:
            self._written.add(pk)
            report(self.ids, {**line, "conversation_id": self.public_ids.get(pk)})

    def write_unchanged(self, event: str, pks: Sequence[int]) -> None:
        """Write a line to `ids` for each of `pks` that has none, so that naming a
        row id always gives its public id."""
        for pk in pks:
            if self.counting and pk not in self._written:
                self.write(pk, {"event": event, "conversation": pk, "outcome": "unchanged"})


async def with_ids(
    name: str, ids_to: str | None, work: Callable[[TextIO | None], Awaitable[int]]
) -> int:
    """Run `work` with the stream its `ConversationLines.ids` writes to, store what it
    wrote at `ids_to`, and return its exit status; 1 when `ids_to` cannot be stored,
    and 2, before `work` runs, when it exists or names no object. With no `ids_to`,
    `work` gets no stream."""
    if ids_to is None:
        return await work(None)
    bucket, _, blob = ids_to.removeprefix("gs://").partition("/")
    remote = ids_to.startswith("gs://")
    if (remote and not (bucket and blob)) or (not remote and os.path.lexists(ids_to)):
        print(f"{name}: --ids-to takes a new file or a new gs://BUCKET/NAME", file=sys.stderr)
        return 2
    ids = io.StringIO()
    status = await work(ids)
    if status and not ids.getvalue():
        # The run ended before it read a conversation, so the name stays free.
        return status
    try:
        if remote:
            await asyncio.to_thread(_upload, bucket, blob, ids.getvalue())
        else:
            _create(Path(ids_to), ids.getvalue())
    except Exception as exc:
        print(
            f"{name}: --ids-to was not written whole: {type(exc).__name__}. The target may "
            "exist and hold public ids: check it, and delete it",
            file=sys.stderr,
        )
        return 1
    return status


def _upload(bucket: str, blob: str, text: str) -> None:
    # Generation 0 matches an object that does not exist.
    storage.Client().bucket(bucket).blob(blob).upload_from_string(
        text, content_type=_CONTENT_TYPE, if_generation_match=0
    )


def _create(path: Path, text: str) -> None:
    """Write `text` to `path`, which must be new, readable by its owner alone."""
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
        try:
            file.write(text)
            file.flush()
        except BaseException:
            path.unlink(missing_ok=True)
            raise
