"""Writes the dataset references the harness's database stores, for dfo-apis' identity snapshot.

`python -m harness.identity_references_export --release RELEASE --out PATH` writes the `ai` part
of the snapshot dfo-apis rehearses the move of version 1 dataset ids on. `RELEASE` is the
`release` of the cutover taxonomy packaged with dfo-apis, and `PATH` a new local file or a new
`gs://` object. dfo-apis' `dfo_apis.maintenance.identity_parts` defines the format and
`scripts/identity_assemble.py` there joins this part with those of dfo-apis and the website.

The part is JSON Lines: a header, one line per reference, and a trailer. A reference is one
occurrence of a `spec_` or `ops_` id in a column of `SOURCES`, wherever its writer put it: a
member's value, a list item, an object key, part of a longer string (`source_spec_<hex>`,
`<id>:<axis>`), a text, or a JSON document held as a string, as a stored plan is. Its line holds:

- the content version stated beside the id, in each form a writer states a pair (`_versions`),
- the identity document of the id, once per id, taken only where it hashes to the id. The trailer
  names, as `definitions_withheld`, each id that has only documents that do not.

A line never holds rendering options: no row states those of a pair.

The run accounts for every column of the database, listed from `pg_catalog`. Each is read by a
source, named in `UNREAD` with a reason, or of a type that cannot hold an id. Any other column
stops the run, and so does a table outside the harness's schema that is no archived ADK table.
The database searches the text of every read and unread column for ids and versions, and returns
those alone. The trailer lists the ids no line names, and the versions no line names, as
`<id>@<version>` where the text states the version straight after an id. The assembler refuses
both until an operator accepts them. Two members hold the digest of a frame in the form of a
version, and the search leaves out both: a computed frame's `frame_content_version`, and the
`content_version` of each entry of a combined dataset's `trace.components`.

Two statements check the extraction, which walks the decoded JSON. The database counts the ids
in each column's text and its `spec_id` members that name none, and the run stops when a
column's count differs from what the walk found. An answer option that offers no dataset has its
place in the question, such as `o2`, as its `spec_id`, and so has an answer that picks it. The part
counts none of these, and the summary says how many there are (`option_places`).

Everything is read in one read-only repeatable-read transaction, as the harness's own role
(`harness.db.engine.run_job`). The part, the output and the errors hold ids, column names and
counts, with no text of a conversation, principal, conversation id or token. An error of the
database or a parser can quote a stored value, so its class, SQLSTATE and code lines alone are
printed.

Exit status: 0 when the part was written, 1 when the run refused or failed and wrote nothing,
and 2 on a usage error or with no or an invalid database configuration.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import secrets
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Protocol, TextIO

from common.service.failure import StatedError, describe_failure, failure_names
from common.service.job import job
from data_mcp.definitions.identity import canonicalize, spec_id_for
from google.api_core.exceptions import PreconditionFailed
from google.cloud import storage
from sqlalchemy.ext.asyncio import AsyncEngine

from harness.db.engine import run_job
from harness.db.errors import driver_connection

_JOB: Final = "identity_references_export"
_CONTENT_TYPE: Final = "application/x-ndjson"

# The part format of dfo-apis' `identity_parts`: its version, its id and version grammars, the
# form of a retired collection's id, and the types no id fits in.
PART_VERSION: Final = 1
_ID: Final = r"(?:spec_[0-9a-f]{32}|ops_[0-9a-f]{6,64})"
_VERSION: Final = r"(?:cv_[0-9a-f]{32}|ocv_[0-9a-f]{6,64})"
# An id anywhere in a text, in the syntax Python and Postgres share.
ID_IN_TEXT: Final = r"(spec_[0-9a-f]{32}|ops_[0-9a-f]{6,64})(?![0-9a-f])"
_IDLESS_TYPES: Final = frozenset(
    {
        "bigint",
        "boolean",
        "date",
        "double precision",
        "integer",
        "interval",
        "numeric",
        "real",
        "smallint",
        "time without time zone",
        "timestamp with time zone",
        "timestamp without time zone",
        "uuid",
    }
)

_IS_ID: Final = re.compile(_ID)
_IS_VERSION: Final = re.compile(_VERSION)
_IS_COLLECTION: Final = re.compile(r"col_[0-9a-zA-Z_]{1,64}")
# An answer option that offers no dataset, by its place in its question (`asks.ask_candidates`).
_IS_OPTION: Final = re.compile(r"o[1-9][0-9]*")
_FIND_ID: Final = re.compile(ID_IN_TEXT)
# What a text states between an id and its version: `<id>/<version>`, `<id>/versions/<version>`,
# `<id>?version=<version>`, `` `<id>` at `<version>` ``, or `<id>, <version>`. It takes every form
# dfo-apis' `IN_TEXT` does.
_BETWEEN: Final = "(?:/versions/|[?&](?:v|version|content_version)=|`?(?:[/:@|]|, ?| at )`?)"
# The version straight after an id, or in the next member of a pair written as JSON inside a
# sentence.
_VERSION_AFTER: Final = re.compile(
    rf'(?:{_BETWEEN}|"\s*,\s*"content_version"\s*:\s*")({_VERSION})(?![0-9a-f])'
)
# A version anywhere in a text, with the id straight before it, in the shared syntax.
VERSION_IN_TEXT: Final = rf"(?:{ID_IN_TEXT}{_BETWEEN})?({_VERSION})(?![0-9a-f])"
# The digest of a computed frame's bytes, in JSON or in JSON held as a string. The frame's reference
# is its `ops_` id and `ocv_` version, so the search for versions passes over this member.
_FRAME_DIGEST: Final = r'\\*"frame_content_version\\*"\s*:\s*\\*"cv_[0-9a-f]{32}(?![0-9a-f])'
_IS_DIGEST: Final = re.compile(r"cv_[0-9a-f]{32}")
# A member that names a dataset (`spec_id`, `source_spec_id`, `requested_spec_id`).
_ID_KEY: Final = re.compile(r"[a-z_]*spec_id")

# The rows one round trip reads: documents run to megabytes, and Postgres takes about 20
# microseconds for each id it finds.
_DOCUMENT_ROWS: Final = 10
_SEARCH_ROWS: Final = 50


class ExportRefusedError(StatedError):
    """The run stopped on a check. The message holds names, ids and counts alone."""


@dataclass(frozen=True)
class Source:
    """A source of the part, read from `table`: `pairs` are its columns naming an id, each with
    the column of the content version beside it, and `documents` its JSON columns. A database may
    lack the table only when `absent` says why."""

    name: str
    table: str
    documents: tuple[str, ...] = ()
    pairs: tuple[tuple[str, str | None], ...] = ()
    absent: str | None = None

    @property
    def columns(self) -> tuple[str, ...]:
        return (*(name for pair in self.pairs for name in pair if name), *self.documents)


SOURCES: Final = (
    Source(
        "conversation_card_lineage",
        "conversation_card_lineage",
        documents=("members",),
        pairs=(
            ("spec_id", "content_version"),
            ("requested_spec_id", "requested_content_version"),
        ),
    ),
    Source("conversation_components.entry", "conversation_components", ("entry",)),
    Source("conversation_turns.record", "conversation_turns", ("record",)),
    Source("conversations.turn_state", "conversations", ("turn_state",)),
    Source("runs.record", "runs", ("record",)),
    Source("runs.submission", "runs", ("submission",)),
    Source("runs.retrievals", "runs", ("retrievals",)),
    Source("run_plans.plan", "run_plans", ("plan",)),
    Source("agent_records.body", "agent_records", ("body",)),
    Source("turn_specs", "turn_specs", documents=("block",), pairs=(("spec_id", None),)),
    Source(
        "turn_frame_lineage",
        "turn_frame_lineage",
        documents=("members",),
        pairs=(("spec_id", "content_version"),),
    ),
    Source("turn_cursors.node_input", "turn_cursors", ("node_input",)),
    Source("turn_cursors.pause_payload", "turn_cursors", ("pause_payload",)),
    Source("turn_cursors.inputs", "turn_cursors", ("inputs",)),
    Source("turn_cursors.state", "turn_cursors", ("state",)),
    Source("turn_cursors.error", "turn_cursors", ("error",)),
    # Rows as they were before a rewrite or conversion, some of which `conversion_restore` puts back.
    Source(
        "plan_rewrite_backup.row",
        "plan_rewrite_backup",
        ("row",),
        absent="the database has no table plan_rewrite_backup, which plan_rewrite --drop-backup "
        "drops and a rewrite creates",
    ),
)

_ADK: Final = "adk_archive_"
_KEY = "the key of a conversation, turn or component, or of the lease on one"
_OWN = "a state, kind, stamp or digest of the harness's own"
_ADK_KEY = "the key of an archived ADK row"
_ADK_COPY = "ADK's archived copy of a conversation, which no release reads"
_ADK_EVENT = "a member of an archived ADK event, which no release reads"

# Why no reference is taken from each of these columns, by table. Each is still searched for ids.
UNREAD: Final[Mapping[str, Mapping[str, str]]] = {
    table: {column: reason for columns, reason in groups for column in columns.split()}
    for table, groups in {
        "conversations": (
            ("principal conversation_id lease_segment_id lease_owner stop_id", _KEY),
            ("composition", "the canvas, whose blocks name components"),
            ("canvas_writes", "the ids of the canvas changes the live lease wrote"),
            ("last_write_xid", "a transaction id"),
        ),
        "conversation_components": (("component_id", _KEY),),
        "conversation_write_tokens": (
            ("component_id", _KEY),
            ("token", "a component's write token"),
        ),
        "conversation_approvals": (
            ("record", "a user's answer to a plan, which names the plan by its revision"),
        ),
        "conversation_card_lineage": (
            ("component_id", _KEY),
            ("warnings", "the code, severity and message of each warning on the frame"),
        ),
        "turn_frame_lineage": (
            ("warnings", "the code, severity and message of each warning on the frame"),
        ),
        "runs": (("run_id", _KEY),),
        "run_keys": (("idempotency_key run_id", _KEY),),
        "run_plans": (("revision", _OWN),),
        "turn_cursors": (
            ("node status pause_kind", _OWN),
            ("interrupt_id owed_interrupt_id stop_taken_id written_by", _KEY),
        ),
        "turn_specs": (("digest", _OWN),),
        "turn_answers": (
            ("interrupt_id", _KEY),
            ("answer", "a copy of the answer the turn's agent_records row holds, which is read"),
            ("request", "the answer as the client sent it"),
        ),
        "agent_records": (("agent kind", _OWN),),
        "plan_rewrite_backup": (("rewrite_id table_name", _OWN),),
        "plan_rewrite_conversations": (
            ("rewrite_id targets", _OWN),
            ("written_xid", "a transaction id"),
        ),
        "plan_rewrite_maps": (("rewrite_id old_revision new_revision", _OWN),),
        "harness_schema_migrations": (
            ("version content_sha256", "the names and checksums of applied migration files"),
        ),
        # Migration 0005 renames ADK's tables where it finds them, so they can sit in another
        # schema. `events` has the columns of ADK's v0 and v1 layouts.
        f"{_ADK}sessions": (("app_name user_id id", _ADK_KEY), ("state", _ADK_COPY)),
        f"{_ADK}events": (
            ("id app_name user_id session_id invocation_id author branch", _ADK_KEY),
            ("event_data actions content", _ADK_COPY),
            (
                "long_running_tool_ids_json grounding_metadata custom_metadata usage_metadata "
                "citation_metadata error_code error_message input_transcription "
                "output_transcription",
                _ADK_EVENT,
            ),
        ),
        f"{_ADK}app_states": (("app_name", _ADK_KEY), ("state", _ADK_COPY)),
        f"{_ADK}user_states": (("app_name user_id", _ADK_KEY), ("state", _ADK_COPY)),
        f"{_ADK}adk_internal_metadata": (("key value", "ADK's schema version"),),
        f"{_ADK}adk_ledger_imports": (
            ("principal conversation_id", _ADK_KEY),
            ("source_digest imported_digest", _OWN),
        ),
    }.items()
}


# --- the references of a document -------------------------------------------------------


@dataclass(frozen=True)
class Reference:
    """One occurrence of an id, with the version stated beside it, whatever its form, and the
    documents that may be its identity."""

    spec_id: str
    version: str | None = None
    identities: tuple[Mapping[str, Any], ...] = ()


@dataclass
class Found:
    """What a document holds: its references, and its `spec_id` members that name no id, by whether
    they name a retired collection. `option_places` counts the answer options that offer no
    dataset, and the answers that pick one. Members of JSON held as a string are in `damaged_in_text`,
    since the database cannot count those. `component_digests` counts each digest a combined
    dataset's trace states for a component (`_component_digests`)."""

    references: list[Reference] = field(default_factory=list)
    collections: int = 0
    other_ids: int = 0
    option_places: int = 0
    damaged_in_text: int = 0
    component_digests: Counter[str] = field(default_factory=Counter)


def document_references(document: object) -> Found:
    """What `document`, a decoded JSON value, holds."""
    found = Found()
    _walk(document, found, in_text=False)
    return found


def _walk(value: object, found: Found, *, in_text: bool, version: str | None = None) -> None:
    """Add what `value` holds to `found`. `version` is the one the object around `value` states
    for the dataset `value` is."""
    if isinstance(value, str):
        _walk_text(value, found, version=version)
    elif isinstance(value, Mapping):
        _walk_object(value, found, in_text=in_text, version=version)
    elif isinstance(value, list):
        match value:
            case [str(spec_id), str(paired)] if _IS_ID.fullmatch(spec_id) and _IS_VERSION.fullmatch(
                paired
            ):
                found.references.append(Reference(spec_id, paired))
            case _:
                for member in value:
                    _walk(member, found, in_text=in_text)


def _walk_object(
    value: Mapping[str, Any], found: Found, *, in_text: bool, version: str | None
) -> None:
    versions = _versions(value, version)
    identities = _identities(value)
    found.component_digests.update(_component_digests(value))
    for key, member in value.items():
        for spec_id in _FIND_ID.findall(key):
            held = (member, *_identities(member)) if isinstance(member, Mapping) else ()
            found.references.append(Reference(spec_id, identities=held))
        names_dataset = _ID_KEY.fullmatch(key) is not None
        if isinstance(member, str) and names_dataset and not _FIND_ID.search(member):
            if in_text:
                found.damaged_in_text += bool(member)
            elif _IS_COLLECTION.fullmatch(member):
                found.collections += 1
            elif _IS_OPTION.fullmatch(member) and (
                "label" in value or value.get("kind") == "option"
            ):
                found.option_places += 1
            else:
                found.other_ids += bool(member)
        elif isinstance(member, str) and _IS_ID.fullmatch(member):
            own = identities if key == "spec_id" else ()
            found.references.append(Reference(member, versions.get(key), own))
        else:
            _walk(member, found, in_text=in_text, version=versions.get(key))


def _versions(value: Mapping[str, Any], around: str | None) -> dict[str, str | None]:
    """The version `value` states for the dataset each of its members names. The writers use five
    forms:

    - `<name>_spec_id` beside `<name>_content_version`, with or without the name;
    - a citation's `{"id" or "ref": <id>, "content_version"}`;
    - the definition of a version 1 manifest, `{"content_version", "definition": {"spec_id"}}`,
      and the operation of a computed frame, `{"content_version", "spec": {"spec_id"}}`;
    - the dataset of a version, `{"id": <version>, "dataset": {"id": <id>}}` or `"dataset": <id>`;
    - a list of the two (`_walk`).
    """
    versions: dict[str, str | None] = {}
    for key in value:
        if _ID_KEY.fullmatch(key):
            stated = value.get(f"{key.removesuffix('spec_id')}content_version")
            if isinstance(stated, str) and stated:
                versions[key] = stated
            elif key == "spec_id":
                versions[key] = around
    content_version = value.get("content_version")
    if isinstance(content_version, str):
        for key in ("definition", "spec", "id", "ref"):
            named = value.get(key)
            if isinstance(named, Mapping):
                named = named.get("spec_id")
            if isinstance(named, str) and _IS_ID.fullmatch(named):
                versions[key] = content_version
    own_id = value.get("id")
    if "dataset" in value and isinstance(own_id, str) and _IS_VERSION.fullmatch(own_id):
        versions["dataset"] = own_id
    elif around is not None and "spec_id" not in value:
        versions.setdefault("id", around)
    return versions


def _identities(value: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    """The documents that may be the identity of the dataset `value` describes: a source's
    `identity`, and a spec block's `definition.identity`."""
    definition = value.get("definition")
    candidates = (
        value.get("identity"),
        definition.get("identity") if isinstance(definition, Mapping) else None,
    )
    return tuple(one for one in candidates if isinstance(one, Mapping))


def _component_digests(value: Mapping[str, Any]) -> Iterator[str]:
    """The digest under `trace.components[].content_version` of `value`, a version 1 `get_data`
    manifest of a combined dataset: that of the frame the component's rows alone make. dfo-apis
    composes that frame in memory and stores nothing under the digest, so it names no version."""
    trace = value.get("trace")
    components = trace.get("components") if isinstance(trace, Mapping) else None
    for component in components if isinstance(components, list) else ():
        digest = component.get("content_version") if isinstance(component, Mapping) else None
        if isinstance(digest, str) and _IS_DIGEST.fullmatch(digest):
            yield digest


def _walk_text(value: str, found: Found, *, version: str | None = None) -> None:
    """Add the ids of a string. One that is a JSON document, or has a line that is, is read as
    that document, unless decoding loses an id the text holds."""
    for line in value.split("\n"):
        if line[:1] in ('"', "{", "[") and (held := _decoded(line)) is not None:
            inner = Found()
            _walk(held, inner, in_text=True)
            if len(inner.references) == len(_FIND_ID.findall(line)):
                found.references += inner.references
                found.damaged_in_text += inner.damaged_in_text
                found.component_digests += inner.component_digests
                continue
        for match in _FIND_ID.finditer(line):
            after = _VERSION_AFTER.match(line, match.end())
            found.references.append(Reference(match[1], after[1] if after else version))


def _decoded(text: str) -> object:
    try:
        return json.loads(text)
    except ValueError:
        return None


# --- the part ---------------------------------------------------------------------------


@dataclass
class _Part:
    """The part as written so far to `out`, and what its trailer and the summary state."""

    out: TextIO
    counts: dict[str, int] = field(default_factory=dict)
    lines: Counter[str] = field(default_factory=Counter)
    collections: Counter[str] = field(default_factory=Counter)
    other_ids: Counter[str] = field(default_factory=Counter)
    option_places: Counter[str] = field(default_factory=Counter)
    damaged_in_text: Counter[str] = field(default_factory=Counter)
    component_digests: dict[str, Counter[str]] = field(default_factory=dict)
    columns: dict[str, dict[str, Any]] = field(default_factory=dict)
    absent: dict[str, str] = field(default_factory=dict)
    ids: dict[str, set[str]] = field(default_factory=dict)
    versions: dict[str, set[str]] = field(default_factory=dict)
    occurrences: Counter[str] = field(default_factory=Counter)
    named: set[str] = field(default_factory=set)
    named_versions: set[str] = field(default_factory=set)
    defined: set[str] = field(default_factory=set)
    described: set[str] = field(default_factory=set)

    def write(self, line: Mapping[str, Any]) -> None:
        self.out.write(json.dumps(line, separators=(",", ":")) + "\n")

    def note(self, source: str, reference: Reference) -> None:
        spec_id, version = reference.spec_id, reference.version
        line: dict[str, Any] = {
            "key": secrets.token_hex(16),
            "source": source,
            "spec_id": spec_id,
        }
        if version is not None and _IS_VERSION.fullmatch(version):
            line["content_version"] = version
            self.named_versions |= {version, f"{spec_id}@{version}"}
        elif version:
            line["version_dropped"] = True
        documents = [one for one in reference.identities if "shape" in one]
        if documents:
            self.described.add(spec_id)
        if spec_id not in self.defined and (
            identity := next((one for one in documents if _hashes_to(one, spec_id)), None)
        ):
            line["definition"] = identity
            self.defined.add(spec_id)
        self.write(line)
        self.lines[source] += 1
        self.named.add(spec_id)

    def trailer(self, read_at: tuple[datetime, datetime]) -> dict[str, Any]:
        unnamed = sorted(set().union(*self.versions.values()) - self.named_versions)
        return {
            "counts": self.counts,
            "collections": dict(self.collections),
            "other_ids": dict(self.other_ids),
            "absent": self.absent,
            "schemas": sorted({column.partition(".")[0] for column in self.columns}),
            "columns": self.columns,
            "text_ids": {
                column: {
                    "found": len(ids),
                    "occurrences": self.occurrences[column],
                    "unextracted": sorted(ids - self.named),
                }
                for column, ids in self.ids.items()
            },
            "unextracted_versions": unnamed,
            "version_columns": {
                entry: sorted(column for column, held in self.versions.items() if entry in held)
                for entry in unnamed
            },
            "definitions_withheld": sorted(self.described - self.defined),
            "read_at": {"ai": [moment.isoformat() for moment in read_at]},
        }


def _hashes_to(identity: Mapping[str, Any], spec_id: str) -> bool:
    """Whether `identity` is the version 1 identity document of `spec_id`. A document that is,
    holds nothing but what the id was issued for."""
    try:
        return spec_id_for(canonicalize(dict(identity))) == spec_id
    except ValueError:  # an identity with no canonical form names no id
        return False


# --- the database -----------------------------------------------------------------------

_HOME_SQL: Final = (
    "SELECT n.nspname::text FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n "
    "ON n.oid = c.relnamespace WHERE c.oid = to_regclass('conversations')"
)
_COLUMNS_SQL: Final = (
    "SELECT n.nspname::text AS schema_name, c.relname::text AS table_name, "
    "a.attname::text AS column_name, format_type(a.atttypid, NULL) AS type_name, "
    "has_schema_privilege(n.oid, 'USAGE') AND has_column_privilege(c.oid, a.attnum, 'SELECT') "
    "AS granted FROM pg_catalog.pg_attribute a "
    "JOIN pg_catalog.pg_class c ON c.oid = a.attrelid "
    "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
    "WHERE n.nspname <> 'information_schema' AND n.nspname !~ '^pg_' "
    "AND c.relkind IN ('r', 'p', 'f', 'm', 'v') "
    "AND a.attnum > 0 AND NOT a.attisdropped ORDER BY n.nspname, c.relname, a.attnum"
)
"""Every column outside the system schemas. `information_schema` would leave out those the role
cannot read."""


def _quoted(*names: str) -> str:
    return ".".join('"' + name.replace('"', '""') + '"' for name in names)


def _found_sql(column: str) -> str:
    return f"regexp_matches({_quoted(column)}::text, '{ID_IN_TEXT}', 'g') AS m"


def _count_sql(column: str) -> str:
    """The references of a JSON column by its text: every id, and every `spec_id` member with a
    string value that holds none. A quote inside a string is printed escaped, so a member of
    JSON held as a string does not match."""
    return (
        f"(SELECT count(*) FROM {_found_sql(column)}) + "
        f"(SELECT count(*) FROM regexp_matches({_quoted(column)}::text, "
        """'"[a-z_]*spec_id"\\s*:\\s*"((?:[^"\\\\]|\\\\.)+)"', 'g') AS o """
        f"WHERE o[1] !~ '{ID_IN_TEXT}')"
    )


async def _account(conn: Any, part: _Part) -> tuple[str, dict[tuple[str, str], list[str]]]:
    """Record the treatment of each column and the absent sources in `part`, and return the
    harness's schema and the columns to search, by schema and table.

    Raises:
        ExportRefusedError: The harness's tables are not there, or the database has a table of
            another schema that is no archived ADK table, a column that is neither read nor
            declared and whose type can hold an id, or one the role cannot read.
    """
    home = await conn.fetchval(_HOME_SQL)
    if home is None:
        raise ExportRefusedError("no table named conversations resolves on search_path")
    readers: dict[tuple[str, str], list[str]] = {}
    for source in SOURCES:
        for column in source.columns:
            readers.setdefault((source.table, column), []).append(source.name)
    searched: dict[tuple[str, str], list[str]] = {}
    foreign: set[str] = set()
    undeclared: list[str] = []
    ungranted: list[str] = []
    missing = set(readers)
    tables: set[str] = set()
    for schema, table, column, type_name, granted in await conn.fetch(_COLUMNS_SQL):
        name = f"{schema}.{table}.{column}"
        if schema != home and not (table.startswith(_ADK) and table in UNREAD):
            foreign.add(f"{schema}.{table}")
            continue
        if schema == home:
            tables.add(table)
        if schema == home and (table, column) in readers:
            missing.discard((table, column))
            part.columns[name] = {"treatment": "read", "sources": readers[table, column]}
        elif (reason := UNREAD.get(table, {}).get(column)) is not None:
            part.columns[name] = {"treatment": "unread", "reason": reason}
        elif type_name.removesuffix("[]") in _IDLESS_TYPES:
            part.columns[name] = {"treatment": "type", "reason": type_name}
            continue
        else:
            undeclared.append(name)
            continue
        if not granted:
            ungranted.append(name)
        searched.setdefault((schema, table), []).append(column)
    for source in SOURCES:
        if source.absent is not None and source.table not in tables:
            part.absent[source.name] = source.absent
            part.counts[source.name] = 0
            missing -= {(source.table, column) for column in source.columns}
    for problem, names in (
        ("tables outside the declared schemas", sorted(foreign)),
        ("columns no source reads and no reason excuses", undeclared),
        ("columns the role has no grant on", ungranted),
        ("columns of a source that the database lacks", sorted(".".join(n) for n in missing)),
    ):
        if names:
            raise ExportRefusedError(f"{problem}: {names}")
    return home, searched


async def _collect_source(conn: Any, part: _Part, home: str, source: Source) -> None:
    """Write the references of `source`, and count them by the database's own reading.

    Raises:
        ExportRefusedError: A column's count differs from the references read from it.
    """
    table = _quoted(home, source.table)
    wanted = ", ".join(f"{_quoted(column)}::text" for column in source.columns)
    read: Counter[str] = Counter()
    async for row in conn.cursor(f"SELECT {wanted} FROM {table}", prefetch=_DOCUMENT_ROWS):
        values = dict(zip(source.columns, row, strict=True))
        for column, found in _row_references(source, values):
            for reference in found.references:
                part.note(source.name, reference)
            part.collections[source.name] += found.collections
            part.other_ids[source.name] += found.other_ids
            part.option_places[source.name] += found.option_places
            read[column] += (
                len(found.references) + found.collections + found.other_ids + found.option_places
            )
            name = f"{home}.{source.table}.{column}"
            part.damaged_in_text[name] += found.damaged_in_text
            part.component_digests.setdefault(name, Counter()).update(found.component_digests)
    counted: Counter[str] = Counter()
    ids = [column for column, _ in source.pairs]
    counts = ", ".join(
        [
            *(f"({_quoted(column)} IS NOT NULL)::int" for column in ids),
            *(_count_sql(column) for column in source.documents),
        ]
    )
    async for row in conn.cursor(f"SELECT {counts} FROM {table}", prefetch=_SEARCH_ROWS):
        for column, count in zip((*ids, *source.documents), row, strict=True):
            counted[column] += count
    part.counts[source.name] = counted.total() - part.option_places[source.name]
    if differing := {
        column: {"counted": counted[column], "read": read[column]}
        for column in (*ids, *source.documents)
        if counted[column] != read[column]
    }:
        raise ExportRefusedError(f"references of {source.table} differ: {differing}")


def _row_references(
    source: Source, values: Mapping[str, str | None]
) -> Iterator[tuple[str, Found]]:
    """What each id column and each document of a row holds."""
    for column, version_column in source.pairs:
        if (spec_id := values[column]) is not None:
            found = Found()
            if _IS_ID.fullmatch(spec_id):
                version = values[version_column] if version_column else None
                found.references.append(Reference(spec_id, version))
            elif _IS_COLLECTION.fullmatch(spec_id):
                found.collections = 1
            else:
                found.other_ids = 1
            yield column, found
    for column in source.documents:
        if (document := values[column]) is not None:
            yield column, document_references(json.loads(document))


async def _search(conn: Any, part: _Part, table: tuple[str, str], columns: Sequence[str]) -> None:
    """Record the ids and versions in the text of `columns`. The database returns no other text.
    As many occurrences of a version as the extraction read as a component's digest are left out,
    so the same version under any other key is recorded."""
    names = [".".join((*table, column)) for column in columns]
    for name in names:
        part.ids[name] = set()
    stated: dict[str, Counter[str]] = {name: Counter() for name in names}
    wanted = ", ".join(
        f"ARRAY(SELECT m[1] FROM {_found_sql(column)}), ARRAY(SELECT concat_ws('@', v[1], v[2]) "
        f"FROM regexp_matches(regexp_replace({_quoted(column)}::text, '{_FRAME_DIGEST}', '', 'g'), "
        f"'{VERSION_IN_TEXT}', 'g') AS v)"
        for column in columns
    )
    async for row in conn.cursor(f"SELECT {wanted} FROM {_quoted(*table)}", prefetch=_SEARCH_ROWS):
        for name, ids, versions in zip(names, row[::2], row[1::2], strict=True):
            part.ids[name].update(ids)
            part.occurrences[name] += len(ids)
            stated[name].update(versions)
    for name, versions in stated.items():
        part.versions[name] = set(versions - part.component_digests.get(name, Counter()))


async def collect(engine: AsyncEngine, out: TextIO, *, release: str) -> dict[str, Any]:
    """Write the part to `out` and return a summary of it.

    Raises:
        ExportRefusedError: A check failed. The part has no trailer then.
    """
    part = _Part(out)
    started = datetime.now(UTC)
    part.write(
        {
            "part_version": PART_VERSION,
            "store": "ai",
            "release": release,
            "started_at": started.isoformat(),
        }
    )
    async with (
        engine.connect() as sa_conn,
        driver_connection(sa_conn) as conn,
        conn.transaction(isolation="repeatable_read", readonly=True),
    ):
        # Bytes cast to text keep their printable characters, so the search finds their ids.
        await conn.execute("SET LOCAL bytea_output = 'escape'")
        # A row policy would hide rows from every statement alike. This makes the read fail.
        await conn.execute("SET LOCAL row_security = off")
        home, searched = await _account(conn, part)
        for source in SOURCES:
            if source.name not in part.absent:
                await _collect_source(conn, part, home, source)
        for table, columns in searched.items():
            await _search(conn, part, table, columns)
    # `Counter` keeps a zero, and the format leaves out a source with none.
    part.collections, part.other_ids = +part.collections, +part.other_ids
    trailer = part.trailer((started, datetime.now(UTC)))
    part.write(trailer)
    return {
        "counts": trailer["counts"],
        "collections": trailer["collections"],
        "other_ids": trailer["other_ids"],
        "option_places": dict(+part.option_places),
        "absent": trailer["absent"],
        "ids": len(part.named),
        "defined": len(part.defined),
        "unextracted": {
            column: len(ids["unextracted"])
            for column, ids in trailer["text_ids"].items()
            if ids["unextracted"]
        },
        "damaged_in_text": dict(+part.damaged_in_text),
        "component_digests": {
            column: digests.total() for column, digests in part.component_digests.items() if digests
        },
        "unextracted_versions": {
            column: len(unnamed)
            for column, versions in part.versions.items()
            if (unnamed := versions - part.named_versions)
        },
        "definitions_withheld": len(trailer["definitions_withheld"]),
    }


# --- the command ------------------------------------------------------------------------


class _Blob(Protocol):
    def upload_from_filename(
        self, filename: str, *, content_type: str, if_generation_match: int
    ) -> object: ...


def _object(uri: str) -> _Blob:
    bucket, _, name = uri.removeprefix("gs://").partition("/")
    if not bucket or not name:
        raise ExportRefusedError("--out names no object: give gs://BUCKET/NAME")
    return storage.Client().bucket(bucket).blob(name)


def _store(scratch: Path, target: _Blob | Path) -> None:
    """Copy the finished part to `target`, which must be new.

    Raises:
        ExportRefusedError: `target` exists.
    """
    try:
        if not isinstance(target, Path):
            target.upload_from_filename(
                str(scratch), content_type=_CONTENT_TYPE, if_generation_match=0
            )
            return
        with scratch.open("rb") as part, target.open("xb") as file:
            try:
                shutil.copyfileobj(part, file)
            except BaseException:
                target.unlink()
                raise
    except (FileExistsError, PreconditionFailed):
        raise ExportRefusedError("--out exists; name a new file or object") from None


async def run(
    engine: AsyncEngine,
    *,
    release: str,
    out: str,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    """Write the part to `out` and print one JSON line: the summary, or the failure on `stderr`.
    The part is finished in a scratch file first, so a failed run leaves nothing at `out`.
    Returns the exit status."""
    try:
        target = _object(out) if out.startswith("gs://") else Path(out)
        if isinstance(target, Path) and target.exists():
            raise ExportRefusedError("--out exists; name a new file or object")
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory) / "part"
            with scratch.open("x", encoding="utf-8") as lines:
                summary = await collect(engine, lines, release=release)
            with scratch.open("rb") as part:
                digest = hashlib.file_digest(part, "sha256").hexdigest()
            await asyncio.to_thread(_store, scratch, target)
    except Exception as exc:
        failure: dict[str, Any] = {
            "event": f"{_JOB}_failed",
            "severity": "ERROR",
            "error_type": type(exc).__name__,
        }
        if isinstance(exc, ExportRefusedError):
            failure["error"] = str(exc)
        else:
            # The message of any other error can quote a stored value or the database's address.
            failure |= {"sqlstate": None, **failure_names(exc)}
            failure["traceback"] = describe_failure(exc)
        print(json.dumps(failure), file=stderr)
        return 1
    print(json.dumps({"event": _JOB, "release": release, **summary, "sha256": digest}), file=stdout)
    return 0


def _release(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("name the release")
    return value


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=f"python -m harness.{_JOB}",
        description="Write the dataset references the harness's database stores as the ai part "
        "of dfo-apis' identity snapshot, JSON Lines with no personal data.",
    )
    parser.add_argument(
        "--release",
        required=True,
        type=_release,
        help="the release of the cutover taxonomy packaged with dfo-apis",
    )
    parser.add_argument("--out", required=True, help="a new local file, or a new gs:// object")
    return parser.parse_args(argv)


@job(_JOB)
def main(argv: Sequence[str] | None = None) -> int:
    """Run the export and print its summary. Returns the exit status."""
    arguments = _arguments(argv)

    async def work(engine: AsyncEngine) -> int:
        return await run(engine, release=arguments.release, out=arguments.out)

    return run_job(_JOB, work)


if __name__ == "__main__":
    sys.exit(main())
