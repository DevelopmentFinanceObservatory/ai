"""`harness.identity_references_export`: the references in the documents the harness's writers
store, the part a migrated database gives, and each refusal."""

from __future__ import annotations

import io
import json
import re
from collections import Counter
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Final

import pytest
from data_mcp.frames.stat_var_list import without_long_stat_var_list
from google.api_core.exceptions import PreconditionFailed
from harness import identity_references_export as export
from harness.cards.frames.provenance import ProvenanceInput, lineage_json
from harness.db.migrate import apply_pending
from harness.pipeline.execution.ledger import ManifestEntry, Seal, Start
from harness.pipeline.surface.context import current_conversation_key
from harness.turn import transcript
from harness.turn.ledger import StudioRunLedger
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from .support.db.adk_tables import ADK_V1_DDL, execute, migrate_through_0004
from .support.db.plan_rewrite import PRINCIPAL, seed
from .support.studio.store_clock import StoreClock

type _Json = dict[str, Any]
type _Pair = tuple[str, str | None]

_FIXTURES: Final = Path(__file__).parent / "fixtures"
_BLOCK: Final[_Json] = json.loads(
    (_FIXTURES / "agents/dac2a_inclusive_spec_block.json").read_text()
)
# What dfo-apis answered to the version 1 mint of a dataset combining two tables.
_COMBINED: Final[_Json] = json.loads(
    (
        Path(__file__).parents[2]
        / "data-mcp/tests/fixtures/get_data/mint_composite_kenya_education.json"
    ).read_text()
)
_DEFINED: Final[str] = _BLOCK["spec_id"]
_IDENTITY: Final[_Json] = _BLOCK["definition"]["identity"]


def _spec(n: int) -> str:
    return f"spec_{n:032x}"


def _cv(n: int) -> str:
    return f"cv_{n:032x}"


_OPS: Final = "ops_" + "a" * 32
_OCV: Final = "ocv_" + "b" * 32
_SECRETS: Final = ("user-1", "conv-secret", "tok-secret", "What did Kenya receive?")


# --- the references of a document -------------------------------------------------------


@pytest.mark.parametrize(
    ("document", "pairs"),
    [
        pytest.param(
            [
                {
                    "spec_id": _spec(1),
                    "content_version": _cv(1),
                    "requested_spec_id": _spec(2),
                    "requested_content_version": _cv(2),
                    "manifest": {
                        "content_version": _cv(3),
                        "definition": {"spec_id": _spec(3)},
                    },
                }
            ],
            [(_spec(1), _cv(1)), (_spec(2), _cv(2)), (_spec(3), _cv(3))],
            id="lineage-member",
        ),
        pytest.param(
            {"version": {"id": _cv(1), "dataset": {"id": _spec(1), "href": f"/d/{_spec(1)}"}}},
            [(_spec(1), _cv(1)), (_spec(1), None)],
            id="version-result",
        ),
        pytest.param(
            {"id": _cv(1), "dataset": _spec(1)}, [(_spec(1), _cv(1))], id="version-of-an-id"
        ),
        pytest.param(
            {"spec": {"spec_id": _OPS}, "content_version": _OCV},
            [(_OPS, _OCV)],
            id="computed-frame",
        ),
        pytest.param(
            {"id": _spec(1), "content_version": _cv(1), "text": "OECD"},
            [(_spec(1), _cv(1))],
            id="citation",
        ),
        pytest.param([[_spec(1), _cv(1)]], [(_spec(1), _cv(1))], id="pair-list"),
        pytest.param(
            {"specs": {_spec(1): {}}, "usage": {"fetched_specs": [_spec(2), _spec(3)]}},
            [(_spec(1), None), (_spec(2), None), (_spec(3), None)],
            id="keys-and-items",
        ),
        pytest.param(
            {"slot": f"source_{_spec(1)}", "choice_id": f"{_spec(2)}:prices"},
            [(_spec(1), None), (_spec(2), None)],
            id="longer-strings",
        ),
        pytest.param(
            {"plan": json.dumps({"source": {"spec_id": _spec(1), "content_version": _cv(1)}})},
            [(_spec(1), _cv(1))],
            id="json-in-a-string",
        ),
        pytest.param(
            {"text": f"See `{_spec(1)}` at `{_cv(1)}`, and /datasets/{_spec(2)}/versions/{_cv(2)}"},
            [(_spec(1), _cv(1)), (_spec(2), _cv(2))],
            id="sentence",
        ),
        *(
            pytest.param([f"{_spec(1)}{between}{_cv(1)}"], [(_spec(1), _cv(1))], id=between)
            for between in ("@", ":", ",", "|", "?v=", "&version=", "?content_version=")
        ),
        pytest.param({"spec_id": "spec_" + "a" * 33}, [], id="longer-hex-is-no-id"),
    ],
)
def test_each_form_a_writer_stores_gives_its_ids_and_versions(
    document: Any, pairs: list[_Pair]
) -> None:
    found = export.document_references(document)

    assert Counter((r.spec_id, r.version) for r in found.references) == Counter(pairs)


def test_a_dataset_member_naming_no_id_is_counted_by_what_it_names() -> None:
    found = export.document_references(
        [
            {"spec_id": "col_01HZZ"},
            {"source_spec_id": "spec_1"},
            {"spec_id": ""},
            {"spec_id": None},
            {"spec_id": "o2", "label": "Net disbursements"},
            {"kind": "option", "spec_id": "o2"},
            {"spec_id": "o2"},
            json.dumps({"spec_id": "spec_1"}),
        ]
    )

    assert (found.collections, found.other_ids, found.damaged_in_text) == (1, 2, 1)
    assert found.option_places == 2


def test_every_id_of_the_recorded_documents_is_a_reference() -> None:
    """The recorded plans, frames, results and turns hold the shapes the writers store. Their
    text gives the ids a second time."""
    read = 0
    for path in sorted(_FIXTURES.rglob("*.json")):
        document = json.loads(path.read_text())
        found = Counter(r.spec_id for r in export.document_references(document).references)
        assert found == Counter(re.findall(export.ID_IN_TEXT, json.dumps(document))), path.name
        read += found.total()
    assert read > 1000


# --- the part of a database -------------------------------------------------------------


async def _insert(engine: AsyncEngine, table: str, **values: Any) -> int | None:
    """Insert one row, a dict or list as the JSON its writer stores."""
    names = ", ".join(values)
    marks = ", ".join(
        f"CAST(:{name} AS json)" if isinstance(value, dict | list) else f":{name}"
        for name, value in values.items()
    )
    bound = {k: json.dumps(v) if isinstance(v, dict | list) else v for k, v in values.items()}
    async with engine.begin() as conn:
        row = await conn.execute(
            text(f"INSERT INTO {table} ({names}) VALUES ({marks}) RETURNING *"), bound
        )
        return row.mappings().one().get("id")


def _computed(n: int) -> _Json:
    """A computed frame's result, with the digest of its bytes."""
    return {"spec_id": _OPS, "content_version": _OCV, "frame_content_version": _cv(n)}


async def _seeded(engine: AsyncEngine) -> None:
    """A conversation whose run, plan, turn and records the stores wrote (`seed`), and a row of
    each other form."""
    clock = await StoreClock.start(engine)
    seeded = await seed(engine, clock, "conv-secret", user_text="What did Kenya receive?")
    pk = seeded.pk
    member = {
        "spec_id": _spec(1),
        "content_version": _cv(1),
        "manifest": {"content_version": _cv(2), "definition": {"spec_id": _spec(2)}},
        "requested_spec_id": _spec(3),
    }
    await _insert(
        engine,
        "conversation_card_lineage",
        conversation=pk,
        component_id="card_1",
        spec_id=_spec(1),
        content_version=_cv(1),
        requested_spec_id=_spec(3),
        requested_content_version="cv_damaged",
        members=[member],
        # A pair whose id one line names and whose version another does.
        warnings=[{"code": "x", "message": f"frames {_spec(1)}/{_cv(1)} {_spec(1)}/{_cv(4)}"}],
    )
    await _insert(
        engine,
        "conversation_components",
        conversation=pk,
        component_id="cmp_1",
        entry={
            "fetched_with": {"spec_id": _spec(4), "content_version": _cv(4)},
            # Forms no writer uses, whose version the walk does not pair.
            "seen": {f"{_spec(4)}?v={_cv(8)}": True},
            "other": {"dataset_id": _spec(4), "content_version": _cv(9)},
            # A computed frame's digest is no version of a dataset, except under another key.
            "computed": [_computed(20), json.dumps(_computed(21)), _computed(22)],
            "stored_frame_content_version": _cv(22),
            # The document of another dataset.
            "source": {"spec_id": _spec(4), "identity": {**_IDENTITY, "extra": 1}},
        },
    )
    await _insert(
        engine, "conversation_write_tokens", conversation=pk, component_id="c", token="tok-secret"
    )
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE runs SET retrievals = CAST(:r AS jsonb)"),
            {"r": json.dumps([{"spec_id": _spec(5), "content_version": _cv(5)}])},
        )
        await conn.execute(
            text(
                "UPDATE conversations SET turn_state = turn_state || CAST(:s AS jsonb) "
                "WHERE id = :pk"
            ),
            {"pk": pk, "s": json.dumps({"aliases": {_spec(6): _spec(7)}})},
        )
        await conn.execute(
            text(
                "UPDATE conversation_turns SET record = record || CAST(:r AS jsonb) "
                "WHERE conversation = :pk"
            ),
            {"pk": pk, "r": json.dumps({"specs": {_DEFINED: _BLOCK}})},
        )
        await conn.execute(
            text(
                "UPDATE turn_cursors SET status = 'paused', pause_kind = 'ask', "
                "interrupt_id = 'int_2', pause_payload = CAST(:p AS json) WHERE conversation = :pk"
            ),
            {"pk": pk, "p": json.dumps({"options": [{"kind": "option", "spec_id": _spec(9)}]})},
        )
    turn = await _insert(
        engine,
        "turn_cursors",
        conversation=pk,
        turn_index=1,
        node="ask",
        node_input={"slot": f"source_{_spec(8)}"},
        status="failed",
        inputs={"reference": {"spec_id": _spec(10), "content_version": _cv(10)}},
        state={"orchestrator:frames": {"f1": {"ref": {"spec_id": _OPS, "content_version": _OCV}}}},
        error={"message": f"the frame {_spec(11)}, {_cv(11)} cannot be read"},
    )
    await _insert(
        engine, "turn_specs", turn=turn, spec_id=_DEFINED, seq=0, block=_BLOCK, digest="d"
    )
    await _insert(
        engine,
        "turn_frame_lineage",
        turn=turn,
        spec_id=_spec(1),
        content_version=_cv(1),
        members=[member],
    )
    value = {"kind": "option", "spec_id": _spec(12)}
    await _insert(
        engine,
        "turn_answers",
        turn=turn,
        interrupt_id="int_2",
        round=1,
        answer=value,
        request={"spec_id": _spec(14)},
    )
    record = transcript.answer(interrupt_id="int_2", round=1, value=value)
    await _insert(
        engine,
        "agent_records",
        turn=turn,
        seq=0,
        agent=record.agent,
        kind=record.kind,
        body=record.body,
    )
    # A question's options, one a dataset and one its place alone.
    options = [{"spec_id": _spec(15), "label": "Aid"}, {"spec_id": "o2", "label": "Loans"}]
    await _insert(
        engine,
        "agent_records",
        turn=turn,
        seq=1,
        agent=record.agent,
        kind=record.kind,
        body={"questions": [{"candidates": options}]},
    )
    # The before-image of a card's lineage a conversion deleted.
    await _insert(
        engine,
        "plan_rewrite_backup",
        rewrite_id="r",
        conversation=pk,
        table_name="conversation_card_lineage",
        row={
            "component_id": "card_0",
            "spec_id": _spec(13),
            "content_version": _cv(13),
            "requested_spec_id": None,
            "members": [{"spec_id": _spec(13), "content_version": _cv(13), "manifest": {}}],
        },
    )


async def _run(engine: AsyncEngine, out: Path | str) -> tuple[int, _Json, str]:
    """The exit status, the line printed, and everything printed."""
    stdout, stderr = io.StringIO(), io.StringIO()
    status = await export.run(engine, release="r1", out=str(out), stdout=stdout, stderr=stderr)
    printed = stdout.getvalue() + stderr.getvalue()
    assert (stdout if status else stderr).getvalue() == ""
    return status, json.loads(printed), printed


def _pairs(lines: Iterable[_Json], source: str) -> Counter[_Pair]:
    return Counter(
        (line["spec_id"], line.get("content_version")) for line in lines if line["source"] == source
    )


async def test_the_part_of_a_database_the_stores_wrote(
    pg_engine: AsyncEngine, tmp_path: Path
) -> None:
    await _seeded(pg_engine)
    out = tmp_path / "ai.jsonl"

    status, summary, printed = await _run(pg_engine, out)

    assert status == 0, summary
    header, *lines, trailer = [json.loads(line) for line in out.read_text().splitlines()]
    assert {k: header[k] for k in ("part_version", "store", "release")} == {
        "part_version": 1,
        "store": "ai",
        "release": "r1",
    }
    # Every source has a row, and as many lines as the database counted.
    assert set(trailer["counts"]) == {source.name for source in export.SOURCES}
    assert all(trailer["counts"].values())
    assert Counter(trailer["counts"]) == Counter(line["source"] for line in lines) + Counter(
        trailer["other_ids"]
    )
    assert summary["option_places"] == {"agent_records.body": 1}
    member = Counter({(_spec(1), _cv(1)): 1, (_spec(2), _cv(2)): 1, (_spec(3), None): 1})
    frame = Counter({(_spec(1), _cv(1)): 1})
    for source, pairs in {
        "conversation_card_lineage": member + frame + Counter({(_spec(3), None): 1}),
        "turn_frame_lineage": member + frame,
        "conversation_components.entry": Counter(
            {(_spec(4), _cv(4)): 1, (_spec(4), None): 3, (_OPS, _OCV): 3}
        ),
        "plan_rewrite_backup.row": Counter({(_spec(13), _cv(13)): 2}),
        "runs.retrievals": Counter({(_spec(5), _cv(5)): 1}),
        "turn_cursors.pause_payload": Counter({(_spec(9), None): 1}),
        "turn_cursors.error": Counter({(_spec(11), _cv(11)): 1}),
    }.items():
        assert _pairs(lines, source) == pairs, source
    for source, pair in {
        "conversations.turn_state": (_spec(6), None),
        "turn_cursors.node_input": (_spec(8), None),
        "turn_cursors.inputs": (_spec(10), _cv(10)),
        "turn_cursors.state": (_OPS, _OCV),
        "agent_records.body": (_spec(12), None),
        "turn_specs": (_DEFINED, None),
        "conversation_turns.record": (_DEFINED, None),
    }.items():
        assert pair in _pairs(lines, source), source
    assert [line["spec_id"] for line in lines if line.get("version_dropped")] == [_spec(3)]
    # The identity goes on one line, and only of an id it hashes to.
    defined = [
        line["definition"] for line in lines if line["spec_id"] == _DEFINED if "definition" in line
    ]
    assert defined == [_IDENTITY]
    # A column no source reads is searched: an id some line names is accounted for, one that no
    # line names is listed.
    unextracted = {
        column.split(".", 1)[1]: ids["unextracted"]
        for column, ids in trailer["text_ids"].items()
        if ids["unextracted"]
    }
    assert unextracted == {"turn_answers.request": [_spec(14)]}
    assert summary["unextracted"].keys() == {
        c for c, ids in trailer["text_ids"].items() if ids["unextracted"]
    }
    assert trailer["unextracted_versions"] == [
        _cv(9),
        _cv(22),
        f"{_spec(1)}@{_cv(4)}",
        f"{_spec(4)}@{_cv(8)}",
    ]
    assert {
        entry: [column.split(".", 1)[1] for column in columns]
        for entry, columns in trailer["version_columns"].items()
    } == {
        _cv(9): ["conversation_components.entry"],
        _cv(22): ["conversation_components.entry"],
        f"{_spec(1)}@{_cv(4)}": ["conversation_card_lineage.warnings"],
        f"{_spec(4)}@{_cv(8)}": ["conversation_components.entry"],
    }
    assert trailer["definitions_withheld"] == [_spec(4)]
    assert trailer["absent"] == {}
    for secret in _SECRETS:
        assert secret not in out.read_text() + printed


async def test_a_combined_datasets_component_digests_are_left_out_and_any_other_key_is_listed(
    pg_engine: AsyncEngine, tmp_path: Path
) -> None:
    """The run ledger and the card lineage hold a `get_data` result whole, its trace included."""
    seeded = await seed(
        pg_engine, await StoreClock.start(pg_engine), "conv-combined", user_text="Aid?"
    )
    digests = [component["content_version"] for component in _COMBINED["trace"]["components"]]
    spec_id, version = _COMBINED["definition"]["spec_id"], _COMBINED["content_version"]
    assert len({version, *digests}) == 3
    result = without_long_stat_var_list(_COMBINED)
    await seeded.store.load(PRINCIPAL, seeded.conversation_id)
    seeded.store.claim_segment(PRINCIPAL, seeded.conversation_id)
    await seeded.store.save(PRINCIPAL, seeded.conversation_id)
    token = current_conversation_key.set((PRINCIPAL, seeded.conversation_id))
    try:
        ledger = StudioRunLedger(seeded.store)
        run = await ledger.record(seeded.run_id, Start())
        approved = run.authorisation.source_policy.sources[0]
        await ledger.record(
            seeded.run_id,
            Seal((ManifestEntry(spec_id=approved, content_version=version),), retrievals=(result,)),
        )
    finally:
        current_conversation_key.reset(token)

    async def store_lineage(card: str, manifest: _Json) -> None:
        members = lineage_json((ProvenanceInput(spec_id, version, manifest),))
        await _insert(
            pg_engine,
            "conversation_card_lineage",
            conversation=seeded.pk,
            component_id=card,
            spec_id=spec_id,
            content_version=version,
            members=members,
        )
        # The before-image a conversion keeps holds the row as a member.
        await _insert(
            pg_engine,
            "plan_rewrite_backup",
            rewrite_id="r",
            conversation=seeded.pk,
            table_name="conversation_card_lineage",
            row={"component_id": card, "members": members},
        )

    async def exported(name: str) -> tuple[_Json, _Json]:
        status, summary, _ = await _run(pg_engine, tmp_path / name)
        assert status == 0, summary
        return summary, json.loads((tmp_path / name).read_text().splitlines()[-1])

    await store_lineage("card_1", result)
    summary, trailer = await exported("stored.jsonl")
    assert trailer["unextracted_versions"] == []
    assert {c.split(".", 1)[1]: n for c, n in summary["component_digests"].items()} == {
        "conversation_card_lineage.members": 2,
        "plan_rewrite_backup.row": 2,
        "runs.retrievals": 2,
    }

    # A version under another key of a component, one beside the components, the digest itself
    # under another key, and a longer value at the known key.
    first, second = result["trace"]["components"]
    trace = {
        **result["trace"],
        "components": [
            {**first, "base_version": _cv(5)},
            {**second, "content_version": f"was {_cv(7)}"},
        ],
        "content_version": _cv(6),
        "read_version": digests[0],
    }
    await store_lineage("card_2", {**result, "trace": trace})
    _, trailer = await exported("strays.jsonl")
    assert trailer["unextracted_versions"] == sorted([_cv(5), _cv(6), _cv(7), digests[0]])


async def test_a_database_without_the_backup_table_gives_an_absent_source(
    pg_engine: AsyncEngine, tmp_path: Path
) -> None:
    await execute(pg_engine, "DROP TABLE plan_rewrite_backup")
    out = tmp_path / "ai.jsonl"

    status, summary, _ = await _run(pg_engine, out)

    assert status == 0, summary
    trailer = json.loads(out.read_text().splitlines()[-1])
    assert trailer["absent"].keys() == {"plan_rewrite_backup.row"}
    assert trailer["counts"]["plan_rewrite_backup.row"] == 0


async def test_archived_adk_tables_are_searched_in_whichever_schema_holds_them(
    pg_empty_engine: AsyncEngine, tmp_path: Path
) -> None:
    await migrate_through_0004(pg_empty_engine, tmp_path)
    await execute(pg_empty_engine, *ADK_V1_DDL)
    await apply_pending(pg_empty_engine)
    async with _other_schema(pg_empty_engine) as other:
        await execute(
            pg_empty_engine,
            f"ALTER TABLE adk_archive_app_states SET SCHEMA {other}",
            f"INSERT INTO {other}.adk_archive_app_states "
            f"VALUES ('app', '{{\"spec_id\": \"{_spec(1)}\"}}', now())",
        )
        out = tmp_path / "ai.jsonl"

        status, summary, _ = await _run(pg_empty_engine, out)

        assert status == 0, summary
        assert summary["unextracted"] == {f"{other}.adk_archive_app_states.state": 1}
        assert other in json.loads(out.read_text().splitlines()[-1])["schemas"]


@asynccontextmanager
async def _other_schema(engine: AsyncEngine) -> AsyncIterator[str]:
    """A second schema of the database, dropped after the test."""
    async with engine.connect() as conn:
        name = f"{(await conn.execute(text('SELECT current_schema()'))).scalar_one()}_other"
    await execute(engine, f"CREATE SCHEMA {name}")
    try:
        yield name
    finally:
        await execute(engine, f"DROP SCHEMA {name} CASCADE")


# --- refusals ---------------------------------------------------------------------------


async def _refusal(engine: AsyncEngine, tmp_path: Path) -> str:
    """What a run that refuses prints. It leaves no file."""
    out = tmp_path / "ai.jsonl"
    status, line, printed = await _run(engine, out)
    assert status == 1
    assert not out.exists()
    assert line["error_type"] == export.ExportRefusedError.__name__
    for secret in _SECRETS:
        assert secret not in printed
    return line["error"]


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ("ALTER TABLE runs ADD COLUMN note text", "runs.note"),
        ("CREATE TABLE extra (id bigint, label varchar(9))", "extra.label"),
        ("CREATE VIEW seen AS SELECT principal AS who FROM conversations", "seen.who"),
        ("ALTER TABLE run_plans RENAME COLUMN plan TO revision_plan", "run_plans.revision_plan"),
        ("ALTER TABLE turn_cursors DROP COLUMN inputs", "turn_cursors.inputs"),
        ("DROP TABLE run_plans", "run_plans.plan"),
        ('ALTER TABLE plan_rewrite_backup DROP COLUMN "row"', "plan_rewrite_backup.row"),
    ],
)
async def test_a_column_the_code_does_not_account_for_stops_the_run(
    pg_engine: AsyncEngine, tmp_path: Path, change: str, named: str
) -> None:
    await execute(pg_engine, change)

    assert f"{named}'" in await _refusal(pg_engine, tmp_path)


async def test_a_table_of_another_schema_stops_the_run(
    pg_engine: AsyncEngine, tmp_path: Path
) -> None:
    async with _other_schema(pg_engine) as other:
        await execute(pg_engine, f"CREATE TABLE {other}.conversations (id bigint)")

        assert f"{other}.conversations" in await _refusal(pg_engine, tmp_path)


@asynccontextmanager
async def _reader(engine: AsyncEngine) -> AsyncIterator[tuple[AsyncEngine, str]]:
    """An engine connected as a role that can read every table and owns none, and the role."""
    async with engine.connect() as conn:
        schema = (await conn.execute(text("SELECT current_schema()"))).scalar_one()
    role = f"{schema}_reader"
    await execute(
        engine,
        f"CREATE ROLE {role}",
        f"GRANT USAGE ON SCHEMA {schema} TO {role}",
        f"GRANT SELECT ON ALL TABLES IN SCHEMA {schema} TO {role}",
    )
    reader = create_async_engine(
        engine.url, connect_args={"server_settings": {"search_path": schema, "role": role}}
    )
    try:
        yield reader, role
    finally:
        await reader.dispose()
        await execute(engine, f"DROP OWNED BY {role}", f"DROP ROLE {role}")


async def test_a_column_the_role_cannot_read_stops_the_run(
    pg_engine: AsyncEngine, tmp_path: Path
) -> None:
    """A missing grant on the table, and one on the schema of a table the role may read."""
    async with _other_schema(pg_engine) as other, _reader(pg_engine) as (reader, role):
        await execute(
            pg_engine,
            f"REVOKE SELECT ON run_keys FROM {role}",
            f"CREATE TABLE {other}.adk_archive_app_states (state jsonb)",
            f"GRANT SELECT ON {other}.adk_archive_app_states TO {role}",
        )

        refusal = await _refusal(reader, tmp_path)

    assert "run_keys.run_id" in refusal
    assert f"{other}.adk_archive_app_states.state" in refusal


async def test_a_row_policy_stops_the_run(pg_engine: AsyncEngine, tmp_path: Path) -> None:
    out = tmp_path / "ai.jsonl"
    async with _reader(pg_engine) as (reader, _):
        await execute(pg_engine, "ALTER TABLE runs ENABLE ROW LEVEL SECURITY")

        status, line, _ = await _run(reader, out)

    assert (status, line["sqlstate"], out.exists()) == (1, "42501", False)


async def test_an_id_the_extraction_misses_stops_the_run(
    pg_engine: AsyncEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _seeded(pg_engine)
    walked = export.document_references

    def without_the_last(document: object) -> export.Found:
        found = walked(document)
        del found.references[-1:]
        return found

    monkeypatch.setattr(export, "document_references", without_the_last)

    assert "conversation_card_lineage" in await _refusal(pg_engine, tmp_path)


async def test_an_unexpected_error_prints_no_message(
    pg_engine: AsyncEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def quoting(document: object) -> export.Found:
        raise ValueError(f"cannot read {document}")

    await _seeded(pg_engine)
    monkeypatch.setattr(export, "document_references", quoting)
    out = tmp_path / "ai.jsonl"

    status, line, printed = await _run(pg_engine, out)

    assert (status, line["error_type"], out.exists()) == (1, "ValueError", False)
    assert _spec(1) not in printed


async def test_an_existing_output_is_left_as_it_is(pg_engine: AsyncEngine, tmp_path: Path) -> None:
    out = tmp_path / "ai.jsonl"
    out.write_text("kept")

    status, line, _ = await _run(pg_engine, out)

    assert (status, line["error_type"]) == (1, export.ExportRefusedError.__name__)
    assert out.read_text() == "kept"


async def test_an_object_is_created_and_never_replaced(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects: dict[str, bytes] = {}

    class _Blob:
        def upload_from_filename(
            self, filename: str, *, content_type: str, if_generation_match: int
        ) -> None:
            assert if_generation_match == 0
            if "part" in objects:
                raise PreconditionFailed("exists")
            objects["part"] = Path(filename).read_bytes()

    monkeypatch.setattr(export, "_object", lambda uri: _Blob())

    first, _, _ = await _run(pg_engine, "gs://bucket/part")
    written = objects["part"]
    second, line, _ = await _run(pg_engine, "gs://bucket/part")

    assert (first, second, line["error_type"]) == (0, 1, export.ExportRefusedError.__name__)
    assert objects["part"] == written


def test_the_command_line_refuses_without_a_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "")

    assert export.main(["--release", "r1", "--out", "unused"]) == 2
