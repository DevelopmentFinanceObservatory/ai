"""`harness.recipe_backfill`: the walk of the materialisation store and what each
derived frame ends as.

The store is `InMemoryMaterialisationStore`, filled with the frames and traces
analysis-mcp's in-process verbs stored (`stored_verbs`). apis is `FakeApis` behind
`httpx2.MockTransport`: the recipe, versions and publish routes,
answering as apis' doors do.
"""

from __future__ import annotations

import asyncio
import copy
import gzip
import json
from collections import Counter
from collections.abc import AsyncIterator, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from analysis_mcp.fixtures import plain_single_unit_frame
from common.live_apis import PRINCIPAL_HEADER, LiveApisClient, LiveApisError
from common.materialisation import (
    FrameRef,
    InMemoryMaterialisationStore,
    MaterialisationTrace,
    MintRecord,
    set_store,
)
from common.recipe import build_recipe
from common.refusal import RetryMode
from data_mcp.frame_materialisation import frame_ref_for
from harness import recipe_backfill
from harness.recipe_backfill import (
    FRAMES_IN_FLIGHT,
    BackfillReport,
    Disposition,
    Published,
    PublishOutcome,
    PublishReport,
    Reason,
    ReferencesInvalidError,
    read_references,
    run_backfill,
    run_publish_missing,
)
from presentation_mcp.client import PlatformAssembler
from presentation_mcp.platform_contract import Refusal
from presentation_mcp.settings import Settings as PresentationSettings

from .stored_verbs import aggregate, growth

PRINCIPAL = "datasets-principal-7f3a"
SPEC = "spec_" + "a" * 32
ROOT = FrameRef(spec_id=SPEC, content_version="cv_" + "1" * 32)
OPTIONS = {"format": "parquet", "bundle": False, "layout": "frame"}
START = datetime(2026, 9, 14, tzinfo=UTC)
NOW = datetime(2026, 10, 7, tzinfo=UTC)

Pair = tuple[str, str]


def pair(ref: FrameRef) -> Pair:
    return ref.spec_id, ref.content_version


def problem(status: int, code: str, **members: object) -> httpx2.Response:
    return httpx2.Response(
        status,
        json={"code": code, "retryable": False, "detail": "refused", **members},
        headers={"content-type": "application/problem+json"},
    )


def _listed(version: dict[str, str | None], *, stamp: str | None) -> dict[str, Any]:
    """`version` as the versions route lists it: a raw version is `plain`, a
    collapse here has no recorded groupby, and `stamp` is the stamp it lists, none
    when `None`."""
    rendering = "plain" if version["base_content_version"] is None else "not_recorded"
    listed = {**version, "rendering": rendering, "groupby": None}
    return listed if stamp is None else listed | {"enrichment_stamp": stamp}


class FakeApis:
    """apis' recipe and versions routes over plain dicts.

    `published` holds the pairs with a version row, `recipes` each pair's stored
    recipe and `versions` each dataset's stored versions. `answers` replaces the
    answer to every request for one frame, keyed by its `spec_id`.
    """

    def __init__(self, *, published: Iterable[FrameRef] = ()) -> None:
        self.published: set[Pair] = {pair(ref) for ref in published}
        self.recipes: dict[Pair, dict[str, Any]] = {}
        self.versions: dict[str, list[dict[str, str | None]]] = {}
        # The stamp the versions answer lists at its top and on every version, or
        # none when apis lists none.
        self.enrichment_stamp: str | None = None
        self.answers: dict[str, httpx2.Response | Exception] = {}
        self.requests: list[httpx2.Request] = []
        self.in_flight = 0
        self.most_in_flight = 0

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            await asyncio.sleep(0)
            return self._answer(request)
        finally:
            self.in_flight -= 1

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        parts = request.url.path.removeprefix("/api/datasets/").split("/")
        # The versions route is open to every caller and answers in one page here.
        if parts[-1] == "versions":
            return self._versions(parts[0])
        if request.headers.get(PRINCIPAL_HEADER) != PRINCIPAL:
            return problem(403, "publish_not_permitted")
        if parts == ["frames", "publish"]:
            return self._publish(json.loads(gzip.decompress(request.content)))
        _, spec_id, content_version, _ = parts
        return self._recipe(request, (spec_id, content_version))

    def _overridden(self, spec_id: str) -> httpx2.Response | None:
        """The answer `answers` sets for `spec_id`, raising one that is an exception."""
        override = self.answers.get(spec_id)
        if isinstance(override, Exception):
            raise override
        return override

    def _recipe(self, request: httpx2.Request, key: Pair) -> httpx2.Response:
        if (override := self._overridden(key[0])) is not None:
            return override
        if request.method == "GET":
            held = self.recipes.get(key)
            return problem(404, "recipe_not_found") if held is None else _ok(held)
        return self._put(key, json.loads(request.content))

    def _versions(self, spec_id: str) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "schema_version": 1,
                "spec_id": spec_id,
                "versions": [
                    _listed(version, stamp=self.enrichment_stamp)
                    for version in self.versions.get(spec_id, [])
                ],
                "next_cursor": None,
                "complete": True,
                **(
                    {}
                    if self.enrichment_stamp is None
                    else {"enrichment_stamp": self.enrichment_stamp}
                ),
            },
        )

    def _publish(self, body: dict[str, Any]) -> httpx2.Response:
        """The publish door: records the pair, and stores the recipe for a pair that
        holds none, on a first publish and on a repeat."""
        key = (body["spec_id"], body["content_version"])
        created = key not in self.published
        self.published.add(key)
        if "recipe" in body:
            self.recipes.setdefault(key, body["recipe"])
        return _ok({"schema_version": 1, "published": {"created": created}})

    def _put(self, key: Pair, recipe: dict[str, Any]) -> httpx2.Response:
        if key not in self.published:
            return problem(404, "snapshot_not_found")
        held = self.recipes.get(key)
        answer = {"spec_id": key[0], "content_version": key[1]}
        if held is not None:
            for member in ("normal_form_hash", "replay_key"):
                if held[member] != recipe[member]:
                    return problem(
                        409, "publish_conflict", constraint_id=f"recipe_requires_matching_{member}"
                    )
            return _ok({**answer, "created": False})
        if any(other["replay_key"] == recipe["replay_key"] for other in self.recipes.values()):
            return problem(409, "publish_conflict", constraint_id="replay_key_requires_one_frame")
        self.recipes[key] = recipe
        return _ok({**answer, "created": True})

    def sent(self, method: str) -> list[httpx2.Request]:
        return [request for request in self.requests if request.method == method]

    def client(self, *, principal: str = PRINCIPAL) -> LiveApisClient:
        async def no_sleep(_: float) -> None:
            return None

        return LiveApisClient(
            base_url="http://apis.test",
            datasets_principal=principal,
            transport=httpx2.MockTransport(self),
            sleep=no_sleep,
        )

    def assembler(self) -> PlatformAssembler:
        """presentation-mcp's client over this fake, whose `publish_frame` is the
        serving run's publisher."""
        return PlatformAssembler(
            settings=PresentationSettings(
                datasets_first_party_principal=PRINCIPAL, upstream_backoff_base_s=0.01
            ),
            transport=httpx2.MockTransport(self),
        )


def _ok(body: object) -> httpx2.Response:
    return httpx2.Response(200, json=body)


class Clock:
    """A clock a minute later on every reading, so each frame written is older than
    the next."""

    def __init__(self) -> None:
        self._at = START

    def __call__(self) -> datetime:
        self._at += timedelta(minutes=1)
        return self._at


@pytest.fixture
async def store() -> AsyncIterator[InMemoryMaterialisationStore]:
    held = InMemoryMaterialisationStore(now=Clock())
    set_store(held)
    yield held
    set_store(None)


async def seed_root(
    store: InMemoryMaterialisationStore, root: FrameRef = ROOT, *, mint_record: bool = True
) -> FrameRef:
    trace = MaterialisationTrace(
        upstream_trace={
            "graph_revision": "rev_test",
            "source_revisions": [{"source": "test", "revision": root.content_version}],
            "facets": [],
            "conversion": None,
        },
        spec_id=root.spec_id,
        content_version=root.content_version,
    )
    await store.put(root, frame=plain_single_unit_frame(), trace=trace, writer="test")
    if mint_record:
        await store.put_mint_record(MintRecord(frame=root, dataset=root, options=OPTIONS))
    return root


def _result_ref(result: Any) -> FrameRef:
    assert result.is_error is False, result.content
    content = result.structured_content
    return FrameRef(spec_id=content["spec_id"], content_version=content["content_version"])


async def summed(ref: FrameRef, *, aggregation: str = "sum") -> FrameRef:
    """`aggregate` over `ref`, by reporter and year."""
    return _result_ref(
        await aggregate(
            frame_ref=ref.model_dump(),
            aggregation=aggregation,
            group_by=("reporter", "time_period"),
        )
    )


async def grown(ref: FrameRef) -> FrameRef:
    """`growth` over `ref` from 2021 to 2023."""
    return _result_ref(
        await growth(
            frame_ref=ref.model_dump(),
            window_start="2021",
            window_end="2023",
            entity_by=("reporter",),
        )
    )


async def without(
    store: InMemoryMaterialisationStore, missing: FrameRef, kept: Iterable[FrameRef]
) -> InMemoryMaterialisationStore:
    """A store holding `kept` as `store` holds them, in the order given, and not
    `missing`: the bucket after its age rule deleted one frame."""
    thinned = InMemoryMaterialisationStore(now=Clock())
    for ref in kept:
        assert ref != missing
        held = await store.get(ref)
        assert held is not None
        await thinned.put(ref, frame=held[0], trace=held[1], writer="test")
        if (record := await store.get_mint_record(ref)) is not None:
            await thinned.put_mint_record(record)
    return thinned


async def backfill(
    store: InMemoryMaterialisationStore, apis: FakeApis, **options: Any
) -> BackfillReport:
    async with apis.client() as client:
        return await run_backfill(store=store, client=client, now=lambda: NOW, **options)


def reasons(report: BackfillReport) -> list[tuple[FrameRef, Reason, str | None]]:
    return [(outcome.ref, outcome.reason, outcome.detail) for outcome in report.outcomes]


def reference(ref: FrameRef, disposition: str, *, kind: str = "card", **members: Any) -> str:
    """One line of dfo-apis' reference task: a card's head revision, or with
    `kind="share"` slot 1 of a live share."""
    line = {
        "kind": kind,
        "id": "cmp_" + ref.spec_id[-8:] if kind == "card" else "Ab3dE6gH",
        "revision": 1,
        **({"slot": 1} if kind == "share" else {}),
        "spec_id": ref.spec_id,
        "content_version": ref.content_version,
        "disposition": disposition,
    }
    return json.dumps(line | members)


def references_file(lines: list[str], **totals: Any) -> str:
    """`lines` and the totals line they add up to, with any member of the totals
    line replaced by `totals`. A blank line in `lines` is kept and not counted."""
    held = [json.loads(line) for line in lines if line]
    counted = Counter(line["disposition"] for line in held)
    closing = {"totals": dict(counted), "references": len(held)} | totals
    return "\n".join([*lines, json.dumps(closing)]) + "\n"


async def publish_missing(
    store: InMemoryMaterialisationStore, apis: FakeApis, text: str
) -> PublishReport:
    async with apis.client() as client, apis.assembler() as assembler:
        return await run_publish_missing(
            read_references(text), store=store, client=client, publish=assembler.publish_frame
        )


def published(report: PublishReport) -> list[tuple[FrameRef, int, Published, str | None]]:
    return [
        (outcome.ref, outcome.references, outcome.published, outcome.detail)
        for outcome in report.outcomes
    ]


def test_the_references_file_is_read_line_by_line_with_its_totals() -> None:
    first, second = (
        FrameRef(spec_id="ops_" + "1" * 32, content_version="ocv_" + "1" * 32),
        FrameRef(spec_id="ops_" + "2" * 32, content_version="ocv_" + "2" * 32),
    )
    text = references_file(
        [reference(first, "served"), "", reference(second, "recipe_frozen", kind="share")]
    )

    read = read_references(text)

    assert [(r.kind, r.slot, r.spec_id, r.disposition) for r in read] == [
        ("card", None, first.spec_id, Disposition.SERVED),
        ("share", 1, second.spec_id, Disposition.RECIPE_FROZEN),
    ]


_LINE = FrameRef(spec_id="ops_" + "1" * 32, content_version="ocv_" + "1" * 32)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("", id="empty"),
        pytest.param(
            references_file([reference(_LINE, "served")] * 2).splitlines()[0] + "\n",
            id="no-totals-line",
        ),
        pytest.param(
            "\n".join(references_file([reference(_LINE, "served")] * 3).splitlines()[1:]),
            id="first-line-cut",
        ),
        pytest.param(
            references_file([reference(_LINE, "served")], references=2), id="reference-count"
        ),
        pytest.param(
            references_file([reference(_LINE, "served")], totals={"recipe_missing": 1}),
            id="disposition-count",
        ),
        pytest.param(
            references_file([reference(_LINE, "served")], totals={"served": 1, "stale": 0}),
            id="unknown-disposition",
        ),
        pytest.param(
            references_file([reference(_LINE, "served")]) + reference(_LINE, "served"),
            id="line-after-totals",
        ),
        pytest.param(references_file([reference(_LINE, "fresh")]), id="unknown-reference"),
        pytest.param(
            references_file([reference(_LINE, "served", kind="share", slot=None)]),
            id="share-without-slot",
        ),
        pytest.param(
            references_file([reference(_LINE, "served", revision="1")]), id="revision-not-int"
        ),
    ],
)
def test_a_references_file_that_is_not_a_whole_export_is_refused(text: str) -> None:
    with pytest.raises(ReferencesInvalidError):
        read_references(text)


async def test_a_publish_run_stores_the_recipe_of_each_recipe_missing_pair_once(
    store: InMemoryMaterialisationStore,
) -> None:
    root = await seed_root(store)
    served_bare, unpublished = await summed(root), await summed(root, aggregation="min")
    # Pairs the run never reads: the bucket holds none of them.
    served, unmigrated, frozen, gone, expired = (
        FrameRef(spec_id="ops_" + digit * 32, content_version="ocv_" + digit * 32)
        for digit in "34567"
    )
    # `served_bare` is served with no recipe, as the publisher before recipes left it.
    apis = FakeApis(published=[served_bare, served, unmigrated, frozen])
    lines = [
        reference(served_bare, "recipe_missing"),
        reference(served_bare, "recipe_missing", kind="share"),
        reference(unpublished, "recipe_missing"),
        reference(served, "served"),
        reference(unmigrated, "recipe_unmigrated"),
        reference(frozen, "recipe_frozen"),
        reference(gone, "artifact_missing"),
        reference(expired, "artifact_expired"),
    ]

    report = await publish_missing(store, apis, references_file(lines))

    assert published(report) == [
        (served_bare, 2, Published.RELINKED, None),
        (unpublished, 1, Published.CREATED, None),
    ]
    assert report.clear
    posts = [r for r in apis.requests if r.url.path == "/api/datasets/frames/publish"]
    assert len(posts) == 2
    for ref in (served_bare, unpublished):
        assert apis.recipes[pair(ref)] == await build_recipe(ref, store=store)
    left_alone = {
        served.spec_id,
        unmigrated.spec_id,
        frozen.spec_id,
        gone.spec_id,
        expired.spec_id,
    }
    assert not any(spec_id in str(r.url) for r in apis.requests for spec_id in left_alone)
    assert not any(json.loads(gzip.decompress(r.content))["spec_id"] in left_alone for r in posts)

    *pairs, summary = (json.loads(line) for line in report.render().splitlines())
    assert summary == {
        "mode": "publish_unserved",
        "references": 8,
        "served": 1,
        "recipe_missing": 3,
        "recipe_unmigrated": 1,
        "recipe_frozen": 1,
        "artifact_missing": 1,
        "artifact_expired": 1,
        "recipe_missing_pairs": 2,
        "created": 1,
        "relinked": 1,
        "normal_form_conflict": 0,
        "recipe_not_stored": 0,
        "recipe_unbuilt": 0,
        "refused": 0,
        "failed": 0,
    }
    assert [(line["spec_id"], line["references"]) for line in pairs] == [
        (served_bare.spec_id, 2),
        (unpublished.spec_id, 1),
    ]


async def test_a_recipe_missing_pair_with_no_recipe_to_build_is_reported_and_not_published(
    store: InMemoryMaterialisationStore,
) -> None:
    root = await seed_root(store)
    total = await summed(root)
    change = await grown(total)
    thinned = await without(store, total, [root, change])
    set_store(thinned)
    apis = FakeApis(published=[change])

    report = await publish_missing(
        thinned, apis, references_file([reference(change, "recipe_missing")])
    )

    assert published(report) == [
        (
            change,
            1,
            Published.RECIPE_UNBUILT,
            f"missing_ancestor {total.spec_id} {total.content_version}",
        )
    ]
    assert not report.clear
    assert apis.sent("POST") == []


async def test_a_publish_that_leaves_apis_with_no_recipe_is_not_counted_as_stored(
    store: InMemoryMaterialisationStore,
) -> None:
    """`publish_frame` answers False for a version apis held and also for a recipe
    conflict that stored nothing. Only a recipe apis then serves makes it relinked."""
    frame = await summed(await seed_root(store))
    apis = FakeApis(published=[frame])

    async def held_without_recipe(**_: Any) -> bool:
        return False

    async with apis.client() as client:
        report = await run_publish_missing(
            read_references(references_file([reference(frame, "recipe_missing")])),
            store=store,
            client=client,
            publish=held_without_recipe,
        )

    assert published(report) == [(frame, 1, Published.RECIPE_NOT_STORED, None)]
    assert not report.clear


@pytest.mark.parametrize(
    ("retry", "outcome"),
    [
        pytest.param(RetryMode.DO_NOT_RETRY, Published.REFUSED, id="final"),
        pytest.param(RetryMode.RETRY_AFTER_DELAY, Published.FAILED, id="retry-after-delay"),
        pytest.param(RetryMode.REFRESH_THEN_RETRY, Published.FAILED, id="refresh-then-retry"),
        pytest.param(RetryMode.CORRECT_AND_RETRY, Published.FAILED, id="correct-and-retry"),
    ],
)
async def test_a_publish_refusal_that_a_rerun_may_settle_is_failed_not_refused(
    store: InMemoryMaterialisationStore, retry: RetryMode, outcome: Published
) -> None:
    frame = await summed(await seed_root(store))
    apis = FakeApis(published=[frame])

    async def refused(**_: Any) -> Refusal:
        return Refusal(error="resource_exhausted", retry=retry, detail="busy")

    async with apis.client() as client:
        report = await run_publish_missing(
            read_references(references_file([reference(frame, "recipe_missing")])),
            store=store,
            client=client,
            publish=refused,
        )

    assert published(report) == [(frame, 1, outcome, "resource_exhausted")]


async def test_a_failed_first_read_stops_the_publish_run_before_any_frame_is_read(
    store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = await summed(await seed_root(store))
    apis = FakeApis()
    apis.answers["ops_" + "0" * 32] = problem(403, "forbidden")

    async def never(*_: object, **__: object) -> Any:
        raise AssertionError("no frame is read once dfo-apis fails the first read")

    monkeypatch.setattr(recipe_backfill, "_publish_pair", never)

    with pytest.raises(LiveApisError) as refused:
        await publish_missing(store, apis, references_file([reference(frame, "recipe_missing")]))

    assert refused.value.code == "forbidden"
    assert len(apis.requests) == 1


def _settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DFO_APIS_URL", "http://apis.test")
    monkeypatch.setenv("DATASETS_FIRST_PARTY_PRINCIPAL", PRINCIPAL)
    monkeypatch.setenv("FRAME_STORE_BUCKET", "frames-bucket")


@pytest.mark.parametrize(
    ("outcome", "status"),
    [
        (Published.CREATED, 0),
        (Published.RELINKED, 0),
        (Published.NORMAL_FORM_CONFLICT, 1),
        (Published.RECIPE_NOT_STORED, 1),
        (Published.RECIPE_UNBUILT, 1),
        (Published.REFUSED, 1),
        (Published.FAILED, 1),
    ],
)
def test_a_publish_run_exits_0_only_when_every_recipe_missing_pair_holds_a_recipe(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    outcome: Published,
    status: int,
) -> None:
    _settings(monkeypatch)
    path = tmp_path / "references.jsonl"
    path.write_text(references_file([reference(_LINE, "recipe_missing")]))

    async def run(references: Any, _: Any) -> PublishReport:
        assert [r.spec_id for r in references] == [_LINE.spec_id]
        return PublishReport(
            dispositions=Counter({Disposition.RECIPE_MISSING: 1}),
            outcomes=(PublishOutcome(ref=_LINE, references=1, published=outcome),),
        )

    monkeypatch.setattr(recipe_backfill, "_run_publish", run)

    assert recipe_backfill.main(["--publish-unserved", "--references", str(path)]) == status
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["recipe_missing_pairs"] == 1


@pytest.mark.parametrize("cut", [False, True])
def test_a_refused_or_unreadable_references_file_exits_2_before_any_call(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, cut: bool
) -> None:
    _settings(monkeypatch)
    path = tmp_path / "references.jsonl"
    if cut:
        path.write_text(references_file([reference(_LINE, "recipe_missing")]).splitlines()[0])

    async def never(*_: object) -> Any:
        raise AssertionError("nothing is called once the references file is refused")

    monkeypatch.setattr(recipe_backfill, "_run_publish", never)

    assert recipe_backfill.main(["--publish-unserved", "--references", str(path)]) == 2
    printed = capsys.readouterr()
    assert printed.out == ""
    assert str(path) in printed.err


async def test_a_write_run_stores_each_published_frames_recipe_oldest_first(
    store: InMemoryMaterialisationStore,
) -> None:
    root = await seed_root(store)
    total = await summed(root)
    change = await grown(total)
    apis = FakeApis(published=[total, change])

    report = await backfill(store, apis, write=True)

    assert reasons(report) == [(total, Reason.STORED, None), (change, Reason.STORED, None)]
    assert apis.recipes == {
        pair(total): await build_recipe(total, store=store),
        pair(change): await build_recipe(change, store=store),
    }
    assert report.frames_held == 3
    assert report.derived_held == 2
    assert report.oldest_created_at == (await store.list_frames())[0].created_at
    assert report.settled


async def test_a_dry_run_writes_nothing_to_dfo_apis_or_the_store(
    store: InMemoryMaterialisationStore,
) -> None:
    root = await seed_root(store, mint_record=False)
    total = await summed(root)
    apis = FakeApis(published=[total])
    apis.versions[SPEC] = [{"content_version": root.content_version, "base_content_version": None}]

    report = await backfill(store, apis)

    assert reasons(report) == [(total, Reason.WOULD_STORE, None)]
    assert report.write is False
    assert apis.sent("PUT") == []
    assert apis.recipes == {}
    assert await store.get_mint_record(root) is None


async def test_a_second_write_run_finds_every_recipe_already_stored(
    store: InMemoryMaterialisationStore,
) -> None:
    total = await summed(await seed_root(store))
    change = await grown(total)
    apis = FakeApis(published=[total, change])
    await backfill(store, apis, write=True)
    stored = copy.deepcopy(apis.recipes)
    puts = len(apis.sent("PUT"))

    again = await backfill(store, apis, write=True)
    dry = await backfill(store, apis)

    for report in (again, dry):
        assert [outcome.reason for outcome in report.outcomes] == [Reason.ALREADY_STORED] * 2
    assert apis.recipes == stored
    assert len(apis.sent("PUT")) == puts + 2


async def test_a_root_with_no_mint_record_is_recovered_once_and_written_back(
    store: InMemoryMaterialisationStore,
) -> None:
    root = await seed_root(store, mint_record=False)
    total = await summed(root)
    change = await grown(total)
    apis = FakeApis(published=[total, change])
    apis.versions[SPEC] = [
        {"content_version": "cv_" + "9" * 32, "base_content_version": None},
        {"content_version": root.content_version, "base_content_version": None},
    ]

    report = await backfill(store, apis, write=True)

    recovered = MintRecord(frame=root, dataset=root, options=OPTIONS, stat_var_count=1)
    assert [outcome.reason for outcome in report.outcomes] == [Reason.STORED] * 2
    assert await store.get_mint_record(root) == recovered
    assert apis.recipes[pair(change)]["roots"] == [recovered.model_dump(mode="json")]
    versions_reads = [r for r in apis.requests if r.url.path.endswith(f"{SPEC}/versions")]
    assert len(versions_reads) == 1

    # A later run reads the record from the store and asks apis for no version.
    later = FakeApis(published=[total, change])
    await backfill(store, later, write=True)
    assert [r for r in later.requests if r.url.path.endswith(f"{SPEC}/versions")] == []


@pytest.mark.parametrize(
    ("listed_stamp", "recovers"),
    [("stamp-now", True), ("stamp-newer", False), (None, False)],
    ids=["current-stamp", "older-stamp", "no-stamp-served"],
)
async def test_a_kind_root_with_no_mint_record_is_recovered_under_the_stamp_the_versions_route_lists(
    store: InMemoryMaterialisationStore, listed_stamp: str | None, recovers: bool
) -> None:
    """The root was named with the kind columns under `stamp-now`. The versions route
    lists the stamp current now, and only a root named under it is the one served."""
    kinds = ("party_kind",)
    root = await seed_root(
        store,
        frame_ref_for(
            spec_id=SPEC,
            content_version=ROOT.content_version,
            columns=kinds,
            enrichment_stamp="stamp-now",
        ),
        mint_record=False,
    )
    total = await summed(root)
    apis = FakeApis(published=[total])
    apis.versions[SPEC] = [{"content_version": ROOT.content_version, "base_content_version": None}]
    apis.enrichment_stamp = listed_stamp

    report = await backfill(store, apis, write=True)

    if recovers:
        assert await store.get_mint_record(root) == MintRecord(
            frame=root,
            dataset=ROOT,
            options=OPTIONS | {"columns": list(kinds)},
            stat_var_count=1,
            enrichment_stamp="stamp-now",
        )
        assert [outcome.reason for outcome in report.outcomes] == [Reason.STORED]
    else:
        assert reasons(report) == [
            (
                total,
                Reason.ROOT_UNRECOVERABLE,
                f"{root.spec_id} {root.content_version} no_version_matches",
            )
        ]
        assert await store.get_mint_record(root) is None


@pytest.mark.parametrize(
    ("versions", "why"),
    [
        ([], "no_version_matches"),
        (
            [{"content_version": ROOT.content_version, "base_content_version": "cv_" + "8" * 32}],
            "groupby_unrecorded",
        ),
    ],
)
async def test_a_frame_over_an_unrecoverable_root_is_reported_and_sends_no_recipe(
    store: InMemoryMaterialisationStore, versions: list[dict[str, str | None]], why: str
) -> None:
    root = await seed_root(store, mint_record=False)
    total = await summed(root)
    apis = FakeApis(published=[total])
    apis.versions[SPEC] = versions

    report = await backfill(store, apis, write=True)

    assert reasons(report) == [
        (total, Reason.ROOT_UNRECOVERABLE, f"{root.spec_id} {root.content_version} {why}")
    ]
    assert apis.sent("PUT") == []
    assert await store.get_mint_record(root) is None
    assert report.settled


async def test_a_frame_with_a_missing_ancestor_names_it_and_sends_no_recipe(
    store: InMemoryMaterialisationStore,
) -> None:
    root = await seed_root(store)
    total = await summed(root)
    change = await grown(total)
    thinned = await without(store, total, [root, change])
    apis = FakeApis(published=[change])

    report = await backfill(thinned, apis, write=True)

    assert reasons(report) == [
        (change, Reason.MISSING_ANCESTOR, f"{total.spec_id} {total.content_version}")
    ]
    assert apis.sent("PUT") == []


async def test_a_frame_that_cannot_be_rebuilt_but_holds_a_recipe_counts_as_stored(
    store: InMemoryMaterialisationStore,
) -> None:
    """A frame published with its recipe needs no ancestor left in the bucket."""
    root = await seed_root(store)
    total = await summed(root)
    change = await grown(total)
    apis = FakeApis(published=[change])
    apis.recipes[pair(change)] = await build_recipe(change, store=store)
    thinned = await without(store, total, [root, change])

    report = await backfill(thinned, apis, write=True)

    assert reasons(report) == [
        (
            change,
            Reason.ALREADY_STORED,
            f"not rebuilt: missing_ancestor {total.spec_id} {total.content_version}",
        )
    ]
    assert apis.sent("PUT") == []


async def test_a_frame_dfo_apis_never_published_is_not_a_failure(
    store: InMemoryMaterialisationStore,
) -> None:
    total = await summed(await seed_root(store))
    apis = FakeApis()

    report = await backfill(store, apis, write=True)

    assert reasons(report) == [(total, Reason.NOT_PUBLISHED, None)]
    assert report.settled


@pytest.mark.parametrize("write", [True, False])
@pytest.mark.parametrize("member", ["normal_form_hash", "replay_key"])
async def test_a_different_stored_recipe_is_a_conflict_with_its_constraint_id(
    store: InMemoryMaterialisationStore, member: str, write: bool
) -> None:
    total = await summed(await seed_root(store))
    apis = FakeApis(published=[total])
    held = {**await build_recipe(total, store=store), member: "another"}
    apis.recipes[pair(total)] = held

    report = await backfill(store, apis, write=write)

    assert reasons(report) == [(total, Reason.CONFLICT, f"recipe_requires_matching_{member}")]
    assert apis.recipes[pair(total)] == held


async def test_a_replay_key_another_frame_holds_is_a_conflict(
    store: InMemoryMaterialisationStore,
) -> None:
    total = await summed(await seed_root(store))
    apis = FakeApis(published=[total])
    apis.recipes[("ops_" + "f" * 32, "ocv_" + "f" * 32)] = await build_recipe(total, store=store)

    report = await backfill(store, apis, write=True)

    assert reasons(report) == [(total, Reason.CONFLICT, "replay_key_requires_one_frame")]


@pytest.mark.parametrize(
    ("answer", "detail", "attempts"),
    [
        (
            problem(503, "service_unavailable", retryable=True),
            "status=503 code=service_unavailable",
            3,
        ),
        (httpx2.ConnectError("no route"), "status=None code=None", 3),
        (problem(400, "request_invalid"), "status=400 code=request_invalid", 1),
    ],
)
async def test_a_failed_call_is_retried_as_the_client_retries_then_recorded_and_the_run_goes_on(
    store: InMemoryMaterialisationStore,
    answer: httpx2.Response | Exception,
    detail: str,
    attempts: int,
) -> None:
    root = await seed_root(store)
    total = await summed(root)
    low = await summed(root, aggregation="min")
    apis = FakeApis(published=[total, low])
    apis.answers[total.spec_id] = answer

    report = await backfill(store, apis, write=True)

    assert reasons(report) == [(total, Reason.APIS_FAILURE, detail), (low, Reason.STORED, None)]
    assert len([r for r in apis.sent("PUT") if total.spec_id in r.url.path]) == attempts
    assert not report.settled


async def test_an_error_on_one_frame_is_recorded_and_the_run_goes_on(
    store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = await seed_root(store)
    total = await summed(root)
    low = await summed(root, aggregation="min")
    apis = FakeApis(published=[total, low])
    read_trace = store.get_trace

    async def unreadable(ref: FrameRef) -> Any:
        if ref == total:
            raise OSError("bucket read failed")
        return await read_trace(ref)

    monkeypatch.setattr(store, "get_trace", unreadable)

    report = await backfill(store, apis, write=True)

    assert reasons(report) == [
        (total, Reason.UNEXPECTED_ERROR, "OSError"),
        (low, Reason.STORED, None),
    ]
    assert not report.settled


async def test_bounds_take_the_oldest_frames_in_range(
    store: InMemoryMaterialisationStore,
) -> None:
    root = await seed_root(store)
    frames = [await summed(root, aggregation=name) for name in ("sum", "min", "max", "mean")]
    written = {pair(listing.ref): listing.created_at for listing in await store.list_frames()}
    apis = FakeApis(published=frames)

    middle = await backfill(
        store, apis, since=written[pair(frames[1])], until=written[pair(frames[3])]
    )
    first = await backfill(store, apis, limit=1)

    assert [outcome.ref for outcome in middle.outcomes] == frames[1:3]
    assert [outcome.ref for outcome in first.outcomes] == frames[:1]
    assert first.derived_held == 4


async def test_no_more_than_the_fixed_number_of_frames_are_in_flight(
    store: InMemoryMaterialisationStore,
) -> None:
    root = await seed_root(store)
    totals = [await summed(root, aggregation=name) for name in ("sum", "min", "max", "mean")]
    frames = totals + [await grown(total) for total in totals]
    apis = FakeApis(published=frames)

    report = await backfill(store, apis, write=True)

    assert len(report.outcomes) == 8 > FRAMES_IN_FLIGHT
    assert apis.most_in_flight == FRAMES_IN_FLIGHT


async def test_each_frames_trace_is_read_from_the_store_once(
    store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trace read is a whole object downloaded from the bucket, so an ancestor's is
    kept for the frames built on it."""
    total = await summed(await seed_root(store))
    change = await grown(total)
    reads: list[FrameRef] = []
    read_trace = store.get_trace

    async def counted(ref: FrameRef) -> Any:
        reads.append(ref)
        return await read_trace(ref)

    monkeypatch.setattr(store, "get_trace", counted)

    await backfill(store, FakeApis(published=[total, change]), write=True)

    assert sorted(reads, key=pair) == sorted([total, change], key=pair)


async def test_the_report_counts_what_holds_a_recipe_and_what_does_not_and_shows_no_secret(
    store: InMemoryMaterialisationStore,
) -> None:
    root = await seed_root(store)
    total = await summed(root)
    low = await summed(root, aggregation="min")
    high = await summed(root, aggregation="max")
    apis = FakeApis(published=[total, high])
    apis.answers[high.spec_id] = problem(403, "publish_not_permitted")

    report = await backfill(store, apis, write=True)
    text = report.render()

    assert report.counts() == {
        Reason.STORED: 1,
        Reason.NOT_PUBLISHED: 1,
        Reason.APIS_FAILURE: 1,
    }
    assert "Derived frames with a recipe stored in dfo-apis: 1" in text
    assert "Derived frames without a stored recipe: 1" in text
    assert "Not published in dfo-apis, so no card draws on them: 1" in text
    # The oldest object is the root, written a minute after 14 September.
    assert "Oldest frame object: 23.0 days (written 2026-09-14T00:01:00Z)" in text
    for ref, reason in ((total, "stored"), (low, "not_published"), (high, "apis_failure")):
        assert any(
            line.startswith(reason) and f"{ref.spec_id} {ref.content_version}" in line
            for line in text.splitlines()
        )
    assert PRINCIPAL not in text


async def test_a_refused_principal_stops_the_run_before_any_frame_is_read(
    store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    await summed(await seed_root(store))
    apis = FakeApis()

    async def never(*_: object) -> Any:
        raise AssertionError("the store is not read once dfo-apis refuses the principal")

    monkeypatch.setattr(store, "list_frames", never)

    async with apis.client(principal="not-the-principal") as client:
        with pytest.raises(LiveApisError) as refused:
            await run_backfill(store=store, client=client, write=True)

    assert refused.value.code == "publish_not_permitted"
    assert len(apis.requests) == 1


@pytest.mark.parametrize(
    "unset", ["DFO_APIS_URL", "DATASETS_FIRST_PARTY_PRINCIPAL", "FRAME_STORE_BUCKET"]
)
def test_a_missing_setting_fails_at_start_naming_it_and_printing_no_value(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], unset: str
) -> None:
    values = {
        "DFO_APIS_URL": "http://apis.test",
        "DATASETS_FIRST_PARTY_PRINCIPAL": PRINCIPAL,
        "FRAME_STORE_BUCKET": "frames-bucket",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, " " if name == unset else value)

    def never(**_: object) -> Any:
        raise AssertionError("no store is built when a setting is missing")

    monkeypatch.setattr(recipe_backfill, "build_store", never)

    assert recipe_backfill.main(["--write"]) == 2

    printed = capsys.readouterr()
    assert printed.out == ""
    assert unset in printed.err
    assert PRINCIPAL not in printed.err


def test_the_default_is_a_dry_run() -> None:
    parse = recipe_backfill._arguments

    assert parse([]).write is False
    assert parse(["--dry-run"]).write is False
    assert parse(["--write"]).write is True
    assert parse([]).publish_unserved is False
    assert parse(["--publish-unserved", "--references", "r.jsonl"]).publish_unserved is True
    for refused in (
        ["--count-unserved"],
        ["--publish-unserved"],
        ["--references", "r.jsonl"],
        ["--write", "--publish-unserved", "--references", "r.jsonl"],
        ["--publish-unserved", "--references", "r.jsonl", "--limit", "3"],
    ):
        with pytest.raises(SystemExit):
            parse(refused)
    assert parse(["--since", "2026-09-20"]).since == datetime(2026, 9, 20, tzinfo=UTC)
