"""dfo-apis' derived datasets for the harness tests that run a calculation end to end.

`computed_derives` puts the `/v2` routes analysis-mcp's verbs call (`analysis_mcp.derive`) in
front of a test's `StoredVersions`: the definition of each stored dataset, the derive, the
version request that builds it, the version and its rows. A derive is computed when its
version is first requested, by the engine dfo-apis' own runner runs
(`dfo_analysis_engine.run.evaluate`) over the rows of the versions it reads.

The engine takes op-specs, and the posted steps are those op-specs compiled
(`compile_derive`), so the fake keeps the op-specs each body was compiled from and refuses a
body it has not seen. That the steps say what the op-spec says is held by analysis-mcp's
own tests, over dfo-apis' recorded answers (`testkit.derives`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

import httpx2
import pyarrow as pa
import pytest
from analysis_mcp.derive import run as derive_run
from analysis_mcp.derive.compile import Derive, DeriveRefusal, Pair, SourceFrame, VerbStep
from analysis_mcp.derive.lines import column_word
from analysis_mcp.derive.sources import DerivedApis, derived_apis_holder
from analysis_mcp.opspec.types import Verb
from common.apis import versions
from common.apis.client import LiveApisClient
from common.materialisation.frame_codec import (
    frame_from_verified_parquet_bytes,
    frame_to_parquet_bytes,
)
from common.materialisation.frame_name import KIND_COLUMNS
from common.materialisation.frame_ref import FrameRef
from data_mcp.frames import parse
from data_mcp.get_data import version_path
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.run.calls import lift_relative_years
from dfo_analysis_engine.run.evaluate import Evaluation, Policy, RootFrame, evaluate
from dfo_analysis_engine.spec.rolling import anchor_populations
from dfo_frame_grammar import (
    UNIT_COLUMN,
    Frame,
    frame_sha256,
    mint_content_version,
    unit_cells,
    unit_codes,
)
from testkit import identity_v2
from testkit.stub_transport import StubTransport
from testkit.v2_contract import as_input, dataset, problem_response, version_facts

from .stored_versions import StoredVersions, stored_versions

APIS = "http://apis.fake"
_STORAGE = "https://storage.test/working"
_DATASETS = "/v2/datasets"
# What `ComputedDerives.builds` holds for a calculation of several verbs.
CALCULATION = "calculate"
_SLOTS = ("frame_ref", "right_frame_ref", "denominator_frame_ref")

type _Compiled = tuple[Sequence[VerbStep], Mapping[Pair, SourceFrame]]


@dataclass
class ComputedDerives:
    """The derived datasets of one test. `builds` holds the verb of each version request that
    computed one, in order, and `CALCULATION` for a calculation of several. `requested` holds
    the dataset each version request names, in order, one whose caller went away included.
    While `held` is clear a build waits for it, and `building` is set once one waits. `by_pair` is whether a calculation that pairs two sides counts its
    latest year over the years both report, and over every series of both otherwise."""

    stored: StoredVersions
    builds: list[str] = field(default_factory=list)
    requested: list[str] = field(default_factory=list)
    held: asyncio.Event = field(default_factory=asyncio.Event)
    building: asyncio.Event = field(default_factory=asyncio.Event)
    by_pair: bool = True
    # The window a dataset's definition states, where the years its version holds do not
    # say it.
    windows: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    _read_as: dict[Pair, Frame] = field(default_factory=dict)
    _compiled: dict[str, _Compiled] = field(default_factory=dict)
    _derives: dict[str, Derive] = field(default_factory=dict)
    _bodies: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    _facts: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def definitions(self) -> list[Mapping[str, Any]]:
        """The definition of each derived dataset posted, once each."""
        return list(self._bodies.values())

    @property
    def transport(self) -> StubTransport:
        return StubTransport(self.answer, apis=APIS)

    def keep(
        self, derive: Derive, steps: Sequence[VerbStep], frames: Mapping[Pair, SourceFrame]
    ) -> None:
        key = _key(derive.body["derive"])
        self._compiled[key], self._derives[key] = (steps, frames), derive

    async def answer(self, request: httpx2.Request) -> httpx2.Response:
        path, method = request.url.path, request.method
        if method == "POST" and path == _DATASETS:
            return self._derived(json.loads(request.content)["derive"])
        for spec_id, body in self._bodies.items():
            if method == "GET" and path == f"{_DATASETS}/{spec_id}":
                return _dataset(httpx2.codes.OK, spec_id, self._derives[_key(body)])
            if method == "POST" and path == versions.VERSIONS_ROUTE.format(id=spec_id):
                return await self._version(spec_id, body)
        for spec_id, facts in (self._facts | self.stored.facts).items():
            if method == "GET" and (served := self._read(request, spec_id, facts)) is not None:
                return served
        if (stored := self.stored.answer(request)) is not None:
            return stored
        raise AssertionError(f"unexpected call to {method} {path}")

    def _read(
        self, request: httpx2.Request, spec_id: str, facts: Mapping[str, Any]
    ) -> httpx2.Response | None:
        """The answer to a read of the dataset `spec_id` or of its version `facts` states."""
        path, at = request.url.path, f"{_DATASETS}/{spec_id}"
        if path == f"{at}/versions/{facts['id']}":
            return _facts_reply({**facts, **_of_rows(self._frame(spec_id, facts["id"]))})
        if path == versions.ROWS_ROUTE.format(id=spec_id, cv=facts["id"]):
            file = f"{_STORAGE}/{spec_id}/{facts['id']}.{request.url.params['format']}"
            return httpx2.Response(302, headers={"Location": file})
        if path == at:
            frame = self._frame(spec_id, facts["id"])
            window = self.windows.get(spec_id) or _window(frame)
            definition = _definition(frame, window=window)
            return httpx2.Response(200, json=dataset(spec_id, definition=definition))
        return None

    def file(self, request: httpx2.Request) -> httpx2.Response:
        data = self.stored.files.get(str(request.url.copy_with(query=None)))
        return httpx2.Response(404) if data is None else httpx2.Response(200, content=data)

    def hold(self, ref: FrameRef, frame: Frame) -> None:
        """Serve `frame` as the stored version `ref`, whose columns of types and kinds dfo-apis
        reads for a calculation and leaves out of the version's file."""
        self._read_as[ref.spec_id, ref.content_version] = frame
        kept = tuple(
            column for column in frame.columns if not column.endswith(("_type", *KIND_COLUMNS))
        )
        canonical = Frame.from_table(columns=kept, table=frame.table.select(kept))
        self.stored.facts[ref.spec_id] = self._put(ref.spec_id, ref.content_version, canonical)

    def rows(self, ref: FrameRef) -> list[dict[str, Any]]:
        """The rows of a computed version."""
        return self._frame(ref.spec_id, ref.content_version).table.to_pylist()

    def _put(self, spec_id: str, version_id: str, frame: Frame, **facts: Any) -> dict[str, Any]:
        """The facts of the version holding `frame`, whose file is stored."""
        data = frame_to_parquet_bytes(frame)
        self.stored.files[f"{_STORAGE}/{spec_id}/{version_id}.parquet"] = data
        rows = versions.ROWS_ROUTE.format(id=spec_id, cv=version_id)
        return version_facts(
            spec_id,
            version_id,
            rows_sha256=frame_sha256(frame),
            coverage={"rows": frame.num_rows},
            series_total=frame.num_rows,
            files={
                "parquet": {
                    "href": f"{rows}?format=parquet",
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "state": "stored",
                }
            },
            **facts,
        )

    def _frame(self, spec_id: str, version_id: str) -> Frame:
        data = self.stored.files[f"{_STORAGE}/{spec_id}/{version_id}.parquet"]
        return frame_from_verified_parquet_bytes(data)

    def _described(self, spec_id: str, version_id: str, *, verb: Verb) -> Frame:
        """The version's rows with the columns dfo-apis adds for a calculation, whatever the
        caller's own read asked for: the kinds of each party, and for a ranking the types of
        its places."""
        frame = self._read_as.get((spec_id, version_id))
        if frame is None:
            frame = self._frame(spec_id, version_id)
            data = self.stored.files.get(f"{_STORAGE}/{spec_id}/{version_id}.csv")
            if data is not None:
                frame = version_path.with_place_types(frame, data)[0]
        kept = tuple(
            column
            for column in frame.columns
            if not column.endswith("_type")
            or (verb is Verb.RANK and column == "observationAbout_type")
        )
        return Frame.from_table(columns=kept, table=frame.table.select(kept))

    def _derived(self, body: Mapping[str, Any]) -> httpx2.Response:
        if _key(body) not in self._compiled:
            raise AssertionError(f"no verb of analysis-mcp's compiled to {json.dumps(body)}")
        spec_id = f"spec_{_key(body)}"
        self._bodies[spec_id] = body
        return _dataset(httpx2.codes.CREATED, spec_id, self._derives[_key(body)])

    async def _version(self, spec_id: str, body: Mapping[str, Any]) -> httpx2.Response:
        steps, frames = self._compiled[_key(body)]
        verb = CALCULATION if len(steps) > 1 else str(steps[0].op_spec.verb)
        self.requested.append(spec_id)
        read = {name: self._latest(bound) for name, bound in body["inputs"].items()}
        if spec_id not in self._facts or self._facts[spec_id]["inputs"] != read:
            if not self.held.is_set():
                self.building.set()
                await self.held.wait()
            try:
                evaluation = self._carrying(self._evaluated(steps, frames), steps, frames)
            except AnalysisRefused as refused:
                return problem_response(
                    "derive_step_invalid", cause=refused.code.value, detail=refused.refusal.message
                )
            self.builds.append(verb)
            self._facts[spec_id] = self._store(spec_id, body, frames, evaluation)
        return _facts_reply(self._facts[spec_id])

    def _latest(self, spec_id: str) -> str:
        return (self._facts | self.stored.facts)[spec_id]["id"]

    def _evaluated(
        self, steps: Sequence[VerbStep], frames: Mapping[Pair, SourceFrame]
    ) -> Evaluation:
        """The last of `steps` run over the others and the frames they read, every relative
        year counted from one latest year."""
        roots: dict[int, RootFrame] = {}
        index_of: dict[Pair, int] = {}
        verb = steps[-1].op_spec.verb

        def node(pair: Pair) -> dict[str, Any]:
            step = by_ref.get(pair)
            if step is None:
                if pair not in index_of:
                    source = frames[pair]
                    ref = FrameRef(spec_id=source.dataset_id, content_version=source.version_id)
                    index_of[pair] = len(roots)
                    roots[index_of[pair]] = RootFrame(
                        ref=ref,
                        frame=self._described(ref.spec_id, ref.content_version, verb=verb),
                    )
                return {"root": index_of[pair]}
            parameters = step.op_spec.model_dump(mode="json", exclude_none=True)
            named = parameters.pop("verb")
            refs = {slot: parameters.pop(slot) for slot in _SLOTS if slot in parameters}
            if lift_relative_years(parameters, verb=named):
                rolling.append(parameters)
            return {
                "op_spec": {"verb": named, "parameters": parameters},
                "inputs": {
                    slot: node((ref["spec_id"], ref["content_version"]))
                    for slot, ref in refs.items()
                },
            }

        by_ref = {(step.ref.spec_id, step.ref.content_version): step for step in steps}
        rolling: list[dict[str, Any]] = []
        result = steps[-1].ref
        tree = node((result.spec_id, result.content_version))
        if rolling:
            population = self._population(tree, rolling, roots, paired=len(steps) > 1)
            for parameters in rolling:
                parameters["rolling"]["population"] = population
        return evaluate(tree, roots, policy=Policy(latest=True))

    def _carrying(
        self,
        evaluation: Evaluation,
        steps: Sequence[VerbStep],
        frames: Mapping[Pair, SourceFrame],
    ) -> Evaluation:
        """`evaluation` with the columns dfo-apis keeps on a rank's and a growth's rows whether
        or not the call names them: each role that has one member in its input, bound by the
        definition or left by a filter."""
        op_spec = steps[-1].op_spec
        if len(steps) > 1 or op_spec.verb not in (Verb.RANK, Verb.GROWTH):
            return evaluation
        read = op_spec.frame_ref
        source = frames[read.spec_id, read.content_version]
        held, frame = self._frame(source.dataset_id, source.version_id), evaluation.frame
        one_member = source.lines.columns | source.lines.single
        table = frame.table
        for column in held.columns:
            if column not in frame.columns and column_word(column) in one_member:
                (member,) = held.table.column(column).unique()
                table = table.append_column(column, pa.repeat(member, table.num_rows))
        named = {*parse.observed_shape(frame)[0], *(set(table.column_names) - set(frame.columns))}
        head, *rest = (column for column in frame.columns if column not in named)
        columns = (head, *sorted(named), *rest)
        return replace(
            evaluation, frame=Frame.from_table(columns=columns, table=table.select(columns))
        )

    def _population(
        self,
        tree: Mapping[str, Any],
        rolling: Sequence[Mapping[str, Any]],
        roots: Mapping[int, RootFrame],
        *,
        paired: bool,
    ) -> list[dict[str, Any]]:
        """The series the latest year is counted over."""
        if paired and self.by_pair:
            return anchor_populations(
                tree,
                [{"dataset": {"spec_id": root.ref.spec_id}} for root in roots.values()],
                root_columns=[root.frame.columns for root in roots.values()],
            )
        # A filter's columns are each a step, and the step of the year is the last.
        kept = {
            predicate["column"]: predicate["values"]
            for parameters in (() if paired else rolling)
            for predicate in parameters.get("predicates", ())
            if predicate["kind"] == "category_match"
        }
        return [
            {"spec_id": spec_id, "bindings": kept}
            for spec_id in sorted({root.ref.spec_id for root in roots.values()})
        ]

    def _store(
        self,
        spec_id: str,
        body: Mapping[str, Any],
        frames: Mapping[Pair, SourceFrame],
        evaluation: Evaluation,
    ) -> dict[str, Any]:
        version_id = mint_content_version(frame_sha256=frame_sha256(evaluation.frame))
        read = {source.dataset_id: source.version_id for source in frames.values()}
        periods = evaluation.resolved_periods
        rolled = (
            {}
            if periods is None
            else {
                "resolved_periods": {
                    "period": periods.period,
                    "rule": periods.rule,
                    "left_out": [
                        {"input": "in0", "label": " / ".join(series.coordinates.values())}
                        for series in periods.left_out
                    ],
                }
            }
        )
        facts = self._put(
            spec_id,
            version_id,
            evaluation.frame,
            inputs={name: read[bound] for name, bound in body["inputs"].items()},
            **rolled,
        )
        return {**facts, "warnings": _unmatched(body["steps"][-1], evaluation)}


def _facts_reply(facts: Mapping[str, Any]) -> httpx2.Response:
    return httpx2.Response(200, json=facts)


def _unmatched(step: Mapping[str, Any], evaluation: Evaluation) -> list[dict[str, Any]]:
    """The keys each side of the two-sided `step` holds and the other does not: their names
    where one column tells them apart, else how many rows they are."""
    if "of" not in step:
        return []
    shape = evaluation.shape
    sides = [
        (shape.dropped_key_count, ("left", "numerator")),
        (shape.right_dropped_key_count, ("right", "denominator")),
    ]
    if step["op"] == "compare":
        # A comparison's result is its right side less its left.
        sides.reverse()
    return [
        {
            "code": "members_left_out",
            "severity": "warn",
            "detail": f"The step {step['as']} leaves out {count} members of {side}.",
            "params": {"kind": "unmatched", "step": step["as"], "input": side, "count": count}
            | _dropped_keys(evaluation, names),
        }
        for side, (count, names) in zip((step["input"], step["of"]), sides, strict=True)
        if count
    ]


def _dropped_keys(evaluation: Evaluation, side: Sequence[str]) -> dict[str, Any]:
    """What a warning states of the keys of `side` with no match."""
    dropped = [
        each
        for each in evaluation.exclusions
        if each.side in side and each.reason in ("unmatched_key", "period_unmatched")
    ]
    keys = [each.entities for each in dropped if each.reason == "unmatched_key"]
    if len(keys) == 1 and len(keys[0]) == 1:
        [members] = keys[0].values()
        return {"members": [{"id": member, "label": member} for member in members]}
    return {"rows": sum(each.rows for each in dropped)}


def _key(body: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:32]


def _dataset(status: int, spec_id: str, derive: Derive) -> httpx2.Response:
    """The derived dataset `derive` makes, as routes 5 and 6 serve it."""
    lines = derive.lines
    stated = as_input(
        *lines.keys,
        single=lines.columns,
        kind=lines.kind,
        spans=lines.spans,
        one_member=lines.single,
        one_period=lines.one_period,
        values=lines.values,
        depth=derive.depth,
    )
    served = {
        **dataset(spec_id, kind="derived", as_input=stated),
        "definition": {**identity_v2.vector("groupby-level"), **derive.body["derive"]},
    }
    created = {"location": f"{_DATASETS}/{spec_id}"} if status == httpx2.codes.CREATED else {}
    return httpx2.Response(status, json=served, headers=created)


def _of_rows(frame: Frame) -> dict[str, Any]:
    """What a version's facts state of its rows: the first ones, each role under its column,
    and the unit where the values have one."""
    roles, _ = parse.observed_shape(frame)
    column = frame.table.column(UNIT_COLUMN)
    units = [cell for cell in unit_cells(column, unit_codes(column)) if isinstance(cell, str)]
    return {
        "preview": [
            {
                "value": row["value"],
                "period": row["time_period"],
                **{role: row[role] for role in roles},
            }
            for row in frame.table.slice(0, 5).to_pylist()
        ],
        **({"unit": {"ref": units[0]}} if len(units) == 1 else {}),
    }


def _window(frame: Frame) -> dict[str, Any]:
    """The one year `frame` holds, else every year."""
    years = set(frame.table.column("time_period").to_pylist())
    if len(years) > 1:
        return {"kind": "all"}
    (year,) = years
    return {"kind": "range", "from": int(year), "to": int(year)}


def _definition(frame: Frame, *, window: Mapping[str, Any]) -> dict[str, Any]:
    """The definition of a dataset holding `frame`: every member of each role by name."""
    roles, _ = parse.observed_shape(frame)
    return identity_v2.made(
        roles={
            column_word(role): sorted(set(frame.table.column(role).to_pylist())) for role in roles
        },
        window=dict(window),
    )


@contextmanager
def computed_derives(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[ComputedDerives]:
    """dfo-apis for analysis-mcp's verbs and for the reads of a card's frame, over the
    versions its `stored` holds."""
    derives = ComputedDerives(stored=stored_versions(monkeypatch))
    derives.held.set()
    compiled: Callable[..., Derive | DeriveRefusal] = derive_run.compile_derive

    def compile_and_keep(steps: Any, *, frames: Any, result: Any) -> Derive | DeriveRefusal:
        answer = compiled(steps, frames=frames, result=result)
        if isinstance(answer, Derive):
            derives.keep(answer, tuple(steps), frames)
        return answer

    monkeypatch.setattr(derive_run, "compile_derive", compile_and_keep)
    derived_apis_holder.set(
        DerivedApis(
            client=LiveApisClient(
                base_url=APIS,
                transport=derives.transport,
                max_attempts=1,
            ),
            max_rows=10_000,
            timeout_s=30.0,
            storage=StubTransport(derives.file, apis=None),
        )
    )
    try:
        yield derives
    finally:
        derived_apis_holder.set(None)
