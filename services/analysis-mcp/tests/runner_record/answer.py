"""Answer recorded analysis-mcp requests with dfo-apis' own runner.

Runs in a dfo-apis checkout, from its root with `PYTHONPATH=.` so its `tests`
package imports (`record.py` runs it so). Reads the accumulated requests
(`record.py` writes them, each with the round it was first sent in) and writes
the answers: each request runs through `run_analysis` or `run_anchor`
(`dfo_apis.datasets.analysis.runner`) over a root source holding the recorded frames, in round order and
over one set of stores, so a derived root finds the recipe of the call that
returned it. A refusal or a pending root is the analysis door's own body.

A root's frame is recorded under its pair and full rendering, and a
root read with columns, a groupby or the party-totals cut is the read
`dfo_apis.datasets.analysis.roots` makes: the recorded frame, and a mint record naming the frame
pair those columns, that groupby and that cut give (`roots.frame_refs.frame_ref_for`,
with no enrichment stamp). The
recorded frame of a groupby root is the dataset version apis summed, which a
mint record names as the root's dataset, so it is read as recorded. A root that
states no `columns`, such as a Spec root, takes the default enrichment the live
root source gives the roles its frame holds, the place type for a frame of no flow
role (`default_enrichment.with_default_enrichment`).

Each root carries the facts dfo-apis stores beside its rendering's file
(`roots.rendering.carried_facts`) for a version whose judged record serves no partly
reported or projected year, as no recorded frame states one: complete through the last
period the frame it reads holds (`calls.CarriedFacts.complete_through`), so a result
states the calls its engine checked (`MoveFacts.calls`). Whether its values add up
across entities and are pure numbers comes from dfo-apis' code index, which holds none
of the recorded StatVars, so both stay unknown.

A call whose recipe or frame the stores refuse (`analysis.AnalysisRecipeInvalid`,
`analysis.AnalysisStoreDiverges`) answers 500 `internal_error`, as the door does.

A GET reads what the calls stored, after every call is answered, as the door
serving its path answers it: a derived frame's manifest and its Parquet file (`doors.derived`),
a frame's recipe and the frame a replay key names (`doors.recipe`). A refusal
is the problem document of its code, at the status the code registry maps.

    PYTHONPATH=. uv run python answer.py <requests.json> <replies.json>
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl

from dfo_analysis_engine.run.calls import CarriedFacts
from dfo_analysis_engine.run.move_facts import period_facts
from dfo_apis.datasets.analysis.derived import root_rendering
from dfo_apis.datasets.analysis.recipes.root_options import DatasetRoot, RootRendering, mint_options
from dfo_apis.datasets.analysis.roots.frame_refs import frame_ref_for
from dfo_apis.datasets.analysis.runner.answers import run_analysis
from dfo_apis.datasets.analysis.runner.computing import derived_facts_stamp
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisPending,
    AnalysisRecipeInvalid,
    AnalysisRequest,
    AnalysisStoreDiverges,
    Latest,
    LocatedRoot,
    ResolvedRoot,
    RootSource,
    SpecRoot,
)
from dfo_apis.datasets.doors.computed.analysis import (
    _REFUSED,
    AnalysisReady,
    AnchorAnswer,
    LeftOutSeriesBody,
    pending_response,
    refused_response,
)
from dfo_apis.datasets.doors.computed.anchor import AnchorRequest, run_anchor
from dfo_apis.datasets.doors.computed.derived import DerivedManifest
from dfo_apis.datasets.doors.computed.derived_reads import (
    DerivedReads,
    locate_derived_frame,
    manifest_body,
    read_derived_manifest,
    render_derived_file,
)
from dfo_apis.datasets.doors.computed.recipe import _read_recipe, _read_replay
from dfo_apis.datasets.doors.stored.files import selector_options
from dfo_apis.datasets.frames.default_enrichment import with_default_enrichment
from dfo_apis.datasets.frames.move_facts import serving_facts_stamp
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.wire.refusals.classify import classify_datasets_refusal
from dfo_data_tools.indexes.binding.release import URI_ENV_VAR, bound_served_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import overlapping_reporters
from dfo_data_tools.materialise.output.formats import read_canonical_frame
from dfo_data_tools.materialise.output.reshape import TABLE_WIDE_ENRICHMENTS
from dfo_data_tools.materialise.reads.enrichment import is_party_role
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.release.serving.service import get_release_service
from dfo_frame_grammar import TIME_PERIOD_COLUMN, Frame
from tests.apis.datasets._analysis_doubles import FakeRootSource, Stores
from tests.data_tools.release.support import build_session_release

# The derived door's content version is a bare path segment, so it answers any
# version, `ocv_` or not (`doors.derived.MANIFEST_PATH`).
_DERIVED = re.compile(r"/api/datasets/derived/(ops_\w+)/(\w+)(/file)?")
_RECIPE = re.compile(r"/api/datasets/frames/(ops_\w+)/(ocv_\w+)/recipe")
_REPLAY = re.compile(r"/api/datasets/recipes/replays/(rpk_\w+)")
_SITE = PublicSiteSettings(public_site_url="https://dfo.test")


# Fixtures exercise the deployed default. Selected-code sums need contributor data.
_BOUNDS = AnalysisBounds(sum_selected_codes=False)
type _Rendered = tuple[str, str, str]


class _RenderedRoots(FakeRootSource):
    """`FakeRootSource` over frames by pair and canonical mint options."""

    def __init__(self, *, rendered: Mapping[_Rendered, Frame], stores: Stores) -> None:
        frames = {(spec_id, version): frame for (spec_id, version, _), frame in rendered.items()}
        # Infer default enrichment from the ungrouped frame, regardless of record order.
        plain = mint_options(RootRendering(columns=()))
        for (sid, version, options), frame in rendered.items():
            if json.loads(options) == plain:
                frames[sid, version] = frame
        # A Spec root reads the version its frame is recorded under: each key is a pair.
        newest = dict(frames.keys())
        super().__init__(frames=frames, newest=newest, recipes=stores.recipe_store)
        self.rendered = dict(rendered)

    def resolve(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: Latest,
        trace_id: str | None,
        path_words: frozenset[str] | None = None,
        codes: Mapping[str, Sequence[str]] | None = None,
    ) -> ResolvedRoot:
        if root.rendering.columns is None:
            columns = tuple(
                with_default_enrichment(None, roles=self._roles(root, latest=latest)) or ()
            )
            rendering = root.rendering.model_copy(update={"columns": columns})
            root = root.model_copy(update={"rendering": rendering})
        # The fixture key cannot distinguish two sums over different contributors.
        # Without the live version's contributing StatVars, inferring either sum
        # from a column key alone would silently answer a different request.
        if codes:
            raise ValueError(f"Cannot record a selected-code sum for {root.spec_id}: {codes}")
        resolved = super().resolve(root, latest=latest, trace_id=trace_id, path_words=path_words)
        columns = tuple(sorted(set(root.rendering.columns or ())))
        groupby = (
            root.rendering.groupby.model_dump(mode="json", exclude_none=True)
            if root.rendering.groupby is not None
            else None
        )
        dataset = resolved.dataset
        pair = (dataset.spec_id, dataset.content_version)
        options = resolved.record["options"]
        key = (*pair, json.dumps(options, sort_keys=True))
        if key not in self.rendered:
            raise ValueError(f"Missing recorded rendering for {dataset} {options}")
        read = self.rendered[key]
        cut = options.get("without_party_totals") is True
        if not columns and groupby is None and not cut:
            return replace(resolved, source=read, rows=read.num_rows, carried=_complete(read))
        frame = frame_ref_for(
            spec_id=dataset.spec_id,
            content_version=dataset.content_version,
            columns=columns,
            groupby=groupby,
            without_party_totals=cut,
            enrichment_stamp=None,
        )
        record = {**resolved.record, "frame": frame.model_dump()}
        return replace(
            resolved,
            frame=frame,
            record=record,
            rendering=root_rendering(options),
            source=read,
            rows=read.num_rows,
            carried=_complete(read),
        )

    def _roles(self, root: SpecRoot | DatasetRoot, *, latest: Latest) -> tuple[str, ...]:
        """The columns of the frame `root` reads, as `FakeRootSource.resolve` picks its
        version, among which `with_default_enrichment` finds the frame's roles."""
        given = root.content_version if isinstance(root, DatasetRoot) else None
        version = given if given is not None and not latest else self.newest.get(root.spec_id)
        frame = self.frames.get((root.spec_id, version)) if version is not None else None
        return () if frame is None else tuple(frame.table.column_names)

    def read(self, root: LocatedRoot) -> Frame:
        if not isinstance(root.source, Frame):
            raise ValueError(f"Missing recorded rendering for {root.dataset}")
        self.reads += 1
        return root.source


def _complete(frame: Frame) -> CarriedFacts:
    """The facts a root reading `frame` carries: complete through its last period, as a
    version serving no partly reported or projected year states it."""
    periods: list[str] = []
    for period in frame.table.column(TIME_PERIOD_COLUMN).unique().to_pylist():
        if not isinstance(period, str):
            raise ValueError(f"Invalid recorded time period {period!r}")
        periods.append(period)
    return CarriedFacts(complete_through=period_facts(periods, ()).complete_through)


def _rendered_key(recorded: str, frame: Frame) -> _Rendered:
    """Normalise the recorded rendering with the same rules as the pinned API."""
    spec_id, version, raw = recorded.split(" ", 2)
    rendering = RootRendering.model_validate_json(raw)
    if rendering.columns is None:
        columns = tuple(with_default_enrichment(None, roles=frame.table.column_names) or ())
        rendering = rendering.model_copy(update={"columns": columns})
    # A party field in mint options expands to one physical column per party role.
    names = set(frame.table.column_names)
    party_roles = {name for name in names if is_party_role(name)}
    required = {
        physical
        for column in rendering.columns or ()
        for physical in (
            [f"{role}_{column}" for role in party_roles]
            if column in TABLE_WIDE_ENRICHMENTS
            else [column]
        )
    }
    if missing := required - names:
        raise ValueError(f"Missing recorded columns for {spec_id} {version}: {sorted(missing)}")
    return spec_id, version, json.dumps(mint_options(rendering), sort_keys=True)


def _door_answer(outcome: Any) -> dict[str, Any]:
    return {
        "status": outcome.status_code,
        "body": json.loads(outcome.body),
        "retry_after": outcome.headers.get("retry-after"),
    }


def _read(entry: dict[str, Any], *, stores: Stores) -> dict[str, Any]:
    """The answer to a recorded GET. See the module docstring."""
    path = entry["path"]
    reads = DerivedReads(
        snapshot_reader=stores.snapshot_reader,
        version_writer=stores.version_writer,
        artifact_store=stores.artifact_store,
        recipe_reader=stores.recipe_store,
        facts_stamp=derived_facts_stamp(serving_facts_stamp(get_index())),
        now=lambda: stores.now,
        frame1_max_bytes=DatasetsBuildSettings().frame1_decode_max_bytes,
    )
    try:
        if derived := _DERIVED.fullmatch(path):
            spec_id, content_version, file = derived.groups()
            if file:
                rendered = render_derived_file(
                    locate_derived_frame(
                        spec_id=spec_id, content_version=content_version, reads=reads
                    ),
                    options=selector_options(parse_qsl(entry["query"])),
                    reads=reads,
                    site=_SITE,
                    code_index=get_index(),
                )
                content = base64.b64encode(rendered.data).decode()
                return {"status": 200, "content": content, "retry_after": None}
            facts = read_derived_manifest(
                spec_id=spec_id,
                content_version=content_version,
                reads=reads,
                site=_SITE,
                serving_policy=overlapping_reporters(get_index()),
            )
            body = DerivedManifest.model_validate(manifest_body(facts)).model_dump(mode="json")
        elif recipe := _RECIPE.fullmatch(path):
            spec_id, content_version = recipe.groups()
            body = _read_recipe(
                spec_id=spec_id, content_version=content_version, recipe_store=stores.recipe_store
            )
        elif replay := _REPLAY.fullmatch(path):
            body = _read_replay(
                replay_key=replay.group(1), recipe_store=stores.recipe_store
            ).model_dump(mode="json")
        else:
            raise SystemExit(f"no door answers GET {path}")
    except Exception as exc:
        return _problem(exc)
    return {"status": 200, "body": body, "retry_after": None}


def _problem(exc: Exception) -> dict[str, Any]:
    """The problem document a door answers `exc` with, at the status the code registry
    maps; `exc` is raised again when no code maps it."""
    spec = classify_datasets_refusal(exc)
    if spec is None:
        raise exc
    problem = {"code": spec.code, "retryable": spec.retryable, "detail": spec.detail or str(exc)}
    return {"status": spec.status, "body": problem, "retry_after": None}


def _answer(entry: dict[str, Any], *, source: RootSource, stores: Stores) -> dict[str, Any]:
    if entry.get("method") == "GET":
        return _read(entry, stores=stores)
    body = entry["body"]
    try:
        if entry["path"].endswith("/anchor"):
            anchor, roots = run_anchor(
                AnchorRequest.model_validate(body), source=source, bounds=_BOUNDS
            )
            answer = AnchorAnswer(
                period=anchor.period,
                rule=anchor.rule,
                left_out=[
                    LeftOutSeriesBody(root=series.root, coordinates=dict(series.coordinates))
                    for series in anchor.left_out
                ],
                roots=[root.dataset.model_dump() for root in roots],
            ).model_dump(mode="json")
        else:
            request = AnalysisRequest.model_validate(body)
            result = run_analysis(request, source=source, stores=stores.analysis(), bounds=_BOUNDS)
            answer = AnalysisReady.model_validate(result.body()).model_dump(mode="json")
    except AnalysisPending as pending:
        return _door_answer(pending_response(pending))
    except _REFUSED as refused:
        return _door_answer(refused_response(refused))
    except (AnalysisRecipeInvalid, AnalysisStoreDiverges) as faulted:
        # The door answers 500 `internal_error` when the store refuses what the run built.
        return _problem(faulted)
    return {"status": 200, "body": answer, "retry_after": None}


def main() -> None:
    """Answer under the graph release dfo-apis' own suite serves (`tests/conftest.py`):
    the code index every call reads is the bound release's."""
    with tempfile.TemporaryDirectory(prefix="session-graph-release-") as release_dir:
        os.environ.setdefault("DFO_PUBLIC_SITE_URL", "https://site.example")
        os.environ[URI_ENV_VAR] = (Path(release_dir) / "releases").as_uri()
        build_session_release(os.environ[URI_ENV_VAR])
        with bound_served_release(get_release_service()):
            _answer_all()


def _answer_all() -> None:
    requests = json.loads(Path(sys.argv[1]).read_text())
    rendered: dict[_Rendered, Frame] = {}
    for entry in requests.values():
        for recorded, data in entry["frames"].items():
            frame = read_canonical_frame(base64.b64decode(data))
            key = _rendered_key(recorded, frame)
            if key in rendered and not rendered[key].table.equals(frame.table):
                raise ValueError(f"Conflicting recorded frames for {key}")
            rendered[key] = frame
    stores = Stores()
    source = _RenderedRoots(rendered=rendered, stores=stores)
    # A GET reads what the calls stored, so it is answered after every call.
    ordered = sorted(
        requests.items(),
        key=lambda item: (item[1].get("method") == "GET", item[1]["round"], item[0]),
    )
    replies = {key: _answer(entry, source=source, stores=stores) for key, entry in ordered}
    Path(sys.argv[2]).write_text(json.dumps(replies, indent=1))
    refused = sum(reply["status"] != 200 for reply in replies.values())
    print(f"{len(replies)} answered, {refused} refused")


if __name__ == "__main__":
    main()
