"""The facts of the `/v2` frames a call reads, as `compile_derive` takes them (`SourceFrame`).

`read_source` reads them from dfo-apis: what the dataset states of itself as an input, and the
version's facts, which name its role columns (`dimensions`) and its unit. No row is read, so a call can start
from a dataset of any size. Neither a version nor a definition changes, so each source is read
once in a process (`DerivedApis`), and the one a call derives is kept when it is built.

`derived_apis_holder` holds the process's client, which the service's lifespan closes.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Collection, Coroutine, Iterable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass, field, replace
from typing import Any

import httpx2
from common.apis.auth import apis_auth_provider
from common.apis.client import LiveApisClient
from common.apis.derive import DATASETS_ROUTE, DerivedRows, DerivedVersion, derived_rows
from common.apis.edit import DatasetEdit, EditSet
from common.apis.errors import ApisCallError
from common.apis.versions import (
    AnswerUnusable,
    json_object,
    post_version_request,
    read_version,
    version_answered,
    wait_s,
)
from common.service.call_limit import CallDeadline
from common.service.holder import Holder
from dfo_analysis_engine.definition.as_input import read_as_input
from dfo_analysis_engine.definition.lines import FLOW_PARTIES, column_word
from dfo_frame_grammar.grammar import (
    ComposedUnit,
    StatVarPart,
    UnitCell,
    UnitPart,
    UnitRequest,
)

from analysis_mcp.derive.compile import MAX_DEPTH, Definition, SourceFrame
from analysis_mcp.derive.lines import NotAnInputError, dataset_rows, input_facts
from analysis_mcp.settings import Settings

# The most sources a process keeps, the ones read last.
_MAX_SOURCES = 512
# The most rows of a result whose rows a process keeps too: a Studio turn runs a calculation while
# its plan waits for approval, and again once approved.
_MAX_KEPT_ROWS = 50


@dataclass(frozen=True, slots=True, kw_only=True)
class Source:
    """A version a call reads. `columns` names the frame column of each word its lines use, and
    `open_roles` the roles its definition opens, as the definition names them, `None` where the
    dataset has no public definition. `edited` says that
    the dataset is an edit of the one the call names (`opened`), and its frame's version is that
    one's."""

    frame: SourceFrame
    columns: Mapping[str, str]
    open_roles: tuple[str, ...] | None = ()
    edited: bool = False
    exact: bool = False


@dataclass(kw_only=True)
class DerivedApis:
    """The process's client of dfo-apis' `/v2` datasets and the sources it has read.
    `storage` replaces the network for the file store's GETs."""

    client: LiveApisClient
    max_rows: int
    timeout_s: float
    storage: httpx2.AsyncBaseTransport | None = None
    _sources: OrderedDict[tuple[str, str], Source] = field(default_factory=OrderedDict)
    _rows: OrderedDict[tuple[str, str], DerivedRows] = field(default_factory=OrderedDict)

    def held(self, dataset_id: str, version_id: str) -> Source | None:
        source = self._sources.get((dataset_id, version_id))
        if source is not None:
            self._sources.move_to_end((dataset_id, version_id))
        return source

    def keep(self, source: Source) -> None:
        pair = (source.frame.dataset_id, source.frame.version_id)
        self._sources[pair] = source
        self._sources.move_to_end(pair)
        while len(self._sources) > _MAX_SOURCES:
            self._sources.popitem(last=False)

    def rows_of(
        self, version: DerivedVersion, *, deadline: CallDeadline
    ) -> AbstractAsyncContextManager[DerivedRows]:
        """The rows of `version`, the ones a call of this process read where they are kept."""
        if (kept := self._rows.get((version.dataset_id, version.version_id))) is not None:
            return nullcontext(kept)
        return derived_rows(
            self.client,
            version,
            max_rows=self.max_rows,
            deadline=deadline,
            storage=self.storage,
        )

    def keep_rows(self, version: DerivedVersion, rows: DerivedRows) -> None:
        if rows.frame.num_rows > _MAX_KEPT_ROWS:
            return
        self._rows[version.dataset_id, version.version_id] = rows
        while len(self._rows) > _MAX_SOURCES:
            self._rows.popitem(last=False)

    async def aclose(self) -> None:
        await self.client.aclose()


def _default_apis() -> DerivedApis:
    # Read afresh, as `analysis_mcp.runner.derived.runner_holder` reads it.
    settings = Settings()
    principal = settings.dfo_caller_principal
    live = settings.live_refresh_principal
    return DerivedApis(
        client=LiveApisClient(
            base_url=settings.dfo_apis_url,
            caller_principal=None if principal is None else principal.get_secret_value(),
            live_refresh_principal=None if live is None else live.get_secret_value(),
            auth=apis_auth_provider(base_url=settings.dfo_apis_url),
        ),
        max_rows=settings.max_frame_rows,
        timeout_s=settings.analysis_runner_timeout_s,
    )


derived_apis_holder: Holder[DerivedApis] = Holder(default_factory=_default_apis)


async def read_latest(
    apis: DerivedApis, dataset: Mapping[str, Any], *, deadline: CallDeadline
) -> Source:
    """The latest version of `dataset`, as `GET /v2/datasets/{id}` serves it, built first when
    dfo-apis holds none.

    Raises:
        NotAnInputError: No calculation can read the dataset.
        VersionUnread: The version could not be read.
        ApisCallError: dfo-apis refused a call.
    """
    input_facts(dataset)
    dataset_id = dataset["id"]
    response = await post_version_request(
        apis.client, dataset_id, wait=wait_s(deadline), deadline=deadline
    )
    facts = await version_answered(apis.client, response, deadline=deadline)
    version_id = str(facts["id"])
    if (held := apis.held(dataset_id, version_id)) is not None:
        return held
    return await _source(apis, dataset, version_id, facts=facts, deadline=deadline)


async def read_source(
    apis: DerivedApis,
    dataset_id: str,
    version_id: str,
    *,
    deadline: CallDeadline,
    exact: bool = False,
) -> Source:
    """The version `version_id` of `dataset_id`, the dataset and the version's facts read at once.
    Raises as `read_latest` does."""
    if not exact and (held := apis.held(dataset_id, version_id)) is not None:
        return held
    dataset, facts = await together(
        [
            apis.client.read_dataset(dataset_id=dataset_id, follow_redirects=not exact),
            read_version(
                apis.client, dataset_id, version_id, deadline=deadline, allow_redirect=not exact
            ),
        ]
    )
    # The id may be an earlier one that the dataset's own id replaces.
    dataset = {**dataset, "id": dataset_id}
    return await _source(apis, dataset, version_id, facts=facts, deadline=deadline, exact=exact)


async def _source(
    apis: DerivedApis,
    dataset: Mapping[str, Any],
    version_id: str,
    *,
    facts: Mapping[str, Any],
    deadline: CallDeadline,
    exact: bool = False,
) -> Source:
    """The version of `facts`, kept for the process."""
    definition = dataset.get("definition")
    stated, columns = input_facts(dataset), _role_columns(facts)
    depth, lines = stated["depth"], read_as_input(stated)
    source = Source(
        frame=SourceFrame(
            dataset_id=dataset["id"],
            version_id=version_id,
            lines=lines,
            rows=dataset_rows(lines, columns=columns, unit=_unit(facts.get("unit"))),
            depth=depth,
            definition=await _written_out(
                apis, _stated(dataset), facts, deadline=deadline, exact=exact
            )
            if depth >= MAX_DEPTH and not exact
            else None,
        ),
        columns=columns_by_word(columns),
        open_roles=None if definition is None else tuple(definition.get("open_roles") or ()),
        exact=exact,
    )
    if not exact:
        apis.keep(source)
    return source


class NotOpenedError(Exception):
    """dfo-apis refused to open a role, for the `reason` it gives."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


async def opened(
    apis: DerivedApis, source: Source, words: Collection[str], *, deadline: CallDeadline
) -> Source | None:
    """The base dataset `source` with the roles `words` open too, so that a step can name them.
    The edit is stored and not built, since the calculation over it builds it. `None` where no
    edit opens them.

    Raises:
        NotOpenedError: dfo-apis refused the edit.
        NotAnInputError: No calculation can read the edited dataset.
        ApisCallError: dfo-apis answered neither the edit nor a refusal of it.
        AnswerUnusable: The answer is no dataset.
    """
    if source.exact or source.frame.depth or not FLOW_PARTIES.issuperset(words):
        return None
    if source.open_roles is None:
        # The edit states every open role, and which ones are open already is not known.
        return None
    roles = [*source.open_roles, *sorted(words)]
    edit = DatasetEdit(base=source.frame.dataset_id, set=EditSet(open_roles=roles))
    try:
        response = await apis.client.request(
            "POST", DATASETS_ROUTE, route=DATASETS_ROUTE, json=edit.body(), deadline=deadline
        )
    except ApisCallError as refused:
        if refused.status in _EDIT_REFUSED:
            reason = refused.detail or refused.code or f"dfo-apis answered {refused.status}"
            raise NotOpenedError(reason) from refused
        raise
    dataset = json_object(response, what="edited dataset")
    dataset_id, definition = dataset.get("id"), dataset.get("definition")
    if not isinstance(dataset_id, str) or not isinstance(definition, dict):
        raise AnswerUnusable("the edited dataset states no id or no definition")
    lines = read_as_input(input_facts(dataset))
    rows = dataset_rows(lines, columns=source.columns.values(), unit=source.frame.rows.unit)
    return replace(
        source,
        frame=replace(source.frame, dataset_id=dataset_id, lines=lines, rows=rows),
        open_roles=tuple(definition.get("open_roles") or ()),
        edited=True,
    )


# The statuses of a refusal of the edit itself.
_EDIT_REFUSED = frozenset({400, 409, 422})


def _role_columns(facts: Mapping[str, Any]) -> tuple[str, ...]:
    """The role columns of a version's frame, which its `dimensions` name. A derived version with
    no row states none. A row of its `preview` has members that are no column, such as the two
    amounts of a share."""
    stated = facts.get("dimensions") or ()
    return tuple(entry["name"] for entry in stated if entry["name"] != "years")


def _unit(stated: Mapping[str, Any] | None) -> UnitCell | None:
    """The unit a version's facts state, as a frame's cell. `None` where they state none."""
    if stated is None:
        return None
    if "numerator" in stated:
        return ComposedUnit(
            numerator=_side(stated["numerator"]), denominator=_side(stated["denominator"])
        )
    if "ref" in stated:
        return stated["ref"]
    if "currency" in stated and "prices" in stated:
        return UnitRequest(stated["currency"], stated["prices"], stated.get("base_year"))
    return None


def _side(stated: Mapping[str, Any]) -> UnitPart:
    """One side of a ratio's unit: a unit, or the variable it counts, which the facts name by its
    bare id."""
    side = StatVarPart(f"dcid:{stated['stat_var']}") if "stat_var" in stated else _unit(stated)
    if side is None or isinstance(side, ComposedUnit):
        raise AnswerUnusable("a side of the version's unit names neither a unit nor a variable")
    return side


def _stated(dataset: Mapping[str, Any]) -> Mapping[str, Any]:
    if (definition := dataset.get("definition")) is None:
        raise NotAnInputError(str(dataset["id"]))
    return definition


async def _written_out(
    apis: DerivedApis,
    definition: Mapping[str, Any],
    facts: Mapping[str, Any],
    *,
    deadline: CallDeadline,
    exact: bool,
) -> Definition | None:
    """The steps of the derived `definition` over the frame of each input, at the version that
    `facts` was built from. `None` where it fixes an input's version."""
    inputs, built = definition["inputs"], facts.get("inputs")
    if not isinstance(built, Mapping) or built.keys() != inputs.keys():
        raise AnswerUnusable("the derived dataset does not name the version of each input")
    if any(isinstance(bound, Mapping) for bound in inputs.values()):
        return None
    read = await together(
        read_source(apis, dataset_id, str(built[name]), deadline=deadline, exact=exact)
        for name, dataset_id in inputs.items()
    )
    frames = {name: source.frame for name, source in zip(inputs, read, strict=True)}
    return Definition(inputs=frames, steps=definition["steps"])


async def stated_by(apis: DerivedApis, dataset_id: str) -> dict[str, str | None]:
    """Each column of the data behind `dataset_id`, with the base dataset whose definition states
    it, the first of several, or `None` where none does."""
    dataset = await apis.client.read_dataset(dataset_id=dataset_id)
    inputs = (dataset.get("definition") or {}).get("inputs")
    if inputs is None:
        return {
            column["name"]: dataset_id if column["state"] in ("key", "single") else None
            for column in input_facts(dataset)["columns"]
        }
    behind: dict[str, str | None] = {}
    for each in await together(stated_by(apis, _dataset_of(bound)) for bound in inputs.values()):
        behind = each | {word: base for word, base in behind.items() if base is not None}
    return behind


def definition_at(
    depth: int, *, inputs: Mapping[str, SourceFrame], steps: Sequence[Mapping[str, Any]]
) -> Definition | None:
    """The definition a frame at `depth` is read with: `steps` over `inputs` for one that nests
    too deep to be an input, and `None` for any other."""
    return Definition(inputs=inputs, steps=steps) if depth >= MAX_DEPTH else None


def columns_of(sources: Iterable[Source]) -> dict[str, str]:
    """The frame column of each word of `sources`."""
    return {word: name for source in sources for word, name in source.columns.items()}


async def together[T](reads: Iterable[Coroutine[Any, Any, T]]) -> list[T]:
    """The results of `reads`, made at once and in their order. The first failure ends the
    others and is raised as itself."""
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(read) for read in reads]
    except ExceptionGroup as failed:
        raise failed.exceptions[0] from None
    return [task.result() for task in tasks]


def _dataset_of(bound: object) -> str:
    """The dataset an input names: its bare id, or the `dataset` of one fixed to a version."""
    named = bound.get("dataset") if isinstance(bound, Mapping) else bound
    if not isinstance(named, str):
        raise AnswerUnusable("an input of the derived dataset names no dataset")
    return named


def columns_by_word(columns: tuple[str, ...]) -> dict[str, str]:
    """The frame column each word of a definition stands for."""
    return {column_word(column): column for column in columns}
