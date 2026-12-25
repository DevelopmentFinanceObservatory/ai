"""The facts of the `/v2` frames a call reads, as `compile_derive` takes them (`SourceFrame`).

`read_source` reads them from dfo-apis: the dataset's definition and the version's facts,
which name the role columns and the unit its definition may leave out. No row is read, so a
call can start from a dataset of any size. A derived dataset is read through its inputs, down
to the base datasets. Neither a version nor a definition changes, so each source is read once
in a process (`DerivedApis`), and the one a call derives is kept when it is built.

`derived_apis_holder` holds the process's client, which the service's lifespan closes.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Collection, Coroutine, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import httpx2
from common.apis.auth import apis_auth_provider
from common.apis.client import LiveApisClient
from common.apis.derive import DATASETS_ROUTE, reporters_summed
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

from analysis_mcp.derive.compile import MAX_DEPTH, Definition, SourceFrame
from analysis_mcp.derive.lines import PARTIES, base_lines, column_word, derived_lines
from analysis_mcp.settings import Settings

# The most sources a process keeps, the ones read last.
_MAX_SOURCES = 512


@dataclass(frozen=True, slots=True, kw_only=True)
class Source:
    """A version a call reads. `columns` names the frame column of each word its lines use,
    and of each one the data behind a derived version has, and `open_roles` the roles its definition opens, as the definition names them. `reporters`
    holds the warning of a total over it (`common.apis.derive.reporters_summed`), and `summed`
    says that its own values are such totals. `named` is, for each side of the flow that a base
    dataset behind it states, bound or open, that dataset's id. `edited` says that the dataset is an edit of the
    one the call names (`opened`), and its frame's version is that one's."""

    frame: SourceFrame
    columns: Mapping[str, str]
    open_roles: tuple[str, ...] = ()
    reporters: tuple[Mapping[str, str], ...] = ()
    summed: bool = False
    named: Mapping[str, str] = field(default_factory=dict)
    edited: bool = False


@dataclass(kw_only=True)
class DerivedApis:
    """The process's client of dfo-apis' `/v2` datasets and the sources it has read.
    `storage` replaces the network for the file store's GETs."""

    client: LiveApisClient
    max_rows: int
    timeout_s: float
    storage: httpx2.AsyncBaseTransport | None = None
    _sources: OrderedDict[tuple[str, str], Source] = field(default_factory=OrderedDict)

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

    async def aclose(self) -> None:
        await self.client.aclose()


def _default_apis() -> DerivedApis:
    # Read afresh, as `analysis_mcp.runner.derived.runner_holder` reads it.
    settings = Settings()
    principal = settings.dfo_caller_principal
    return DerivedApis(
        client=LiveApisClient(
            base_url=settings.dfo_apis_url,
            caller_principal=None if principal is None else principal.get_secret_value(),
            auth=apis_auth_provider(base_url=settings.dfo_apis_url),
        ),
        max_rows=settings.max_frame_rows,
        timeout_s=settings.analysis_runner_timeout_s,
    )


derived_apis_holder: Holder[DerivedApis] = Holder(default_factory=_default_apis)


async def read_latest(apis: DerivedApis, dataset_id: str, *, deadline: CallDeadline) -> Source:
    """The latest version of `dataset_id`, built first when dfo-apis holds none.

    Raises:
        VersionUnread: The version could not be read.
        ApisCallError: dfo-apis refused a call.
    """
    response = await post_version_request(
        apis.client, dataset_id, wait=wait_s(deadline), deadline=deadline
    )
    facts = await version_answered(apis.client, response, deadline=deadline)
    return await read_source(apis, dataset_id, str(facts["id"]), deadline=deadline, facts=facts)


async def read_source(
    apis: DerivedApis,
    dataset_id: str,
    version_id: str,
    *,
    deadline: CallDeadline,
    facts: Mapping[str, Any] | None = None,
) -> Source:
    """The version `version_id` of `dataset_id`, whose `facts` are read unless given. Raises
    as `read_latest` does."""
    if (held := apis.held(dataset_id, version_id)) is not None:
        return held
    definition = await apis.client.read_dataset_definition(dataset_id=dataset_id)
    if facts is None:
        facts = await read_version(apis.client, dataset_id, version_id, deadline=deadline)
    if "steps" in definition:
        source = await _derived(
            apis, dataset_id, version_id, definition, facts=facts, deadline=deadline
        )
    else:
        source = _base(dataset_id, version_id, definition, facts=facts)
    apis.keep(source)
    return source


def _base(
    dataset_id: str, version_id: str, definition: Mapping[str, Any], *, facts: Mapping[str, Any]
) -> Source:
    columns = _role_columns(facts)
    # A conversion the definition states is the unit, whatever the source's own one is.
    unit = None if definition.get("unit") else _served_unit(facts)
    lines = base_lines(definition, columns=columns, unit=unit)
    return Source(
        frame=SourceFrame(
            dataset_id=dataset_id,
            version_id=version_id,
            lines=lines,
        ),
        columns=columns_by_word(columns),
        named=dict.fromkeys(PARTIES & lines.names, dataset_id),
        open_roles=tuple(definition.get("open_roles") or ()),
        reporters=tuple(reporters_summed(definition)),
    )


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
        ApisCallError: dfo-apis answered neither the edit nor a refusal of it.
        AnswerUnusable: The answer is no dataset.
    """
    if not source.frame.lines.base or not PARTIES.issuperset(words):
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
    lines = base_lines(definition, columns=source.columns.values(), unit=source.frame.lines.unit)
    return replace(
        source,
        frame=replace(source.frame, dataset_id=dataset_id, lines=lines),
        open_roles=tuple(definition.get("open_roles") or ()),
        named=dict.fromkeys(PARTIES & lines.names, dataset_id),
        edited=True,
    )


# The statuses of a refusal of the edit itself.
_EDIT_REFUSED = frozenset({400, 409, 422})

# The members of a preview row that are no role column.
_PREVIEW_VALUES = frozenset({"period", "value", "variable"})


def _role_columns(facts: Mapping[str, Any]) -> tuple[str, ...]:
    """The role columns of a version's frame: every preview row states each of them, and
    `dimensions` those of a version with no preview."""
    preview, dimensions = facts.get("preview"), facts.get("dimensions")
    if preview:
        return tuple(name for name in preview[0] if name not in _PREVIEW_VALUES)
    if preview is None and dimensions is None:
        raise AnswerUnusable("the version states neither a preview nor its dimensions")
    return tuple(entry["name"] for entry in dimensions or () if entry["name"] != "years")


def _served_unit(facts: Mapping[str, Any]) -> str | None:
    """The one unit of a version's values by its id, `None` where its series differ in unit or
    it states none."""
    if len({entry.get("unit") for entry in facts.get("series") or ()}) > 1:
        return None
    chosen = (facts.get("trace") or {}).get("facets") or ()
    return next((facet.get("ref") for facet in chosen if facet.get("axis") == "unit"), None)


async def _derived(
    apis: DerivedApis,
    dataset_id: str,
    version_id: str,
    definition: Mapping[str, Any],
    *,
    facts: Mapping[str, Any],
    deadline: CallDeadline,
) -> Source:
    built = facts.get("inputs")
    inputs = definition.get("inputs")
    if (
        not isinstance(built, Mapping)
        or not isinstance(inputs, Mapping)
        or built.keys() != (inputs.keys())
    ):
        raise AnswerUnusable("the derived dataset does not name the version of each input")
    names = list(inputs)
    read = await together(
        read_source(apis, _dataset_of(inputs[name]), str(built[name]), deadline=deadline)
        for name in names
    )
    sources = dict(zip(names, read, strict=True))
    depth = 1 + max(source.frame.depth for source in read)
    fixed = any(isinstance(bound, Mapping) for bound in inputs.values())
    return Source(
        frame=SourceFrame(
            dataset_id=dataset_id,
            version_id=version_id,
            lines=derived_lines(
                definition, {name: source.frame.lines for name, source in sources.items()}
            ),
            depth=depth,
            definition=None
            if fixed
            else definition_at(
                depth,
                inputs={name: source.frame for name, source in sources.items()},
                steps=definition["steps"],
            ),
        ),
        columns=columns_of(read),
        reporters=reporters_of(read),
        named=named_of(read),
        summed=sums_reporters(definition["steps"], read),
    )


def definition_at(
    depth: int, *, inputs: Mapping[str, SourceFrame], steps: Sequence[Mapping[str, Any]]
) -> Definition | None:
    """The definition a frame at `depth` is read with: `steps` over `inputs` for one that nests
    too deep to be an input, and `None` for any other."""
    return Definition(inputs=inputs, steps=steps) if depth >= MAX_DEPTH else None


def columns_of(sources: Iterable[Source]) -> dict[str, str]:
    """The frame column of each word of `sources`."""
    return {word: name for source in sources for word, name in source.columns.items()}


def named_of(sources: Iterable[Source]) -> dict[str, str]:
    """The base dataset that states each side of the flow `sources` name, the first of several."""
    named: dict[str, str] = {}
    for source in sources:
        named = {**source.named, **named}
    return named


def reporters_of(sources: Iterable[Source]) -> tuple[Mapping[str, str], ...]:
    """The first warning of a total over `sources`, which all say the same."""
    return next((source.reporters for source in sources if source.reporters), ())


def sums_reporters(steps: Iterable[Mapping[str, Any]], sources: Iterable[Source]) -> bool:
    """Whether `steps` over `sources` add up the accounts of several reporting organisations, or
    read values that do. A rank adds up the years of a line, which are one account's."""
    read = list(sources)
    adds = any(
        step["op"] in ("aggregate", "compare") and step["operation"] == "sum" for step in steps
    )
    return any(source.summed for source in read) or (adds and bool(reporters_of(read)))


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
