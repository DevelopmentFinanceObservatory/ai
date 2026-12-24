"""The facts of the `/v2` frames a call reads, as `compile_derive` takes them (`SourceFrame`).

`read_source` reads them from dfo-apis: the dataset's definition, the version's facts and,
for a base dataset, the version's rows, whose role columns and one unit its definition may not
state. A derived dataset is read through its inputs, down to the base datasets. Neither a
version nor a definition changes, so each source is read once in a process (`DerivedApis`),
and the one a call derives is kept when it is built.

`derived_apis_holder` holds the process's client, which the service's lifespan closes.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx2
from common.apis.auth import apis_auth_provider
from common.apis.client import LiveApisClient
from common.apis.derive import DerivedVersion, derived_rows
from common.apis.versions import (
    AnswerUnusable,
    post_version_request,
    read_version,
    version_answered,
    wait_s,
)
from common.service.call_limit import CallDeadline
from common.service.holder import Holder

from analysis_mcp.derive.compile import SourceFrame
from analysis_mcp.derive.lines import base_lines, column_word, derived_lines
from analysis_mcp.settings import Settings

# The most sources a process keeps, the ones read last.
_MAX_SOURCES = 512


@dataclass(frozen=True, slots=True, kw_only=True)
class Source:
    """A version a call reads. `columns` names the frame column of each word its lines use,
    and `open_roles` the roles its definition opens, as the definition names them."""

    frame: SourceFrame
    columns: Mapping[str, str]
    open_roles: tuple[str, ...] = ()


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
        source = await _base(
            apis, dataset_id, version_id, definition, facts=facts, deadline=deadline
        )
    apis.keep(source)
    return source


async def _base(
    apis: DerivedApis,
    dataset_id: str,
    version_id: str,
    definition: Mapping[str, Any],
    *,
    facts: Mapping[str, Any],
    deadline: CallDeadline,
) -> Source:
    version = DerivedVersion(
        dataset_id=dataset_id,
        version_id=version_id,
        inputs=(),
        warnings=(),
        members_left_out=(),
        resolved_periods=None,
        facts=facts,
    )
    async with derived_rows(
        apis.client, version, max_rows=apis.max_rows, deadline=deadline, storage=apis.storage
    ) as rows:
        columns, unit = rows.keys, rows.unit
    return Source(
        frame=SourceFrame(
            dataset_id=dataset_id,
            version_id=version_id,
            lines=base_lines(definition, columns=columns, unit=unit),
        ),
        columns=columns_by_word(columns),
        open_roles=tuple(definition.get("open_roles") or ()),
    )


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
    read = await asyncio.gather(
        *(
            read_source(apis, _dataset_of(inputs[name]), str(built[name]), deadline=deadline)
            for name in names
        )
    )
    sources = dict(zip(names, read, strict=True))
    return Source(
        frame=SourceFrame(
            dataset_id=dataset_id,
            version_id=version_id,
            lines=derived_lines(
                definition, {name: source.frame.lines for name, source in sources.items()}
            ),
            depth=1 + max(source.frame.depth for source in read),
        ),
        columns={word: name for source in read for word, name in source.columns.items()},
    )


def _dataset_of(bound: object) -> str:
    """The dataset an input names: its bare id, or the `dataset` of one fixed to a version."""
    named = bound.get("dataset") if isinstance(bound, Mapping) else bound
    if not isinstance(named, str):
        raise AnswerUnusable("an input of the derived dataset names no dataset")
    return named


def columns_by_word(columns: tuple[str, ...]) -> dict[str, str]:
    """The frame column each word of a definition stands for."""
    return {column_word(column): column for column in columns}
