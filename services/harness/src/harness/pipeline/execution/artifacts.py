"""Reads the value a step was compiled to produce out of the tool's structured result, never from
the digest text. A result that lacks what its capability declares is an `ArtifactError` for the
run to stop on.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping

from common.materialisation.frame_ref import FrameRef
from common.mcp.meta_keys import (
    CARRIED_COLUMNS_META_KEY,
    DIGEST_LIST_LINES_META_KEY,
    LATEST_YEAR_META_KEY,
)
from dfo_analysis_engine.vocabulary.place_type import enrichment_columns
from dfo_frame_grammar.grammar import FrameError, normalize_role_keys
from pydantic import ValidationError

from harness.pipeline.execution.outcomes import (
    AnalysisWarning,
    ListLines,
    SummedRead,
    unique_warnings,
)
from harness.pipeline.surface.capabilities import Extract
from harness.pipeline.surface.frame_columns import FrameColumns, frame_columns
from harness.pipeline.surface.retrieved import Retrieved, RetrievedError, parse_retrieved

logger = logging.getLogger(__name__)


class ArtifactError(ValueError):
    """The structured result does not carry the value its capability declares."""


def extract_frame_ref(
    extract: Extract, structured_content: Mapping[str, object] | None
) -> FrameRef:
    """The frame reference later steps read.

    A frame that has the places' types is held under a pair other than the one dfo-apis serves the
    version under, which is `Retrieved.version_ref`.

    Raises:
        ArtifactError: If the content is missing, is not what the extractor
            reads, or names a pair that is not a valid `FrameRef`.
    """
    if structured_content is None:
        raise ArtifactError("the tool returned no structured content")
    if extract is Extract.FRAME_REF_FROM_MANIFEST:
        return read_retrieval(structured_content).frame_ref
    try:
        if extract is Extract.FRAME_REF_PAIR:
            return FrameRef.model_validate(
                {
                    key: structured_content.get(key)
                    for key in ("spec_id", "content_version")
                    if key in structured_content
                }
            )
    except ValidationError as exc:
        raise ArtifactError(f"the result does not carry a valid frame reference: {exc}") from exc
    raise ArtifactError(f"{extract.value!r} does not yield a frame reference")


def read_retrieval(structured_content: Mapping[str, object]) -> Retrieved:
    """Raises:
    ArtifactError: If the content is not a version result.
    """
    try:
        return parse_retrieved(structured_content)
    except RetrievedError as exc:
        raise ArtifactError(str(exc)) from exc


def declared_shape(
    structured_content: Mapping[str, object] | None,
) -> tuple[int | None, tuple[str, ...] | None, int | None]:
    """`(rows, role_keys, stat_var_count)` as a successful call declared them, each `None` where the
    content has none: `get_data` declares no `rows`, and a verb result too large to state has
    `role_keys: null`.

    The role keys are the column names every later step binds to, so a list the frame grammar
    refuses (a reserved name, or two keys equal after NFC normalisation) is an error.

    Raises:
        ArtifactError: If the declared `role_keys` are not valid role columns.
    """
    if structured_content is None:
        return None, None, None
    rows = structured_content.get("rows")
    role_keys = structured_content.get("role_keys")
    stat_var_count = structured_content.get("stat_var_count")
    keys = tuple(str(key) for key in role_keys) if isinstance(role_keys, list | tuple) else None
    if keys is not None:
        try:
            normalize_role_keys(keys)
        except FrameError as exc:
            raise ArtifactError(
                f"the result declares role keys {list(keys)!r} that are not valid role "
                f"columns: {exc}"
            ) from exc
    return (
        rows if isinstance(rows, int) else None,
        keys,
        stat_var_count if isinstance(stat_var_count, int) else None,
    )


def declared_carried_columns(meta: Mapping[str, object] | None) -> frozenset[str]:
    """The role columns a result's `meta` says tell none of its rows apart. Empty when it names none
    or is malformed, and the role keys then stand as declared.
    """
    declared = (meta or {}).get(CARRIED_COLUMNS_META_KEY)
    if not isinstance(declared, list) or not all(isinstance(name, str) for name in declared):
        return frozenset()
    return frozenset(declared)


def holds_the_keys(
    role_keys: tuple[str, ...], expected: tuple[str, ...], meta: Mapping[str, object] | None
) -> bool:
    """Whether the declared `role_keys` are the `expected` ones, beside any that `meta` says tell
    none of the rows apart, such as the recipient on every row of a ranking of Kenya's donors.

    A result may also lack every column that describes a place or party `expected` names: `get_data`
    adds them to a frame, and dfo-apis stores none of them on a calculated version. A result that
    keeps some of them and lacks others is refused.
    """
    carried = declared_carried_columns(meta) - set(expected)
    held = tuple(key for key in role_keys if key not in carried)
    described = {column for key in expected for column in enrichment_columns(key)}
    return held in (expected, tuple(key for key in expected if key not in described))


def declared_dropped_key_counts(
    structured_content: Mapping[str, object] | None,
) -> tuple[int, int]:
    """How many keys of its first and of its second input a call declared it left out of its result,
    0 for a count the content lacks or that is not a count.
    """
    content = structured_content or {}

    def count(member: str) -> int:
        value = content.get(member)
        if isinstance(value, bool) or not isinstance(value, int):
            return 0
        return max(value, 0)

    return count("dropped_key_count"), count("right_dropped_key_count")


def declared_ranked_before_limit(structured_content: Mapping[str, object] | None) -> int | None:
    """How many entries a `rank` call ranked before its `limit` cut them. `None` for a call with no
    limit, which declares none.
    """
    count = (structured_content or {}).get("ranked_before_limit")
    if isinstance(count, bool) or not isinstance(count, int):
        return None
    return count


def declared_latest_year(meta: Mapping[str, object] | None) -> str | None:
    declared = (meta or {}).get(LATEST_YEAR_META_KEY)
    period = declared.get("period") if isinstance(declared, Mapping) else None
    if isinstance(period, str) and re.fullmatch(r"[0-9]{4}", period):
        return period
    return None


def declared_list_lines(
    meta: Mapping[str, object] | None, text: str, *, step_id: str, tool: str
) -> tuple[ListLines, ...] | None:
    """The runs of list lines in `text`, as `[start, end)` indexes into `text.splitlines()`, in
    order and not overlapping.

    `()` means the digest has no list lines. `None` means the result declares none, as a version 1
    analysis does, or something malformed, and a hand-back then keeps the digest's leading lines.
    """
    declared = (meta or {}).get(DIGEST_LIST_LINES_META_KEY)
    if declared is None:
        return None
    count = len(text.splitlines())
    runs: list[ListLines] = []
    for run in declared if isinstance(declared, list) else [None]:
        start, end = run if isinstance(run, list | tuple) and len(run) == 2 else (None, None)
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or isinstance(start, bool)
            or isinstance(end, bool)
            or not (runs[-1][1] if runs else 0) <= start < end <= count
        ):
            logger.warning(
                "step %s (%s): the result's list lines %r are not ordered runs within its %d lines",
                step_id,
                tool,
                declared,
                count,
            )
            return None
        runs.append((start, end))
    return tuple(runs)


def declared_stat_vars_summed(
    structured_content: Mapping[str, object] | None,
) -> tuple[SummedRead, ...]:
    """The roots a call declared it read summed over several `StatVar`s. An entry `SummedRead` does
    not read is left out and logged, and its retrieval is then counted as retrieved.
    """
    entries = (structured_content or {}).get("stat_vars_summed")
    if not isinstance(entries, list | tuple):
        return ()
    reads: list[SummedRead] = []
    for entry in entries:
        try:
            reads.append(SummedRead.model_validate(entry))
        except ValidationError as exc:
            logger.warning("stat_vars_summed entry %r left out: %s", entry, exc)
    return tuple(reads)


def declared_warnings(
    structured_content: Mapping[str, object] | None,
) -> tuple[AnalysisWarning, ...]:
    """The warnings a call's answer raised, each once. A code this harness does not name is kept as
    sent. An entry `AnalysisWarning` does not read is left out and logged.
    """
    entries = (structured_content or {}).get("warnings")
    if not isinstance(entries, list | tuple):
        return ()
    warnings: list[AnalysisWarning] = []
    for entry in entries:
        try:
            warnings.append(AnalysisWarning.model_validate(entry))
        except ValidationError as exc:
            logger.warning("warnings entry %r left out: %s", entry, exc)
    return unique_warnings(warnings)


def retrieved_frame_columns(
    structured_content: Mapping[str, object], *, compiled: Iterable[str]
) -> FrameColumns | None:
    """Bind `compiled` to the columns of the frame `get_data`'s result names. `None` when the result
    has no `role_keys`, and the plan's spelling then stands.

    Raises:
        ArtifactError: If the content is not a version result, or its `role_keys`
            are not valid role columns.
    """
    _rows, role_keys, _stat_var_count = declared_shape(structured_content)
    if role_keys is None:
        return None
    return frame_columns(
        role_keys=role_keys,
        axis_by_column=read_retrieval(structured_content).axis_by_column,
        compiled=compiled,
    )
