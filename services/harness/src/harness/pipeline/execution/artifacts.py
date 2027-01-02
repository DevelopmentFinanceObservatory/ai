"""Reads the value a step was compiled to produce out of what the tool returned.

Each `ToolOutput` in the capability table names how its value is extracted
from a tool's structured result. The executor reads through here and never
through the digest text, and a result that does not carry what its capability
declares is an `ArtifactError` for the run to stop on.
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
    """Read a frame reference from `structured_content` the way `extract` says to.

    `get_data`'s result is a version result (`read_retrieval`), whose `frame_ref` names
    the pair the frame is held under, the reference later steps read. A frame that
    carries the places' types is held under a pair of its own
    (`common.materialisation.frame_name.frame_ref_for`), and `Retrieved.version_ref`
    names the pair dfo-apis serves the version under.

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
    """`get_data`'s structured result, read as the `Retrieved` it is.

    Raises:
        ArtifactError: If the content is not a version result.
    """
    try:
        return parse_retrieved(structured_content)
    except RetrievedError as exc:
        raise ArtifactError(str(exc)) from exc


def declared_shape(
    structured_content: Mapping[str, object] | None,
) -> tuple[int | None, tuple[str, ...] | None, int | None]:
    """`(rows, role_keys, stat_var_count)` as a successful call declared them
    in its own `structured_content` (`analysis_mcp.summary.result.VerbResult`'s wire
    fields), or `None` per field when the content carries none. `get_data`'s
    structured result is a version result (`Retrieved`), which declares no `rows`,
    with the frame's `role_keys` and `stat_var_count`; a verb result too large to state carries `role_keys: null`,
    the keys unknown; and any of the three can be individually absent from a
    malformed payload.

    Read positionally rather than through pydantic validation: a step whose
    capability declares no output schema (`get_data`) is expected to carry
    at most `role_keys` and `stat_var_count`, so this is a read, not a
    contract check. The contract check is `_surface_as_compiled`'s
    schema-hash comparison.

    The role keys come back as declared, in the declared order. They are the
    column names every later step binds to, so a list the frame grammar
    refuses (`normalize_role_keys`: a reserved column name, or two keys
    equal after NFC normalisation) is not a shape to read.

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
    """The role columns a result's `meta` says tell none of its rows apart
    (`CARRIED_COLUMNS_META_KEY`). Empty when it names none, or not a list of names, and the
    result's role keys then stand as declared."""
    declared = (meta or {}).get(CARRIED_COLUMNS_META_KEY)
    if not isinstance(declared, list) or not all(isinstance(name, str) for name in declared):
        return frozenset()
    return frozenset(declared)


def holds_the_keys(
    role_keys: tuple[str, ...], expected: tuple[str, ...], meta: Mapping[str, object] | None
) -> bool:
    """Whether the `role_keys` a result declares are the `expected` ones, beside any that its
    `meta` says tell none of its rows apart (`declared_carried_columns`). The recipient on
    every row of a ranking of Kenya's donors is one: the plan ranks by donor and need not
    name it.

    A result may also lack every column that describes a place or party `expected` names
    (`enrichment_columns`: its type, kind, class and whole). `get_data` adds them to the frame a
    plan retrieves with place types, and dfo-apis stores none of them on a calculated version. A
    result that keeps some of them and lacks others is refused."""
    carried = declared_carried_columns(meta) - set(expected)
    held = tuple(key for key in role_keys if key not in carried)
    described = {column for key in expected for column in enrichment_columns(key)}
    return held in (expected, tuple(key for key in expected if key not in described))


def declared_dropped_key_counts(
    structured_content: Mapping[str, object] | None,
) -> tuple[int, int]:
    """How many keys of its first and of its second input a successful call
    declared it left out of its result
    (`analysis_mcp.summary.result.VerbResult.dropped_key_count` and
    `right_dropped_key_count`): the numerator keys a keyed `quotient_of` or
    `share_of` found nothing to divide by, the entities of each side of a
    `join` that matched in no period, and the members of each side of a
    `compare` or `sum_of` with `on` that found no partner or shared period.

    0 for a count the content does not carry, as `get_data`'s version result
    carries neither, and for a member that is not a count, read the way
    `declared_shape` reads a malformed `stat_var_count` as absent.
    """
    content = structured_content or {}

    def count(member: str) -> int:
        value = content.get(member)
        if isinstance(value, bool) or not isinstance(value, int):
            return 0
        return max(value, 0)

    return count("dropped_key_count"), count("right_dropped_key_count")


def declared_ranked_before_limit(structured_content: Mapping[str, object] | None) -> int | None:
    """How many entries a `rank` call ranked before its `limit` cut them
    (`analysis_mcp.summary.result.VerbResult.ranked_before_limit`), which the result
    declares only when a limit was set. `None` for a call with no limit, for
    any other tool, and when the member is not a count."""
    count = (structured_content or {}).get("ranked_before_limit")
    if isinstance(count, bool) or not isinstance(count, int):
        return None
    return count


def declared_latest_year(meta: Mapping[str, object] | None) -> str | None:
    """The year a call counted its relative years from, as `meta` declares it under
    `LATEST_YEAR_META_KEY`, or `None` when it declares no calendar year."""
    declared = (meta or {}).get(LATEST_YEAR_META_KEY)
    period = declared.get("period") if isinstance(declared, Mapping) else None
    if isinstance(period, str) and re.fullmatch(r"[0-9]{4}", period):
        return period
    return None


def declared_list_lines(
    meta: Mapping[str, object] | None, text: str, *, step_id: str, tool: str
) -> tuple[ListLines, ...] | None:
    """The runs of list lines `text` holds, as `meta` declares them under
    `DIGEST_LIST_LINES_META_KEY`: `[start, end)` indexes into `text.splitlines()`, in
    order, each run non-empty and none overlapping the next. `()` means the digest
    holds no list lines. `None` means the result declares none, as the digest of a
    version 1 analysis does, or declares something other than such pairs, which logs a
    warning naming step `step_id` and its `tool`. A hand-back then keeps the digest's leading lines
    (`harness.graph.nodes.plan_done._hand_back_text`)."""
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
    """The roots a successful call declared it read summed over several
    StatVars (`analysis_mcp.summary.result.VerbResult.stat_vars_summed`), or `()` when it
    declared none. An entry `SummedRead` does not read is left out and logged,
    and its retrieval is then counted as retrieved."""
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
    """The warnings a successful call's answer raised
    (`analysis_mcp.summary.result.VerbResult.warnings`), each once
    (`unique_warnings`), or `()` when it raised none. A code this harness does not name is
    kept as sent. An
    entry `AnalysisWarning` does not read is left out and logged."""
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
    """Bind `compiled` to the columns of the frame `get_data`'s result names.

    Reads the frame's `role_keys` and the flow `axis` of each of the version's
    dimensions (`Retrieved.axis_by_column`). `None` when the result carries no
    `role_keys`: the frame's columns are unknown, and the plan's own spelling stands.

    Raises:
        ArtifactError: If the content is not a version result, or its `role_keys`
            are not valid role columns (`declared_shape`).
    """
    _rows, role_keys, _stat_var_count = declared_shape(structured_content)
    if role_keys is None:
        return None
    return frame_columns(
        role_keys=role_keys,
        axis_by_column=read_retrieval(structured_content).axis_by_column,
        compiled=compiled,
    )
