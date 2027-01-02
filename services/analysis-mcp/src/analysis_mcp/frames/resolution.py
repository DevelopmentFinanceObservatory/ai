"""The frame `content_version` a stored frame is verified against, and the
derived-ness marker a stored verb result carries.

`derive_frame_content_version` hashes a frame's canonical bytes into its
frame-grammar `cv_`, and is registered as the store's deriver
(`common.materialisation.content_version.register_content_version_deriver`).

`read_derived_marker` reads `applied_policy.detail["derived"]`, the marker a
producer verb writes onto its output's trace, and `DerivedMarker` names its
flags. The harness reads it from stored frames that carry it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from common.materialisation.content_version import register_content_version_deriver
from dfo_frame_grammar.content_version import frame_sha256, mint_content_version

from analysis_mcp.frames.trace import Trace

if TYPE_CHECKING:
    from common.materialisation.trace import StoredFrameTrace
    from dfo_frame_grammar import Frame


def derive_frame_content_version(*, frame: Frame) -> str:
    """`frame`'s frame-grammar `cv_` content version: a hash of its canonical
    bytes alone, so one frame has one token whatever lineage produced it.

    The store calls it to verify a frame it reads. Stored verb results carry it
    as `Trace.frame_content_version`.

    A `frame_ref` pair names either an original materialisation (a
    `spec_`/`cv_` pair, `get_data`'s own fixtures included) or a prior toolkit
    result (a chained verb call, an `ops_`/`ocv_` pair). This function returns
    the frame-grammar `cv_` family in both cases; a chained result's own
    `Trace.content_version` carries the toolkit's `ocv_` family instead, and
    `mint_toolkit_content_version`'s `input_content_versions` parameter
    requires the `cv_` family.
    """
    return mint_content_version(frame_sha256=frame_sha256(frame))


def _derive_content_version_for_store(frame: Frame) -> str:
    """Adapt `derive_frame_content_version`'s keyword-only signature to the
    positional `(frame)` shape the `common.materialisation.content_version`
    registry calls a deriver with."""
    return derive_frame_content_version(frame=frame)


register_content_version_deriver(_derive_content_version_for_store)


@dataclass(frozen=True, kw_only=True)
class DerivedMarker:
    """What a producer verb recorded in `applied_policy.detail["derived"]`,
    naming which of a derived result's inherited fields (`unit`, `value`,
    `stat_var`) no longer mean what they meant on the input.

    `dimensionless` marks a value that is a ratio already: a relative `growth`
    rate, whose rows carry a fraction of the start value in
    `dfo_analysis_engine.vocabulary.unit_refs.RELATIVE_CHANGE_UNIT`, or a `share_of`
    result, whose rows carry the per cent unit
    (`dfo_analysis_engine.vocabulary.unit_refs.PERCENT_UNIT`) and a StatVar of its own.
    `quotient_of` refuses a `dimensionless` side
    (`quotient_of_side_unit_unsupported`), since a ratio is no amount to be a
    part of the composed unit. No other verb refuses on it; unit resolution
    refuses a genuine cross-unit combination itself.

    `inherited_stat_var` is set when `growth`'s output inherits its input's
    `stat_var` (always). It is carried for a human reading the trace, and no
    verb refuses on it.

    `ordinal`: a per-period `rank` with no `limit` carries the rank position as
    its output row's `value`, not the measured value the collapsing and limited
    modes emit. A ratio, a relative growth rate or a ranking over a position is
    not a meaningful number, so `share_of`, `quotient_of`, a relative `growth`
    and `rank` all refuse on this flag (`derived_input_ordinal`),
    independently of whatever the harness checks. Flags merge by OR, so a
    growth over a rank output also carries `ordinal` onward. That over-claims (a
    difference of positions is a count of places, not an ordinal) but is
    correct in effect: nothing downstream of a rank position is a ratio-scale
    quantity, and a rank over a change in places refuses with the positions.
    """

    dimensionless: bool = False
    inherited_stat_var: bool = False
    ordinal: bool = False
    reason: str = ""


def read_derived_marker(trace: StoredFrameTrace) -> DerivedMarker | None:
    """`trace.applied_policy.detail["derived"]`, parsed into a `DerivedMarker`,
    or `None` if this input carries no such marker: it is not itself a derived
    result, or it is a bare `MaterialisationTrace` (a raw `get_data` frame no
    verb has touched), which carries no `applied_policy`.

    Keys outside `DerivedMarker`'s fields are ignored, so a stored trace
    carrying any other flag still resolves.
    """
    if not isinstance(trace, Trace):
        return None
    raw = trace.applied_policy.detail.get("derived")
    if raw is None:
        return None
    return DerivedMarker(
        dimensionless=bool(raw.get("dimensionless", False)),
        inherited_stat_var=bool(raw.get("inherited_stat_var", False)),
        ordinal=bool(raw.get("ordinal", False)),
        reason=str(raw.get("reason", "")),
    )
