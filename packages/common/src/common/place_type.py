"""The axis each key of a spec identity's `entities` names.

`IDENTITY_KEY_AXES` and `IdentityAxis` are `dfo_analysis_engine.place_type`'s, which reads
each graph role's axis from dfo-spec-kit's `FLOW_ROLE_AXES`, IATI's `financingExtender` on
the origin axis among them. The rest of the place vocabulary (levels, party kinds and
classes, enrichment columns) is `dfo_analysis_engine.place_type` too.
"""

from __future__ import annotations

from dfo_analysis_engine.place_type import IDENTITY_KEY_AXES, IdentityAxis

__all__ = ["IDENTITY_KEY_AXES", "IdentityAxis"]
