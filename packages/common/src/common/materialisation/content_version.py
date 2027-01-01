"""Registry for the one frame-grammar `content_version` deriver a store's read check calls.

`analysis_mcp` derives the value and registers its function here at import time, because `common`
and `data_mcp` never import `analysis_mcp`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dfo_frame_grammar import Frame

ContentVersionDeriver = Callable[["Frame"], str]

_deriver: ContentVersionDeriver | None = None


class ContentVersionDeriverUnregistered(Exception):  # noqa: N818 -- named for the situation it names, not a generic "Error"
    """A process that never imports `analysis_mcp` has nothing to check against, so the check is
    refused rather than silently skipped.
    """

    def __init__(self) -> None:
        super().__init__(
            "frame_store_verify_content_version is enabled but no content_version "
            "deriver is registered in this process -- only analysis_mcp registers one, "
            "at its own import time, so this setting has no effect unless analysis_mcp "
            "is part of this deployment"
        )


def register_content_version_deriver(deriver: ContentVersionDeriver) -> None:
    """Re-registering, as a module re-import does, replaces the prior one."""
    global _deriver  # noqa: PLW0603 -- deliberate idempotent-registration flag
    _deriver = deriver


def get_content_version_deriver() -> ContentVersionDeriver | None:
    return _deriver
