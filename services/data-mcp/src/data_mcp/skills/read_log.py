"""The `skill.read` log line: one INFO line per logical skill read.

`data_mcp.skills.tool` (the tool), `data_mcp.skills.resources` (`skill://` reads) and
`data_mcp.skills.extension` (`skills/get`) each call `log_skill_read` once per read.
The fields are JSON members of the entry (`common.service.logging.JSON_FIELDS`), so
Cloud Logging stores them under `jsonPayload`.
"""

from __future__ import annotations

import logging
from typing import Literal

from common.service.caller import current_caller, current_mcp_client, current_turn
from common.service.logging import JSON_FIELDS
from common.telemetry.mcp_middleware import from_harness

from data_mcp.refusals.codes import ToolErrorCode

logger = logging.getLogger("data_mcp.skill_read_log")

SKILL_READ_EVENT = "skill.read"

type SkillReadVia = Literal["tool", "resource", "extension"]
type SkillReadKind = Literal["load", "manifest", "file"]


def refused_skill_id(code: str, skill_id: str) -> str | None:
    """The `skill_id` a refused read logs; its `path` is always `None`.

    `skill_resource_not_found` and `upstream_version_changed` mean the Skills
    API found the skill but the caller got no file content, so they keep the
    id. Any other refusal logs none, since the id is caller text the API did
    not confirm.
    """
    if code in (ToolErrorCode.SKILL_RESOURCE_NOT_FOUND, ToolErrorCode.UPSTREAM_VERSION_CHANGED):
        return skill_id
    return None


def log_skill_read(
    *,
    via: SkillReadVia,
    kind: SkillReadKind,
    outcome: str,
    skill_id: str | None,
    path: str | None,
) -> None:
    """Write the `skill.read` line for one logical read.

    `skill_id` and `path` are the values the Skills API confirmed, or `None`.
    `surface` is `studio` on the harness's own call, made in process
    (`common.telemetry.mcp_middleware.from_harness`), and `external` otherwise;
    `turn` is logged on the harness's calls only, where it sets it. `outcome` is `ok` or the refusal code.
    """
    harness = from_harness()
    surface = "studio" if harness else "external"
    logger.info(
        "%s skill_id=%s kind=%s outcome=%s surface=%s via=%s",
        SKILL_READ_EVENT,
        skill_id,
        kind,
        outcome,
        surface,
        via,
        extra={
            JSON_FIELDS: {
                "event": SKILL_READ_EVENT,
                "skill_id": skill_id,
                "path": path,
                "kind": kind,
                "outcome": outcome,
                "surface": surface,
                "caller": current_caller(),
                "turn": current_turn() if harness else None,
                "client": current_mcp_client(),
                "via": via,
            }
        },
    )
