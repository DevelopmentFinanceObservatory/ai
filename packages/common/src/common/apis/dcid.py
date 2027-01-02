"""The dcid syntax the graph's node routes accept, free of network imports.

`DCID_PATTERN` and `DCID_MAX_LENGTH` must match `Dcid` in dfo-apis `src/graph_api/node_models.py`.
The nodes route refuses a whole batch that has one id outside it.
`data_mcp.get_data.models._DCID_PATTERN` is a narrower test, of whether a caller's ref is a dcid or
a name to resolve.
"""

import re

DCID_PATTERN = re.compile(r"^[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*$")
DCID_MAX_LENGTH = 512

# Put before a dcid that `get_data` must not resolve as a name.
ENTITY_DCID_MARKER = "dcid:"


def bare_dcid(ref: str) -> str:
    return ref.removeprefix(ENTITY_DCID_MARKER)


def has_dot_segment(ref: str) -> bool:
    """The pattern admits dots, but a `.` or `..` segment is a path traversal."""
    return any(segment in (".", "..") for segment in ref.split("/"))


def is_dcid(ref: str) -> bool:
    return len(ref) <= DCID_MAX_LENGTH and DCID_PATTERN.fullmatch(ref) is not None
